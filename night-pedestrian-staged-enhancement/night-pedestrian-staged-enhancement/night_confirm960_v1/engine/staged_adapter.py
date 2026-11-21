"""Staged training: enhancer frozen first, then unfrozen within the same optimiser schedule."""
import json
import math
from pathlib import Path
import shutil

import torch
from lr_ratio_adapter import LRRatioTrainer, check_learning_rates
from night_joint import WEIGHTS

PRIMARY = 'metrics/mAP50-95(B)'


def is_joint_epoch(epoch_zero_based, frozen_epochs):
    return epoch_zero_based >= frozen_epochs


class StagedTrainer(LRRatioTrainer):
    def __init__(self, *args, frozen_epochs, **kwargs):
        self.frozen_epochs = int(frozen_epochs)
        super().__init__(*args, enhancer_lr_ratio=.1, **kwargs)

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
        model.staged_schedule = dict(frozen_epochs=self.frozen_epochs,
                                     joint_start_epoch=self.frozen_epochs+1,
                                     enhancer_lr_ratio=.1, optimizer_reset=False,
                                     scheduler_reset=False, ema_reset=False)
        return model


class StageController:
    def __init__(self, frozen_epochs, expected_epochs, expected_batch):
        self.frozen_epochs = frozen_epochs
        self.expected_epochs = expected_epochs
        self.expected_batch = expected_batch
        self.original = torch.load(WEIGHTS, map_location='cpu', weights_only=True)
        self.active = None
        self.optimizer_id = None
        self.scheduler_id = None
        self.rows = []
        self.best_joint = -math.inf
        self.best_joint_epoch = None
        self.selection = None
        self.optimizer_steps = 0
        self.epoch_start_steps = 0
        self.step_hook = None
        self.update_rows = []

    def record_optimizer_step(self, optimizer, args, kwargs):
        # Unlike optimizer_step(), this hook is skipped on AMP overflow steps.
        self.optimizer_steps += 1

    def unchanged(self, enhancer):
        state = enhancer.state_dict()
        return all(torch.equal(value.detach().cpu(), self.original[key].to(value.dtype))
                   for key, value in state.items())

    def apply_phase(self, trainer, epoch):
        joint = is_joint_epoch(epoch, self.frozen_epochs)
        if joint != self.active:
            trainer.model.enhancer.requires_grad_(joint)
            for parameter in trainer.model.enhancer.parameters():
                parameter.grad = None
            self.active = joint
            print(f'STAGE: epoch={epoch+1}, enhancer_trainable={joint}', flush=True)
        if any(p.requires_grad != joint for p in trainer.model.enhancer.parameters()):
            raise RuntimeError('Enhancer gradient flags do not match the declared stage.')

    def start(self, trainer):
        if trainer.start_epoch != 0 or trainer.args.resume or trainer.epochs != self.expected_epochs:
            raise RuntimeError('Staged trial must start a fresh run with its declared total epoch budget.')
        self.optimizer_id = id(trainer.optimizer)
        self.scheduler_id = id(trainer.scheduler)
        self.step_hook = trainer.optimizer.register_step_post_hook(self.record_optimizer_step)
        ids = {id(p) for g in trainer.optimizer.param_groups for p in g['params']}
        if not {id(p) for p in trainer.model.enhancer.parameters()}.issubset(ids):
            raise RuntimeError('Enhancer parameters must be present before the initial freeze.')
        self.apply_phase(trainer, 0)
        if not self.unchanged(trainer.model.enhancer):
            raise RuntimeError('Trial did not start from the original enhancer weights.')
        self.pin_frozen_ema(trainer)
        check_learning_rates(trainer)

    def epoch_start(self, trainer):
        if id(trainer.optimizer)!=self.optimizer_id or id(trainer.scheduler)!=self.scheduler_id:
            raise RuntimeError('Optimizer or scheduler was reset during the staged trial.')
        if trainer.args.batch!=self.expected_batch or trainer.batch_size!=self.expected_batch:
            raise RuntimeError('Batch size changed, so the controlled trial is stopped.')
        self.apply_phase(trainer, trainer.epoch)
        self.epoch_start_steps = self.optimizer_steps
        # Prevent Ultralytics from silently halving the batch on OOM.
        trainer._oom_retries = 3

    def pin_frozen_ema(self, trainer):
        if not self.active and trainer.ema is not None:
            trainer.ema.ema.enhancer.load_state_dict(trainer.model.enhancer.state_dict())

    def epoch_end(self, trainer):
        expected = is_joint_epoch(trainer.epoch, self.frozen_epochs)
        if any(p.requires_grad != expected for p in trainer.model.enhancer.parameters()):
            raise RuntimeError('Enhancer was unexpectedly unfrozen or frozen during an epoch.')
        check_learning_rates(trainer)
        same = self.unchanged(trainer.model.enhancer)
        update = dict(epoch=trainer.epoch+1, enhancer_trainable=expected,
                      optimizer_steps_this_epoch=self.optimizer_steps-self.epoch_start_steps,
                      optimizer_steps_total=self.optimizer_steps, accumulate=int(trainer.accumulate),
                      nbs=trainer.args.nbs, amp=trainer.args.amp,
                      grad_scale=float(trainer.scaler.get_scale()),
                      enhancer_changed_from_initial=not same)
        self.update_rows.append(update)
        (trainer.save_dir/'optimizer_updates.json').write_text(json.dumps(self.update_rows,indent=2))
        print(f'UPDATE CHECK: epoch={trainer.epoch+1}, optimizer_steps={update["optimizer_steps_this_epoch"]}, '
              f'enhancer_changed={not same}, accumulate={trainer.accumulate}',flush=True)
        if not expected and not same:
            raise RuntimeError('Enhancer weights changed during the frozen stage.')
        if not expected and any(p.grad is not None for p in trainer.model.enhancer.parameters()):
            raise RuntimeError('Frozen enhancer received gradients.')
        if expected and same:
            raise RuntimeError('Unfrozen enhancer did not update; optimizer diagnostics: '+json.dumps(update))
        if not expected and not self.unchanged(trainer.ema.ema.enhancer):
            raise RuntimeError('Frozen enhancer EMA drifted away from the fixed weights.')

    def fit_epoch_end(self, trainer):
        epoch = trainer.epoch+1
        # Final best-weight validation increments trainer.epoch; it is not a new epoch.
        if len(self.rows)==self.expected_epochs and trainer.epoch in (self.expected_epochs-1,self.expected_epochs):
            return
        if self.rows and epoch <= self.rows[-1]['epoch']:
            # final_eval can invoke this event again after optimizer stripping.
            return
        if epoch != len(self.rows)+1:
            raise RuntimeError('Unexpected epoch sequence or retry.')
        value = float(trainer.metrics[PRIMARY])
        if not math.isfinite(value) or not math.isclose(value, float(trainer.fitness), abs_tol=1e-10):
            raise RuntimeError('Checkpoint fitness no longer equals validation AP50-95.')
        active = epoch > self.frozen_epochs
        row = dict(epoch=epoch, stage='joint' if active else 'frozen',
                   enhancer_trainable=active, enhancer_changed_from_initial=not self.unchanged(trainer.model.enhancer),
                   val_ap95=value, lr_groups=[float(g['lr']) for g in trainer.optimizer.param_groups])
        self.rows.append(row)
        if active and value > self.best_joint:
            ckpt = torch.load(trainer.last, map_location='cpu', weights_only=False)
            if ckpt['epoch'] != trainer.epoch:
                raise RuntimeError('Checkpoint is not the current epoch; callback ordering differs.')
            saved = ckpt.get('ema')
            if saved is None: saved = ckpt.get('model')
            if getattr(saved, 'staged_schedule', {}).get('frozen_epochs') != self.frozen_epochs:
                raise RuntimeError('Checkpoint lost its staged training metadata.')
            if self.unchanged(saved.enhancer):
                raise RuntimeError('Saved joint checkpoint has no representable enhancer update.')
            del ckpt, saved
            shutil.copy2(trainer.last, trainer.wdir/'best_joint.pt')
            self.best_joint, self.best_joint_epoch = value, epoch
            self.selection = dict(epoch=epoch, val_ap95=value,
                                  selection='highest original-full-val AP50-95 among joint-stage epochs only')
            (trainer.save_dir/'joint_selection.json').write_text(json.dumps(self.selection,indent=2))
        (trainer.save_dir/'stage_log.json').write_text(json.dumps(self.rows,indent=2))

    def finish(self, trainer):
        if len(self.rows)!=self.expected_epochs or self.best_joint_epoch is None:
            raise RuntimeError('Staged run did not complete both phases.')
        if sum(r['stage']=='frozen' for r in self.rows)!=self.frozen_epochs:
            raise RuntimeError('Frozen epoch count differs from the declared schedule.')
        report = dict(status='complete', total_epochs=len(self.rows), frozen_epochs=self.frozen_epochs,
                      joint_epochs=self.expected_epochs-self.frozen_epochs,
                      joint_best_epoch=self.best_joint_epoch, joint_best_val_ap95=self.best_joint,
                      actual_optimizer_steps=self.optimizer_steps,
                      optimizer_reset=False, scheduler_reset=False, ema_reset=False,
                      enhancer_frozen_then_updated_verified=True)
        (trainer.save_dir/'stage_completion.json').write_text(json.dumps(report,indent=2))
        if self.step_hook is not None:
            self.step_hook.remove()
