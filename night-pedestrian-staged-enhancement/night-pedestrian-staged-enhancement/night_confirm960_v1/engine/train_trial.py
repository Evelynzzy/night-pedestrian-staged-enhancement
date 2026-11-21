#!/usr/bin/env python3
"""Run one raw / frozen / staged training trial, or a one-epoch memory probe."""
import argparse
import json
from pathlib import Path
import shutil
import time

from common import BUNDLE, PRIMARY, bootstrap, csv_rows, dump, make_config, sha, source_hashes


class RuntimeRecorder:
    def __init__(self, cfg):
        self.cfg = cfg
        self.steps = 0
        self.rows = []
        self.before_steps = 0
        self.start_time = None
        self.train_end_time = None

    def start(self, trainer):
        self.hook = trainer.optimizer.register_step_post_hook(self.stepped)

    def stepped(self, optimizer, args, kwargs):
        self.steps += 1

    def epoch_start(self, trainer):
        import torch
        if trainer.batch_size != self.cfg['batch'] or trainer.args.batch != self.cfg['batch']:
            raise RuntimeError('Batch size changed during the controlled comparison.')
        trainer._oom_retries = 3
        self.before_steps = self.steps
        self.start_time = time.perf_counter()
        if trainer.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(trainer.device)

    def epoch_end(self, trainer):
        self.train_end_time = time.perf_counter()
        if self.steps <= self.before_steps:
            raise RuntimeError('No real optimizer update occurred in this epoch.')

    def fit_end(self, trainer):
        import torch
        if len(self.rows) == self.cfg['epochs']:
            return  # Final best-checkpoint evaluation is not a training epoch.
        epoch = trainer.epoch + 1
        if epoch != len(self.rows) + 1:
            raise RuntimeError('Unexpected epoch sequence.')
        gpu = trainer.device.type == 'cuda'
        row = dict(epoch=epoch, training_seconds=self.train_end_time-self.start_time,
                   epoch_with_validation_seconds=time.perf_counter()-self.start_time,
                   optimizer_steps=self.steps-self.before_steps, batch=trainer.batch_size,
                   val_ap95=float(trainer.metrics[PRIMARY]),
                   peak_allocated_gib=torch.cuda.max_memory_allocated(trainer.device)/1024**3 if gpu else None,
                   peak_reserved_gib=torch.cuda.max_memory_reserved(trainer.device)/1024**3 if gpu else None)
        self.rows.append(row)
        dump(trainer.save_dir / 'runtime_epochs.json', self.rows)
        print('EPOCH RESOURCE:', json.dumps(row), flush=True)

    def finish(self, trainer):
        if len(self.rows) != self.cfg['epochs']:
            raise RuntimeError('Resource history is incomplete.')
        self.hook.remove()


def train(project, kind, run, cfg, baseline, probe=False, frozen_epochs=30):
    """Train one configuration and record its protocol and completion files."""
    from ultralytics.models.yolo.detect import DetectionTrainer
    from night_joint import EnhancementTrainer
    from run_experiment import save_protocol, pin_frozen_ema, verify_frozen
    from staged_adapter import StagedTrainer, StageController
    if run.exists():
        raise RuntimeError('Output already exists; no overwrite or automatic resume: ' + str(run))
    stage_control = None
    if kind == 'raw':
        trainer = DetectionTrainer(overrides=cfg)
    elif kind == 'frozen':
        trainer = EnhancementTrainer(overrides=cfg, enhancement_mode='frozen')
        trainer.add_callback('on_train_start', save_protocol)
        trainer.add_callback('on_train_batch_end', pin_frozen_ema)
        trainer.add_callback('on_train_end', verify_frozen)
    elif kind == 'staged':
        # Probe the joint phase directly (highest memory use).
        freeze = 0 if probe else frozen_epochs
        trainer = StagedTrainer(overrides=cfg, frozen_epochs=freeze)
        stage_control = StageController(freeze, cfg['epochs'], cfg['batch'])
        trainer.add_callback('on_train_start', stage_control.start)
        trainer.add_callback('on_train_start', save_protocol)
        trainer.add_callback('on_train_epoch_start', stage_control.epoch_start)
        trainer.add_callback('on_train_batch_end', stage_control.pin_frozen_ema)
        trainer.add_callback('on_train_epoch_end', stage_control.epoch_end)
        trainer.add_callback('on_fit_epoch_end', stage_control.fit_epoch_end)
        trainer.add_callback('on_train_end', stage_control.finish)
    else:
        raise ValueError(kind)
    recorder = RuntimeRecorder(cfg)
    trainer.add_callback('on_train_start', recorder.start)
    trainer.add_callback('on_train_epoch_start', recorder.epoch_start)
    trainer.add_callback('on_train_epoch_end', recorder.epoch_end)
    trainer.add_callback('on_fit_epoch_end', recorder.fit_end)
    trainer.add_callback('on_train_end', recorder.finish)

    def snapshot(t):
        source = t.save_dir / 'driver_snapshot'
        source.mkdir()
        for p in BUNDLE.glob('*.py'):
            shutil.copy2(p, source / p.name)
        dump(t.save_dir / 'trial_protocol.json', dict(
            kind=kind, probe=probe, config=cfg, source_sha256=source_hashes(),
            initialization='fresh original COCO detector; original Zero-DCE++ for enhancement arms',
            primary_selection='highest AP50-95 on original full val over all declared epochs',
            frozen_epochs=(0 if probe else frozen_epochs) if kind == 'staged' else None,
            joint_stage_best='supplementary; report whether overall best precedes unfreezing',
            test_evaluated=False, probe_metrics_are_research_results=False))

    trainer.add_callback('on_train_start', snapshot)
    shutil.copy2(baseline, trainer.save_dir / 'baseline_args_reference.yaml')
    started = time.perf_counter()
    trainer.train()
    rows = csv_rows(run / 'results.csv')
    if len(rows) != cfg['epochs']:
        raise RuntimeError('Trainer ended before the declared epoch count.')
    best = max(rows, key=lambda r: float(r[PRIMARY]))
    checkpoints = ['weights/best.pt', 'weights/last.pt']
    if kind == 'staged':
        checkpoints.append('weights/best_joint.pt')
    result = dict(status='complete', kind=kind, probe=probe, epochs=len(rows),
                  train_imgsz=cfg['imgsz'], seed=cfg['seed'], batch=cfg['batch'],
                  overall_best_csv_epoch=int(float(best['epoch'])),
                  overall_best_csv_ap95=float(best[PRIMARY]),
                  training_csv_seconds=float(rows[-1]['time']),
                  process_training_seconds=time.perf_counter()-started,
                  checkpoint_sha256={name: sha(run/name) for name in checkpoints},
                  test_evaluated=False)
    if kind == 'staged':
        result['overall_best_from_joint_stage'] = result['overall_best_csv_epoch'] > (0 if probe else frozen_epochs)
        result['joint_selection'] = json.loads((run/'joint_selection.json').read_text())
    dump(run / 'trial_completion.json', result)
    print('TRIAL COMPLETE:', kind, 'PROBE' if probe else 'RESEARCH', flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--kind', choices=('raw', 'frozen', 'staged'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--probe', action='store_true')
    args = parser.parse_args()
    project, run = args.project.resolve(), args.output.resolve()
    bootstrap(project)
    cfg, baseline = make_config(project, args.kind, run, args.probe)
    train(project, args.kind, run, cfg, baseline, args.probe)


if __name__ == '__main__':
    main()
