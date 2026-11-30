"""Joint trainer with a configurable enhancer learning-rate ratio."""
import math

from night_joint import EnhancementTrainer


class LRRatioTrainer(EnhancementTrainer):
    def __init__(self, *args, enhancer_lr_ratio, **kwargs):
        if enhancer_lr_ratio not in (0.1, 0.03, 0.01):
            raise ValueError('Only the predeclared learning-rate ratios are supported.')
        self.enhancer_lr_ratio = float(enhancer_lr_ratio)
        super().__init__(*args, enhancement_mode='joint_plain', **kwargs)

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
        model.enhancement_config['enhancer_lr_ratio'] = self.enhancer_lr_ratio
        return model

    def build_optimizer(self, model, name='auto', lr=0.001, momentum=0.9,
                        decay=1e-5, iterations=1e5):
        optimizer = super().build_optimizer(model, name, lr, momentum, decay, iterations)
        enhancer_ids = {id(p) for p in model.enhancer.parameters()}
        seen = set()
        for group in optimizer.param_groups:
            ids = {id(p) for p in group['params']}
            if not ids.intersection(enhancer_ids):
                continue
            if not ids.issubset(enhancer_ids) or not group.get('param_group', '').startswith('enhancer_'):
                raise RuntimeError('Enhancer and detector optimizer groups are not separate.')
            group['lr'] = lr * self.enhancer_lr_ratio
            if 'initial_lr' in group:
                group['initial_lr'] = group['lr']
            seen.update(ids)
        if seen != enhancer_ids:
            raise RuntimeError('Some enhancer parameters are absent from the optimizer.')
        print(f'APPLIED enhancer LR ratio={self.enhancer_lr_ratio}; '
              f'enhancer initial LR={lr*self.enhancer_lr_ratio}; detector initial LR={lr}', flush=True)
        return optimizer


def check_learning_rates(trainer):
    """Check the enhancer receives the intended LR ratio, including during warm-up."""
    groups = trainer.optimizer.param_groups
    enhanced = [g for g in groups if g.get('param_group', '').startswith('enhancer_')]
    detector = [g for g in groups if not g.get('param_group', '').startswith('enhancer_')]
    references = [g for g in detector if 'bias' not in g.get('param_group', '') and len(g['params'])]
    if not enhanced or not references:
        raise RuntimeError('Cannot identify the optimizer learning-rate groups.')
    ratio = trainer.enhancer_lr_ratio
    for g in detector:
        if not math.isclose(g['initial_lr'], trainer.args.lr0, rel_tol=1e-9, abs_tol=1e-12):
            raise RuntimeError('Detector initial learning rate changed.')
    for g in enhanced:
        if not math.isclose(g['initial_lr'], trainer.args.lr0 * ratio, rel_tol=1e-9, abs_tol=1e-12):
            raise RuntimeError('Enhancer initial learning rate was overwritten by the scheduler.')
        if not math.isclose(g['lr'], references[0]['lr'] * ratio, rel_tol=1e-8, abs_tol=1e-12):
            raise RuntimeError('Effective enhancer LR ratio changed during warmup or scheduling.')
