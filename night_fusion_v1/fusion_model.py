"""Raw/enhanced dual-path fusion for YOLOv8n with a frozen (or fine-tuned) Zero-DCE++.

input_gate    x_in = x + g * (E(x) - x)
feature_gate  F    = F_raw + g * (F_enh - F_raw)   at layer fuse_at (P3/8), shared layers 0..fuse_at

g is a learned spatial map, or a constant when fixed_gate is set.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.modules import Conv
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.torch_utils import initialize_weights

from night_joint import WEIGHT_SHA256, enhance_same_size, luminance, new_enhancer, regularizers

FUSIONS = ('input_gate', 'feature_gate')
N_CUES = 4


def photometric_cues(raw, enhanced):
    """Luminance, clipped pixels, enhancement gain, high-frequency energy: (B, 4, H, W)."""
    y = luminance(raw)
    clipped = (raw.amax(1, keepdim=True) >= 0.95).to(raw.dtype)
    gain = luminance(enhanced) - y
    high_freq = (y - F.avg_pool2d(y, 3, 1, 1, count_include_pad=False)).abs() * 4
    return torch.cat((y, clipped, gain, high_freq), 1)


class SpatialGate(nn.Module):
    """Predicts a [0, 1] map; starts as a uniform g = init."""

    def __init__(self, c_in, hidden=16, init=0.5):
        super().__init__()
        self.reduce = Conv(c_in, hidden, 1)
        self.context = nn.Sequential(Conv(hidden, hidden, 3, g=hidden),
                                     Conv(hidden, hidden, 3, g=hidden, d=2),
                                     Conv(hidden, hidden, 1))
        self.out = nn.Conv2d(hidden, 1, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.constant_(self.out.bias, math.log(init / (1 - init)))
        initialize_weights(self)

    def forward(self, *inputs):
        return torch.sigmoid(self.out(self.context(self.reduce(torch.cat(inputs, 1)))))


class GatedFusionDetector(DetectionModel):
    def __init__(self, cfg='yolov8n.yaml', ch=3, nc=1, verbose=True,
                 fusion='feature_gate', fuse_at=4, gate_init=0.5, gate_hidden=16, fixed_gate=None,
                 train_enhancer=False):
        # The stride probe in super().__init__ runs before the gate exists (see _predict_once).
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
        if fusion not in FUSIONS:
            raise ValueError(f'Unknown fusion: {fusion}')
        self.enhancer = new_enhancer()
        self.train_enhancer = bool(train_enhancer)
        self.enhancer.requires_grad_(self.train_enhancer)
        self.enhancement_mode = ('joint_' if self.train_enhancer else 'frozen_') + fusion
        self.fusion = fusion
        self.fuse_at = int(fuse_at)
        if fusion == 'input_gate':
            self.gate = SpatialGate(3 + 3 + N_CUES, gate_hidden, gate_init)
        else:
            # Layers saved before fuse_at (P2 head) get the same constant mix: fixed gate only.
            if any(j < self.fuse_at for j in self.save) and fixed_gate is None:
                raise ValueError('A later layer reads a pre-fusion output; use fixed_gate or a shallower fuse_at.')
            c = self.model[self.fuse_at].cv2.conv.out_channels
            self.gate = SpatialGate(2 * c + N_CUES, gate_hidden, gate_init)
        self.fixed_gate = None if fixed_gate is None else float(fixed_gate)
        if self.fixed_gate is not None:
            if not 0.0 <= self.fixed_gate <= 1.0:
                raise ValueError('fixed_gate must be in [0, 1]')
            self.gate.requires_grad_(False)
        self.enhancement_config = dict(fusion=fusion, fuse_at=self.fuse_at if fusion == 'feature_gate' else None,
                                       gate_init=gate_init, gate_hidden=gate_hidden, fixed_gate=self.fixed_gate,
                                       enhancer='joint' if self.train_enhancer else 'frozen',
                                       bright_weight=0.1, tv_weight=0.01, enhancer_lr_ratio=0.1,
                                       cues=['luminance', 'clipped_fraction', 'enhancement_gain', 'high_freq'],
                                       upstream_weights_sha256=WEIGHT_SHA256)
        self.last_gate = None

    def enhance(self, x, with_curve=False):
        if getattr(self, 'train_enhancer', False):
            # fp32: the curve iterations can overflow in fp16.
            with torch.autocast(device_type=x.device.type, enabled=False), torch.set_grad_enabled(torch.is_grad_enabled()):
                enhanced, curve = enhance_same_size(self.enhancer, x.float())
        else:
            with torch.no_grad():
                enhanced, curve = enhance_same_size(self.enhancer, x)
        enhanced = enhanced.to(x.dtype)
        return (enhanced, curve) if with_curve else enhanced

    def _predict_once(self, x, profile=False, embed=None):
        if not hasattr(self, 'gate'):
            return super()._predict_once(x, profile, embed)
        return self._fused(x, self.enhance(x), profile, embed)

    def loss(self, batch, preds=None):
        if not getattr(self, 'train_enhancer', False):
            return super().loss(batch, preds)
        if getattr(self, 'criterion', None) is None:
            self.criterion = self.init_criterion()
        x = batch['img']
        enhanced, curve = self.enhance(x, with_curve=True)
        if preds is None:
            preds = self._fused(x, enhanced)
        loss, parts = self.criterion(preds, batch)
        bright, tv = regularizers(x, enhanced, curve)
        cfg = self.enhancement_config
        reg = cfg['bright_weight'] * bright + cfg['tv_weight'] * tv
        parts = dict(parts)
        parts['enh_reg_loss'] = reg.detach()
        return torch.cat((loss.reshape(-1), (reg * x.shape[0]).reshape(1))), parts

    def _fused(self, raw, enhanced, profile=False, embed=None):
        cues = photometric_cues(raw, enhanced.detach())
        if self.fusion == 'input_gate':
            small = lambda t: F.avg_pool2d(t, 4, ceil_mode=True)
            if getattr(self, 'fixed_gate', None) is not None:
                g = torch.full_like(raw[:, :1], self.fixed_gate)
            else:
                g = self.gate(small(raw), small(enhanced), small(cues))
                g = F.interpolate(g, size=raw.shape[-2:], mode='bilinear', align_corners=False)
            self.last_gate = g.detach()
            return super()._predict_once(raw + g * (enhanced - raw), profile, embed)
        if profile or embed:
            raise NotImplementedError('profile/embed are not supported by the dual-path forward')
        b = raw.shape[0]
        x, y = torch.cat((raw, enhanced), 0), []   # raw and enhanced as one doubled batch
        for m in self.model:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            if m.i == self.fuse_at:
                f_raw, f_enh = x[:b], x[b:]
                if getattr(self, 'fixed_gate', None) is not None:
                    g = torch.full_like(f_raw[:, :1], self.fixed_gate)
                else:
                    g = self.gate(f_raw, f_enh, F.interpolate(cues, size=f_raw.shape[-2:], mode='area'))
                self.last_gate = g.detach()
                x = f_raw + g * (f_enh - f_raw)
            if m.i < self.fuse_at and m.i in self.save:
                y.append(x[:b] + self.fixed_gate * (x[b:] - x[:b]))
            else:
                y.append(x if m.i in self.save else None)
        return x


class FusionTrainer(DetectionTrainer):
    def __init__(self, *args, fusion='feature_gate', fuse_at=4, gate_init=0.5, fixed_gate=None,
                 train_enhancer=False, **kwargs):
        self.fusion_cfg = dict(fusion=fusion, fuse_at=fuse_at, gate_init=gate_init, fixed_gate=fixed_gate,
                               train_enhancer=train_enhancer)
        super().__init__(*args, **kwargs)
        self._oom_retries = 3

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = GatedFusionDetector(cfg=cfg, nc=self.data['nc'], ch=self.data['channels'],
                                    verbose=verbose, **self.fusion_cfg)
        self.set_model_names_for_load(model)
        if weights is not None:
            model.load(weights, verbose=verbose)
        return model

    def build_optimizer(self, model, name='auto', lr=0.001, momentum=0.9, decay=1e-5, iterations=1e5):
        if name != 'AdamW':
            raise ValueError('This controlled experiment requires the baseline AdamW optimizer')
        joint = bool(getattr(model, 'train_enhancer', False))
        fixed = getattr(model, 'fixed_gate', None) is not None
        # Ultralytics re-enables frozen params before this call.
        model.enhancer.requires_grad_(joint)
        if fixed:
            model.gate.requires_grad_(False)
        optimizer = super().build_optimizer(model, name, lr, momentum, decay, iterations)
        enhancer_ids = {id(p) for p in model.enhancer.parameters()}
        all_gate_ids = {id(p) for p in model.gate.parameters()}
        gate_ids = set() if fixed else all_gate_ids
        extra = []
        for group in list(optimizer.param_groups):
            params, kind = group['params'], group.get('param_group', 'weight')
            base = {k: v for k, v in group.items() if k != 'params'}
            gate_params = [p for p in params if id(p) in gate_ids]
            enh_params = [p for p in params if id(p) in enhancer_ids]
            group['params'] = [p for p in params if id(p) not in enhancer_ids | all_gate_ids]
            if gate_params:   # own group: avoids the bias warm-up LR
                extra.append({**base, 'params': gate_params, 'param_group': 'gate_' + kind})
            if joint and enh_params:   # enhancer at 0.1x LR
                extra.append({**base, 'params': enh_params, 'lr': lr * 0.1, 'param_group': 'enhancer_' + kind})
        for group in extra:
            optimizer.add_param_group(group)
        ids = [id(p) for g in optimizer.param_groups for p in g['params']]
        enhancer_ok = enhancer_ids <= set(ids) if joint else not (enhancer_ids & set(ids))
        if len(ids) != len(set(ids)) or not enhancer_ok or not gate_ids <= set(ids) \
                or (fixed and all_gate_ids & set(ids)):
            raise RuntimeError('Optimizer groups are inconsistent with the enhancer/gate protocol')
        print(f'Fusion protocol: {model.enhancement_config}; detector+gate lr={lr}; '
              f'enhancer {"lr=" + str(lr * 0.1) if joint else "frozen"}', flush=True)
        return optimizer


def pin_frozen_enhancer(trainer):
    """Restore frozen enhancer weights in the EMA copy."""
    if getattr(trainer.model, 'train_enhancer', False):
        return
    if trainer.ema is not None and hasattr(trainer.ema.ema, 'enhancer'):
        trainer.ema.ema.enhancer.load_state_dict(trainer.model.enhancer.state_dict())
