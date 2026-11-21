"""Zero-DCE++ enhancer in front of YOLOv8n (Ultralytics 8.4.157).

Adds size-preserving padding, joint detection training and auxiliary regularisers
around the unmodified official Zero-DCE++ network.
"""

import hashlib
from pathlib import Path

import torch
import torch.nn.functional as F
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel

from vendor.zero_dce_official import enhance_net_nopool


ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / 'weights/zero_dce_pp_Epoch99.pth'
WEIGHT_SHA256 = 'ca8855b90df9a80fa4195a831f33d3476b1964f787eb70602797c773067f3b84'
MODES = ('frozen', 'joint_plain', 'joint_gated', 'frozen_gated')


def new_enhancer(weights=WEIGHTS):
    weights = Path(weights)
    if hashlib.sha256(weights.read_bytes()).hexdigest() != WEIGHT_SHA256:
        raise ValueError('Zero-DCE++ weights differ from the pinned official snapshot')
    with torch.random.fork_rng(devices=[]):
        model = enhance_net_nopool(12)
    model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True), strict=True)
    return model


def luminance(x):
    return 0.299*x[:, 0:1] + 0.587*x[:, 1:2] + 0.114*x[:, 2:3]


def brightness_gate(x):
    y = F.avg_pool2d(luminance(x), 5, stride=1, padding=2, count_include_pad=False)
    return (1-y).clamp(0, 1).square()


def enhance_same_size(enhancer, x, gated=False):
    """Enhance with padding instead of cropping so box coordinates stay valid."""
    h, w = x.shape[-2:]
    pad_h, pad_w = (-h) % 12, (-w) % 12
    dtype = next(enhancer.parameters()).dtype
    padded = F.pad(x.to(dtype), (0, pad_w, 0, pad_h), mode='replicate')
    enhanced, curve = enhancer(padded)
    enhanced, curve = enhanced[..., :h, :w], curve[..., :h, :w]
    if gated:
        enhanced = x + brightness_gate(x) * (enhanced-x)
    return enhanced.clamp(0, 1), curve


def regularizers(original, enhanced, curve):
    """Bright-region preservation and curve-smoothness (TV) losses."""
    original, enhanced, curve = original.float(), enhanced.float(), curve.float()
    bright = (luminance(original) >= 0.7).to(enhanced.dtype)
    bright_loss = ((enhanced-original).abs()*bright).sum() / (3*bright.sum()).clamp_min(1)
    tv = (curve[..., 1:, :]-curve[..., :-1, :]).square().mean()
    tv = tv + (curve[..., :, 1:]-curve[..., :, :-1]).square().mean()
    return bright_loss, tv


class EnhancedDetector(DetectionModel):
    def __init__(self, cfg='yolov8n.yaml', ch=3, nc=1, verbose=True, mode='frozen'):
        # The base constructor computes strides before an enhancer exists.
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
        if mode not in MODES:
            raise ValueError(f'Unknown experiment mode: {mode}')
        self.enhancer = new_enhancer()
        self.enhancement_mode = mode
        self.enhancement_config = dict(scale_factor=12, padding='replicate_right_bottom',
                                       gamma=2.0, brightness_pool=5, bright_threshold=0.7,
                                       bright_weight=0.1, tv_weight=0.01,
                                       enhancer_lr_ratio=0.1, upstream_weights_sha256=WEIGHT_SHA256)
        self.apply_enhancer_freeze()

    def apply_enhancer_freeze(self):
        trainable = self.enhancement_mode.startswith('joint_')
        self.enhancer.requires_grad_(trainable)
        return trainable

    def enhance_input(self, x):
        gated = self.enhancement_mode.endswith('_gated')
        if self.enhancement_mode.startswith('frozen'):
            with torch.no_grad():
                return enhance_same_size(self.enhancer, x, gated)
        return enhance_same_size(self.enhancer, x, gated)

    def _predict_once(self, x, profile=False, embed=None):
        if hasattr(self, 'enhancer'):
            x, _ = self.enhance_input(x)
        return super()._predict_once(x, profile, embed)

    def loss(self, batch, preds=None):
        if getattr(self, 'criterion', None) is None:
            self.criterion = self.init_criterion()
        x = batch['img']
        enhanced, curve = self.enhance_input(x)
        if preds is None:
            # Bypass the overridden predictor to avoid applying enhancement twice.
            preds = super()._predict_once(enhanced)
        # Here the enhancer pass only computes the regularisers.
        loss, parts = self.criterion(preds, batch)
        bright, tv = regularizers(x, enhanced, curve)
        reg = self.enhancement_config['bright_weight']*bright + self.enhancement_config['tv_weight']*tv
        parts = dict(parts)
        parts['enh_reg_loss'] = reg.detach()
        return torch.cat((loss.reshape(-1), (reg*x.shape[0]).reshape(1))), parts


class EnhancementTrainer(DetectionTrainer):
    def __init__(self, *args, enhancement_mode='frozen', **kwargs):
        self.enhancement_mode = enhancement_mode
        super().__init__(*args, **kwargs)
        # Fail on CUDA OOM instead of silently halving the batch size.
        self._oom_retries = 3

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = EnhancedDetector(cfg=cfg, nc=self.data['nc'], ch=self.data['channels'],
                                 verbose=verbose, mode=self.enhancement_mode)
        self.set_model_names_for_load(model)
        if weights is not None:
            model.load(weights, verbose=verbose)
        return model

    def build_optimizer(self, model, name='auto', lr=0.001, momentum=0.9, decay=1e-5, iterations=1e5):
        if name != 'AdamW':
            raise ValueError('This controlled experiment requires the baseline AdamW optimizer')
        # Ultralytics re-enables frozen params: re-freeze and drop them from the optimizer.
        joint = model.apply_enhancer_freeze()
        optimizer = super().build_optimizer(model, name, lr, momentum, decay, iterations)
        enhancer_ids = {id(p) for p in model.enhancer.parameters()}
        additions = []
        for group in optimizer.param_groups:
            enhance_params = [p for p in group['params'] if id(p) in enhancer_ids]
            group['params'] = [p for p in group['params'] if id(p) not in enhancer_ids]
            if joint and enhance_params:
                new_group = {k: v for k, v in group.items() if k != 'params'}
                new_group.update(params=enhance_params, lr=lr*0.1,
                                 param_group='enhancer_'+group.get('param_group', 'weight'))
                # Separate group so the detector's bias warm-up LR is not applied here.
                additions.append(new_group)
        for group in additions:
            optimizer.add_param_group(group)
        ids = [id(p) for group in optimizer.param_groups for p in group['params']]
        if len(ids) != len(set(ids)):
            raise RuntimeError('A parameter appears in multiple optimizer groups')
        if joint and not enhancer_ids.issubset(set(ids)):
            raise RuntimeError('Trainable enhancer parameters missing from optimizer')
        if not joint and enhancer_ids.intersection(ids):
            raise RuntimeError('Frozen enhancer parameters incorrectly included in optimizer')
        print(f'Enhancer protocol: mode={model.enhancement_mode}, trainable={joint}, '
              f'learning_rate={lr*0.1 if joint else 0.0}; detector learning_rate={lr}')
        return optimizer
