#!/usr/bin/env python3
"""Train one arm of the fusion comparison (defaults: BDD100K laptop protocol).

  raw            image -> YOLOv8n
  frozen         image -> frozen Zero-DCE++ -> YOLOv8n
  hand_gate      x + (1-Y)^2 (E(x)-x), frozen enhancer
  input_gate     x + g (E(x)-x), g learned
  feature_gate   F_raw + g (F_enh - F_raw) at P3, g learned
  fixed_gate     feature_gate with g = 0.5, not learned
  fixed_joint    fixed_gate + Zero-DCE++ fine-tuned by the detection loss
  raw_p2         raw with the stride-4 P2 head
  fixed_gate_p2  fixed_gate with the P2 head
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO / 'night_enhancement_v1')]

os.environ.setdefault('YOLO_OFFLINE', 'true')
os.environ.setdefault('YOLO_AUTOINSTALL', 'false')

ARMS = ('raw', 'frozen', 'hand_gate', 'input_gate', 'feature_gate', 'fixed_gate', 'fixed_joint',
        'raw_p2', 'fixed_gate_p2')
COCO_SHA = 'f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36'
PRIMARY = 'metrics/mAP50-95(B)'


def make_cfg(args):
    cfg = yaml.safe_load((REPO / 'reference_config/baseline_args_reference.yaml').read_text())
    for key in ('save_dir', 'cfg'):
        cfg.pop(key, None)
    scale = dict(epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, nbs=args.nbs or args.batch,
                 device=args.device, workers=0 if args.device == 'cpu' else args.workers, cache=False,
                 amp=args.device != 'cpu',
                 plots=False, save_period=-1, fraction=args.fraction,
                 warmup_bias_lr=args.warmup_bias_lr)
    cfg.update(scale)
    if args.arm.endswith('_p2'):
        # yolov8n-p2 with every matching COCO tensor transferred
        cfg.update(model='yolov8n-p2.yaml', pretrained=str(args.weights))
        scale['model'] = 'yolov8n-p2.yaml'
    else:
        cfg.update(model=str(args.weights))
    cfg.update(data=str(args.data), project=str(args.out.parent),
               name=args.out.name, seed=args.seed, exist_ok=False, resume=False, compile=False,
               patience=0, val=True, deterministic=True)
    return cfg, scale


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--arm', choices=ARMS, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True, help='COCO yolov8n.pt')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--device', default='0')
    p.add_argument('--fuse-at', type=int, default=4)
    p.add_argument('--gate-init', type=float, default=0.5)
    p.add_argument('--fixed-value', type=float, default=0.5, help='constant g for the fixed_* arms')
    p.add_argument('--fraction', type=float, default=1.0, help='<1 only for smoke tests')
    p.add_argument('--warmup-bias-lr', type=float, default=0.1)
    p.add_argument('--nbs', type=int, default=64, help='nominal batch (gradient accumulation)')
    p.add_argument('--workers', type=int, default=4, help='ignored on CPU')
    args = p.parse_args()
    args.out = args.out.resolve()
    if args.out.exists():
        raise FileExistsError(f'Run exists, no overwrite: {args.out}')
    cfg, scale = make_cfg(args)

    from ultralytics.models.yolo.detect import DetectionTrainer
    if args.arm in ('raw', 'raw_p2'):
        trainer = DetectionTrainer(overrides=cfg)
    elif args.arm in ('frozen', 'hand_gate'):
        from night_joint import EnhancementTrainer
        from run_experiment import pin_frozen_ema, verify_frozen
        trainer = EnhancementTrainer(overrides=cfg, enhancement_mode='frozen' if args.arm == 'frozen' else 'frozen_gated')
        trainer.add_callback('on_train_batch_end', pin_frozen_ema)
        trainer.add_callback('on_train_end', verify_frozen)
    else:
        from fusion_model import FusionTrainer, pin_frozen_enhancer
        fixed = args.arm in ('fixed_gate', 'fixed_joint', 'fixed_gate_p2')
        fusion = 'feature_gate' if fixed else args.arm
        trainer = FusionTrainer(overrides=cfg, fusion=fusion, fuse_at=args.fuse_at, gate_init=args.gate_init,
                                fixed_gate=args.fixed_value if fixed else None,
                                train_enhancer=args.arm == 'fixed_joint')
        trainer.add_callback('on_train_batch_end', pin_frozen_enhancer)

    gate_log = []

    def lock_batch(t):
        # Ultralytics halves the batch after an OOM; keep it fixed for every arm.
        if t.batch_size != args.batch or t.args.batch != args.batch:
            raise RuntimeError(f'Batch changed to {t.batch_size}; rerun with a smaller --batch '
                               'and keep --nbs 64 instead.')
        t._oom_retries = 3
        if t.device.type == 'cuda':
            import torch
            torch.cuda.reset_peak_memory_stats(t.device)

    def log_gate(t):
        m = t.model
        if getattr(m, 'last_gate', None) is not None:
            g = m.last_gate.float()
            row = dict(epoch=t.epoch + 1, mean=float(g.mean()), std=float(g.std()),
                       p05=float(g.flatten().quantile(.05)), p95=float(g.flatten().quantile(.95)))
            if t.device.type == 'cuda':
                import torch
                row['gpu_peak_gb'] = round(torch.cuda.max_memory_allocated(t.device) / 1024**3, 2)
            if getattr(m, 'train_enhancer', False):   # drift from the official Zero-DCE++ weights
                from night_joint import new_enhancer
                ref = log_gate.__dict__.setdefault('ref', new_enhancer().state_dict())
                cur = m.enhancer.state_dict()
                num = sum(float((cur[k].detach().float().cpu() - ref[k].float()).pow(2).sum()) for k in ref)
                den = sum(float(ref[k].float().pow(2).sum()) for k in ref)
                row['enhancer_rel_change'] = (num / den) ** 0.5
            if getattr(t, 'scaler', None) is not None and t.scaler.is_enabled():
                row['amp_scale'] = float(t.scaler.get_scale())
            gate_log.append(row)
            (t.save_dir / 'gate_log.json').write_text(json.dumps(gate_log, indent=1))

    def protocol(t):
        import torch
        import ultralytics
        coco = hashlib.sha256(Path(args.weights).read_bytes()).hexdigest() == COCO_SHA
        if not coco:
            print('WARNING: weights are not the original COCO yolov8n.pt', flush=True)
        (t.save_dir / 'arm_protocol.json').write_text(json.dumps(dict(
            arm=args.arm, seed=args.seed, scale_overrides=scale, data=str(args.data),
            torch=torch.__version__, ultralytics=ultralytics.__version__, coco_weights_match=coco,
            gpu=torch.cuda.get_device_name(0) if t.device.type == 'cuda' else None,
            enhancement=getattr(t.model, 'enhancement_config', None),
            parameters=sum(q.numel() for q in t.model.parameters()),
            trainable_parameters=sum(q.numel() for q in t.model.parameters() if q.requires_grad),
            selection='best validation AP50-95 checkpoint; test split untouched during training'), indent=2))

    trainer.add_callback('on_train_start', protocol)
    trainer.add_callback('on_train_epoch_start', lock_batch)
    trainer.add_callback('on_train_epoch_end', log_gate)
    started = time.perf_counter()
    trainer.train()
    import csv
    with (args.out / 'results.csv').open() as f:
        rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]
    best = max(rows, key=lambda r: float(r[PRIMARY]))
    (args.out / 'completion.json').write_text(json.dumps(dict(
        status='complete', arm=args.arm, seed=args.seed, epochs=len(rows),
        best_epoch=int(float(best['epoch'])), best_val_ap5095=float(best[PRIMARY]),
        best_val_ap50=float(best['metrics/mAP50(B)']), wall_seconds=time.perf_counter() - started), indent=2))
    print('ARM COMPLETE', args.arm, flush=True)


if __name__ == '__main__':
    main()
