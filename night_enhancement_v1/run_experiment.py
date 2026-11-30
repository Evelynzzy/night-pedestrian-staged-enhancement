#!/usr/bin/env python3
"""Shared training setup for the raw / frozen / joint enhancement experiments."""

import argparse
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import ultralytics
import yaml
from ultralytics import YOLO
from ultralytics.utils import DEFAULT_CFG_DICT
from ultralytics.utils.torch_utils import init_seeds

from night_joint import EnhancedDetector, EnhancementTrainer, MODES, ROOT, WEIGHTS


def load_config(project, mode, seed, name=None):
    source = project / 'runs/baseline_raw_e100_s42/args.yaml'
    cfg = yaml.safe_load(source.read_text(encoding='utf-8'))
    required = dict(epochs=100, imgsz=640, batch=32, optimizer='AdamW', lr0=0.001,
                    seed=42, cos_lr=True, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
                    mosaic=0.0, mixup=0.0, patience=0)
    for key, value in required.items():
        if cfg.get(key) != value:
            raise ValueError(f'Baseline setting differs: {key}={cfg.get(key)!r}; expected {value!r}')
    for key in ('save_dir', 'cfg'):
        cfg.pop(key, None)
    run_name = name or f'zdce_{mode}_e100_s{seed}'
    if Path(run_name).name != run_name:
        raise ValueError('Experiment name must be one directory name')
    cfg.update(model=str(project/'yolov8n.pt'),
               data=str(project/'datasets/night_pedestrian_v1/data.yaml'),
               project=str(project/'runs'), name=run_name, seed=seed,
               resume=False, exist_ok=False, compile=False, save_period=10,
               device=0)
    if not Path(cfg['model']).is_file():
        raise FileNotFoundError(f"Original COCO pretrained weights missing: {cfg['model']}")
    return cfg, source


def save_protocol(trainer):
    destination = trainer.save_dir
    model = trainer.model
    report = dict(method=model.enhancement_mode, enhancement=model.enhancement_config,
                  enhancer_parameters=sum(p.numel() for p in model.enhancer.parameters()),
                  enhancer_trainable=all(p.requires_grad for p in model.enhancer.parameters()),
                  total_parameters=sum(p.numel() for p in model.parameters()),
                  torch_version=torch.__version__, ultralytics_version=ultralytics.__version__,
                  detector_initialization=trainer.args.model, data=trainer.args.data,
                  seed=trainer.args.seed, epochs=trainer.args.epochs,
                  pipeline='YOLO geometry/letterbox then online RGB enhancement then unchanged detector',
                  test_evaluated=False)
    (destination/'enhancement_protocol.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    code_dir=destination/'code_snapshot'; code_dir.mkdir(exist_ok=True)
    for rel in ('night_joint.py', 'run_experiment.py', 'vendor/__init__.py', 'vendor/zero_dce_official.py',
                'vendor/UPSTREAM_README.md', 'THIRD_PARTY.md', 'weights/zero_dce_pp_Epoch99.pth'):
        target=code_dir/rel;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/rel,target)


def verify_frozen(trainer):
    if not trainer.model.enhancement_mode.startswith('frozen'):
        return
    original=torch.load(WEIGHTS, map_location='cpu', weights_only=True)
    for key,tensor in trainer.model.enhancer.state_dict().items():
        if not torch.equal(tensor.detach().cpu(), original[key]):
            raise RuntimeError(f'Frozen enhancer unexpectedly changed: {key}')
    print('Frozen enhancer verified: weights unchanged after training.')


def pin_frozen_ema(trainer):
    # EMA can drift frozen weights by rounding; restore them before validation.
    if trainer.model.enhancement_mode.startswith('frozen') and trainer.ema is not None:
        trainer.ema.ema.enhancer.load_state_dict(trainer.model.enhancer.state_dict())


def runtime_check(cfg, mode, device, batch_size):
    if device != 'cpu' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; do not launch the full dataset on CPU')
    init_seeds(cfg['seed'], deterministic=True)
    pretrained=YOLO(cfg['model']).model
    model=EnhancedDetector(pretrained.yaml.copy(), nc=1, verbose=False, mode=mode)
    model.names={0:'pedestrian'}
    model.load(pretrained,verbose=False)
    model.args=SimpleNamespace(**{**DEFAULT_CFG_DICT, **cfg})
    model=model.to(device).train()
    for name,p in model.named_parameters():
        if '.dfl' in name: p.requires_grad_(False)
    model.apply_enhancer_freeze()
    if device != 'cpu':torch.cuda.reset_peak_memory_stats()
    x=torch.rand(batch_size,3,cfg['imgsz'],cfg['imgsz'],device=device)*0.3
    x[:,:,100:150,100:150]=0.95
    batch=dict(img=x,batch_idx=torch.arange(batch_size,device=device,dtype=torch.float32),
               cls=torch.zeros(batch_size,1,device=device),
               bboxes=torch.tensor([[0.5,0.5,0.1,0.3]],device=device).repeat(batch_size,1))
    with torch.autocast(device_type='cuda',enabled=device!='cpu'):
        loss,parts=model(batch)
        loss=loss.sum()
    if not torch.isfinite(loss):raise RuntimeError('Non-finite smoke-test loss')
    loss.backward()
    enhancer_grads=[p.grad for p in model.enhancer.parameters() if p.grad is not None]
    if mode.startswith('joint'):
        if not enhancer_grads or not all(torch.isfinite(g).all() for g in enhancer_grads):
            raise RuntimeError('Enhancer gradient is missing or non-finite')
        if not any(torch.count_nonzero(g)>0 for g in enhancer_grads):
            raise RuntimeError('Enhancer receives only zero gradients')
    elif enhancer_grads:
        raise RuntimeError('Frozen enhancer received gradients')
    result=dict(status='PASS',mode=mode,batch=batch_size,imgsz=cfg['imgsz'],
                loss=float(loss.detach()),enhancer_has_gradients=bool(enhancer_grads),
                parameters=sum(p.numel() for p in model.parameters()),
                max_allocated_gib=torch.cuda.max_memory_allocated()/1024**3 if device!='cpu' else None,
                note='Synthetic forward/backward check; not a detection metric or full-training memory maximum.')
    print(json.dumps(result,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('check','train','val'))
    parser.add_argument('--mode',choices=MODES,default='frozen')
    parser.add_argument('--project-root',type=Path,default=Path('/root/autodl-tmp/night_project'))
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--device',default='0')
    parser.add_argument('--name',default=None)
    parser.add_argument('--weights',type=Path)
    parser.add_argument('--check-batch',type=int,default=32)
    args=parser.parse_args()
    if ultralytics.__version__!='8.4.157':
        raise RuntimeError(f'This adapter was tested with Ultralytics 8.4.157, got {ultralytics.__version__}. Do not auto-upgrade the experiment environment.')
    project=args.project_root.resolve()
    if args.action=='val':
        if args.weights is None:raise ValueError('Provide --weights for validation')
        result=YOLO(str(args.weights),task='detect').val(
            data=str(project/'datasets/night_pedestrian_v1/data.yaml'),split='val',
            imgsz=640,batch=64,device=args.device,workers=8,quantize=16,
            conf=0.001,iou=0.7,max_det=300,plots=True,
            project=str(project/'runs'),name=args.name or 'enhancement_best_val')
        print(result.results_dict)
        return
    cfg,source=load_config(project,args.mode,args.seed,args.name)
    if args.action=='check':
        runtime_check(cfg,args.mode,'cpu' if args.device=='cpu' else f'cuda:{args.device}',args.check_batch)
        return
    if args.device!='cpu' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    cfg['device']=args.device
    if (project/'runs'/cfg['name']).exists():
        raise FileExistsError(f"Run already exists: {project/'runs'/cfg['name']}; use a distinct --name")
    trainer=EnhancementTrainer(overrides=cfg,enhancement_mode=args.mode)
    trainer.add_callback('on_train_start',save_protocol)
    trainer.add_callback('on_train_batch_end',pin_frozen_ema)
    trainer.add_callback('on_train_end',verify_frozen)
    shutil.copy2(source,trainer.save_dir/'baseline_args_reference.yaml')
    trainer.train()


if __name__=='__main__':
    try:main()
    except Exception as exc:
        print(f'\nSTOPPED: {exc}',file=sys.stderr)
        raise
