"""Shared settings and integrity checks for the 960 px training runs."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys

os.environ.setdefault('YOLO_OFFLINE', 'true')
os.environ.setdefault('YOLO_AUTOINSTALL', 'false')
BUNDLE = Path(__file__).resolve().parent
PRIMARY = 'metrics/mAP50-95(B)'
KINDS = ('raw', 'frozen', 'staged')
COCO_SHA = 'f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36'
CODE_SHA = {
    'night_joint.py': '2fa75250ef0febb43cb9e0d6cd4b7de9dfc6675fd728cbd72687f8c074627089',
    'run_experiment.py': 'cc67ced9425abd943875b23671458217638b70a06d584090ff1c8a643b13f16f',
    'vendor/zero_dce_official.py': '508ad1b0eece0b2a99503ba8b4461a9695b79ecf1b30b046be16f7aaa99c20e3',
}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def csv_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]


def bootstrap(project, require_cuda=True):
    source = project / 'night_enhancement_v1'
    for relative, digest in CODE_SHA.items():
        if sha(source / relative) != digest:
            raise RuntimeError('Existing implementation changed: ' + relative)
    if sha(project / 'yolov8n.pt') != COCO_SHA:
        raise RuntimeError('Original COCO initialization is missing or changed.')
    sys.path.insert(0, str(source))
    import torch
    import ultralytics
    import night_joint
    if not torch.__version__.startswith('2.5.1') or ultralytics.__version__ != '8.4.157':
        raise RuntimeError('Use the existing PyTorch 2.5.1 / Ultralytics 8.4.157 environment; do not upgrade.')
    if require_cuda and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; no research training was started.')
    if require_cuda and torch.cuda.get_device_properties(0).total_memory < 20 * 1024**3:
        raise RuntimeError('This batch-32 protocol is for the rented 24-GB GPU.')
    return dict(torch=torch.__version__, ultralytics=ultralytics.__version__,
                gpu=torch.cuda.get_device_name(0) if require_cuda else None)


def make_config(project, kind, run, probe=False):
    from run_experiment import load_config
    mode = 'frozen' if kind in ('raw', 'frozen') else 'joint_plain'
    cfg, baseline = load_config(project, mode, 42, run.name)
    cfg.update(imgsz=960, project=str(run.parent.resolve()), name=run.name, device='0')
    if probe:
        cfg.update(epochs=1, plots=False, save_period=-1)
    if cfg.get('resume') or not cfg.get('save') or not cfg.get('val'):
        raise RuntimeError('Fresh training, checkpoint saving and per-epoch validation are required.')
    for key, expected in dict(batch=32, nbs=64, warmup_epochs=3, amp=True, fraction=1.0,
                              rect=False, multi_scale=0.0, deterministic=True,
                              scale=.25, fliplr=.5, lrf=.01, momentum=.9,
                              weight_decay=.0005, translate=.1).items():
        if cfg.get(key) != expected:
            raise RuntimeError(f'Unexpected inherited setting: {key}={cfg.get(key)!r}')
    return cfg, baseline


def source_hashes():
    return {p.name: sha(p) for p in sorted(BUNDLE.glob('*.py'))}


def validate_completed(run, cfg, kind):
    import yaml
    required = ('trial_completion.json', 'trial_protocol.json', 'args.yaml', 'results.csv',
                'weights/best.pt', 'weights/last.pt')
    if any(not (run / name).is_file() for name in required):
        raise RuntimeError('An incomplete run already exists; it will not be overwritten: ' + str(run))
    result = json.loads((run / 'trial_completion.json').read_text())
    protocol = json.loads((run / 'trial_protocol.json').read_text())
    if result.get('status') != 'complete' or result.get('kind') != kind or result.get('probe'):
        raise RuntimeError('Existing run is not a completed research trial: ' + str(run))
    if protocol['source_sha256'] != source_hashes():
        raise RuntimeError('Existing run used a different training driver: ' + str(run))
    actual = yaml.safe_load((run / 'args.yaml').read_text())
    mismatches = {k: [actual.get(k), v] for k, v in cfg.items()
                  if k != 'save_dir' and str(actual.get(k)) != str(v)}
    if mismatches:
        raise RuntimeError('Existing training configuration differs: ' + str(mismatches))
    rows = csv_rows(run / 'results.csv')
    if [int(float(r['epoch'])) for r in rows] != list(range(1, cfg['epochs'] + 1)):
        raise RuntimeError('Training did not complete the declared epoch count.')
    if not all(math.isfinite(float(r[PRIMARY])) for r in rows):
        raise RuntimeError('Non-finite validation metric.')
    for relative, digest in result['checkpoint_sha256'].items():
        if sha(run / relative) != digest:
            raise RuntimeError('Completed checkpoint changed: ' + str(run / relative))
    if kind == 'staged':
        stage = json.loads((run / 'stage_completion.json').read_text())
        if (stage['status'], stage['total_epochs'], stage['frozen_epochs'], stage['joint_epochs']) != ('complete', 100, 30, 70):
            raise RuntimeError('Staged schedule did not complete 30 frozen + 70 joint epochs.')
    return result
