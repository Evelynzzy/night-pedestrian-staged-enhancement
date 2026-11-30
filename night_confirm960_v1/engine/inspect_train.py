import json
from pathlib import Path
from run_resolution_diagnostic import sha
import csv

def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def inspect_training_data(project):
    """Check the training split against the dataset preparation records."""
    import yaml
    root = project / 'datasets/night_pedestrian_v1'
    cfg = yaml.safe_load((root / 'data.yaml').read_text())
    if Path(cfg['path']).resolve() != root.resolve() or cfg.get('train') != 'images/train' or cfg.get('val') != 'images/val':
        raise RuntimeError('Raw data.yaml no longer points to the original train/val partitions.')
    records = [r for r in read_csv(root / 'manifest.csv') if r['split'] in ('train', 'val')]
    train = [r for r in records if r['split'] == 'train']
    val = [r for r in records if r['split'] == 'val']
    if len(train) != 5000 or len(val) != 1000:
        raise RuntimeError('Expected unchanged 5000 train / 1000 val images.')
    for field in ('name', 'video_group', 'image_sha256'):
        if {r[field] for r in train} & {r[field] for r in val}:
            raise RuntimeError('Train/val overlap in ' + field)
    annotations = json.loads((root / 'annotations/train.json').read_text())
    amap = {r['name']: r for r in annotations}
    names = {r['name'] for r in train}
    if len(names) != 5000 or len(amap) != 5000 or set(amap) != names:
        raise RuntimeError('Training manifest and preparation annotations disagree.')
    actual_names = {p.name for p in (root / 'images/train').iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png'}}
    if actual_names != names:
        raise RuntimeError('Training image set changed.')
    if {p.stem for p in (root / 'labels/train').glob('*.txt')} != {Path(n).stem for n in names}:
        raise RuntimeError('Training label set changed.')
    snapshot = []
    boxes = positives = 0
    for r in train:
        name = r['name']
        if Path(name).name != name:
            raise RuntimeError('Unexpected training filename.')
        image = root / 'images/train' / name
        label = root / 'labels/train' / (Path(name).stem + '.txt')
        expected_lines = ['0 ' + ' '.join(f'{v:.10f}' for v in b) for b in amap[name]['yolo']]
        expected_text = '\n'.join(expected_lines) + ('\n' if expected_lines else '')
        if label.read_text() != expected_text or sha(image) != r['image_sha256']:
            raise RuntimeError('Training bytes differ from preparation records: ' + name)
        if len(expected_lines) != int(r['pedestrian_boxes']):
            raise RuntimeError('Training annotation count mismatch: ' + name)
        boxes += len(expected_lines)
        positives += bool(expected_lines)
        snapshot.append(dict(image=str(image), label=str(label), image_sha256=r['image_sha256'], label_sha256=sha(label)))
    if (positives, boxes) != (4000, 13186):
        raise RuntimeError('Unexpected training positive-image or box count.')
    print('Verified original train: 5000 images, 4000 positives, 13186 boxes.', flush=True)
    return snapshot
