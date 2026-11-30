"""Verify the fixed custom test split without changing it."""
import csv
import json
import math
import os
from pathlib import Path
import shutil

from PIL import Image
from common import sha

COUNTS = dict(train=5000, val=1000, test=3929, positives=853, boxes=2882)


def inspect_holdout(project, expected=None):
    import yaml
    expected = COUNTS if expected is None else expected
    root = project/'datasets/night_pedestrian_v1'
    cfg = yaml.safe_load((root/'data.yaml').read_text())
    if Path(cfg['path']).resolve() != root.resolve() or cfg.get('test') != 'images/test':
        raise RuntimeError('Dataset YAML no longer points to the original custom test split.')
    with (root/'manifest.csv').open(encoding='utf-8-sig', newline='') as f:
        manifest = list(csv.DictReader(f))
    splits = {s: [r for r in manifest if r['split']==s] for s in ('train', 'val', 'test')}
    if len(manifest) != sum(len(r) for r in splits.values()):
        raise RuntimeError('Unexpected split in the preparation manifest.')
    for split, records in splits.items():
        if len(records) != expected[split] or len({r['name'] for r in records}) != len(records):
            raise RuntimeError('Unexpected split size or duplicate filename: ' + split)
    for field in ('name', 'video_group', 'image_sha256'):
        sets = {s: {r[field] for r in records} for s, records in splits.items()}
        if any(not value for values in sets.values() for value in values):
            raise RuntimeError('Empty manifest identifier: ' + field)
        if sets['test'] & (sets['train'] | sets['val']):
            raise RuntimeError('Test overlaps with train/val in ' + field)
        if sets['train'] & sets['val']:
            raise RuntimeError('Train/val overlap in ' + field)
    annotations = json.loads((root/'annotations/test.json').read_text())
    amap = {r['name']: r for r in annotations}
    names = {r['name'] for r in splits['test']}
    if len(annotations) != len(names) or len(amap) != len(names) or set(amap) != names:
        raise RuntimeError('Test preparation annotations and manifest disagree.')
    images = {p.name for p in (root/'images/test').iterdir() if p.suffix.lower() in {'.jpg','.jpeg','.png'}}
    labels = {p.name for p in (root/'labels/test').glob('*.txt')}
    if images != names or labels != {Path(n).stem+'.txt' for n in names}:
        raise RuntimeError('Test image/label membership changed.')
    records = []
    for row in splits['test']:
        name = row['name']
        if Path(name).name != name or '\\' in name or row['source_split'] != 'val' or row['timeofday'] != 'night':
            raise RuntimeError('Unexpected test source or filename: ' + name)
        image = root/'images/test'/name
        label = root/'labels/test'/(Path(name).stem+'.txt')
        if sha(image) != row['image_sha256']:
            raise RuntimeError('Test image differs from preparation manifest: ' + name)
        with Image.open(image) as im:
            width, height = im.size
            im.verify()
        if (width, height) != (1280, 720):
            raise RuntimeError('Unexpected image dimensions: ' + name)
        yolo = amap[name]['yolo']
        lines = ['0 ' + ' '.join(f'{v:.10f}' for v in box) for box in yolo]
        text = '\n'.join(lines) + ('\n' if lines else '')
        if label.read_text() != text or len(lines) != int(row['pedestrian_boxes']):
            raise RuntimeError('Test labels differ from preparation annotations: ' + name)
        boxes = []
        # Use the rounded YOLO label text the framework reads.
        for line in lines:
            _, x, y, w, h = map(float, line.split())
            if not all(math.isfinite(v) for v in (x,y,w,h)) or not (0<=x<=1 and 0<=y<=1 and 0<w<=1 and 0<h<=1):
                raise RuntimeError('Invalid normalized test box: ' + name)
            boxes.append([max(0,(x-w/2)*width), max(0,(y-h/2)*height),
                          min(width,(x+w/2)*width), min(height,(y+h/2)*height)])
        records.append(dict(name=name, image=str(image), label=str(label),
                            image_sha256=row['image_sha256'], label_sha256=sha(label),
                            original_hw=[height,width], gt_xyxy=boxes))
    if sum(bool(r['gt_xyxy']) for r in records) != expected['positives'] or sum(len(r['gt_xyxy']) for r in records) != expected['boxes']:
        raise RuntimeError('Unexpected test positive-image or pedestrian-box count.')
    return records


def stage_holdout(records, out):
    (out/'images/test').mkdir(parents=True)
    (out/'labels/test').mkdir(parents=True)
    for r in records:
        target = out/'images/test'/r['name']
        try:
            os.link(r['image'], target)
        except OSError:
            shutil.copy2(r['image'], target)
        shutil.copy2(r['label'], out/'labels/test'/(Path(r['name']).stem+'.txt'))
    data = out/'test_only.yaml'
    # Schema requires train/val entries; only the test split is evaluated.
    data.write_text('path: '+json.dumps(str(out.resolve()))+
                    '\ntrain: images/test\nval: images/test\ntest: images/test\nnames:\n  0: pedestrian\n', encoding='utf-8')
    return data
