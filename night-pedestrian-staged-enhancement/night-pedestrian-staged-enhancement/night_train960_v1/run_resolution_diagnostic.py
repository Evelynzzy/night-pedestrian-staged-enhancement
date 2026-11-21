#!/usr/bin/env python3
"""Compare 640 vs 960 px validation of existing checkpoints (no training, no test data)."""
import argparse
import csv
from datetime import datetime
from functools import partial
import gc
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
import zipfile

os.environ.setdefault('YOLO_OFFLINE', 'true')
os.environ.setdefault('YOLO_AUTOINSTALL', 'false')
BUNDLE = Path(__file__).resolve().parent
DEFAULT_PROJECT = Path('/root/autodl-tmp/night_project')
PRIMARY = 'metrics/mAP50-95(B)'
CODE_SHA = {
    'night_joint.py': '2fa75250ef0febb43cb9e0d6cd4b7de9dfc6675fd728cbd72687f8c074627089',
    'vendor/zero_dce_official.py': '508ad1b0eece0b2a99503ba8b4461a9695b79ecf1b30b046be16f7aaa99c20e3',
}
PROTOCOL = dict(split='val', batch=32, device=0, workers=8, quantize=16,
                conf=.001, iou=.7, max_det=300, rect=True, augment=False,
                plots=False, save=False, save_txt=False, save_json=False,
                cache=False, verbose=False)
REFERENCE_AP95_TOLERANCE = .001  # 0.1 pp consistency tolerance


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def dump(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def inspect_val(project, manifest):
    """Load and verify the 1,000 validation images and labels."""
    from PIL import Image
    source = project / 'datasets/night_pedestrian_v1'
    with Path(manifest).open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    names = {r['name'] for r in rows}
    if len(rows) != 1000 or len(names) != 1000:
        raise RuntimeError('Expected the original 1000-image manifest.')
    images = {p.name for p in (source/'images/val').iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png'}}
    labels = {p.name for p in (source/'labels/val').glob('*.txt')}
    if images != names or labels != {Path(n).stem + '.txt' for n in names}:
        raise RuntimeError('Validation image/label membership has changed.')
    records = []
    for row in rows:
        name = row['name']
        if Path(name).name != name or '\\' in name:
            raise RuntimeError('Unexpected manifest filename.')
        image = source/'images/val'/name
        label = source/'labels/val'/(Path(name).stem + '.txt')
        if sha(image) != row['image_sha256'] or sha(label) != row['label_sha256']:
            raise RuntimeError('Audited validation input changed: ' + name)
        with Image.open(image) as im:
            width, height = im.size
        if (width, height) != (1280, 720):
            raise RuntimeError('Unexpected original image size: ' + name)
        boxes = []
        for line in label.read_text().splitlines():
            if not line.strip():
                continue
            values = list(map(float, line.split()))
            if len(values) != 5 or values[0] != 0 or not all(math.isfinite(v) for v in values):
                raise RuntimeError('Invalid single-class annotation: ' + name)
            _, x, y, w, h = values
            if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                raise RuntimeError('Invalid normalized annotation: ' + name)
            boxes.append([max(0, (x-w/2)*width), max(0, (y-h/2)*height),
                          min(width, (x+w/2)*width), min(height, (y+h/2)*height)])
        if len(boxes) != int(row['pedestrian_boxes']):
            raise RuntimeError('GT count changed: ' + name)
        records.append(dict(name=name, image=str(image), label=str(label),
                            image_sha256=row['image_sha256'], label_sha256=row['label_sha256'],
                            original_hw=[height, width], gt_xyxy=boxes))
    if sum(bool(r['gt_xyxy']) for r in records) != 202 or sum(len(r['gt_xyxy']) for r in records) != 772:
        raise RuntimeError('Expected 202 positive images / 798 backgrounds / 772 boxes.')
    return records


def stage_val(records, out):
    """Build a read-only validation copy with its own labels and cache."""
    (out/'images/val').mkdir(parents=True)
    (out/'labels/val').mkdir(parents=True)
    for r in records:
        target = out/'images/val'/r['name']
        try:
            os.link(r['image'], target)
        except OSError:
            shutil.copy2(r['image'], target)
        shutil.copy2(r['label'], out/'labels/val'/(Path(r['name']).stem + '.txt'))
    data = out/'val_only.yaml'
    # Schema requires a train entry; no training is run.
    data.write_text('path: ' + json.dumps(str(out.resolve())) +
                    '\ntrain: images/val\nval: images/val\nnames:\n  0: pedestrian\n', encoding='utf-8')
    return data


def evaluate(weights, data, output, model_name, image_size, protocol):
    import numpy as np
    import torch
    from ultralytics import YOLO
    from capture_validator import CaptureValidator
    sink = []
    if torch.cuda.is_available() and str(protocol['device']) != 'cpu':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    model = YOLO(str(weights), task='detect')
    if len(model.names) != 1:
        raise RuntimeError('Expected a trained, single-class detector.')
    start = time.perf_counter()
    result = model.val(validator=partial(CaptureValidator, capture_sink=sink),
                       data=str(data), imgsz=image_size, **protocol,
                       project=str(output/'validation'), name=f'{model_name}_{image_size}', exist_ok=False)
    elapsed = time.perf_counter() - start
    metrics = {k: float(v) for k, v in result.results_dict.items()}
    ap = np.asarray(result.box.all_ap, dtype=float)
    if ap.shape != (1, 10) or not np.isfinite(ap).all():
        raise RuntimeError('Expected ten finite AP values for one pedestrian class.')
    entry = dict(model=model_name, imgsz=image_size, metrics=metrics,
                 ap_by_iou={f'{.50+i*.05:.2f}': float(v) for i, v in enumerate(ap[0])},
                 elapsed_seconds=elapsed,
                 framework_speed_ms={k: float(v) for k, v in result.speed.items()},
                 peak_cuda_allocated_gib=(float(torch.cuda.max_memory_allocated()/1024**3)
                                          if torch.cuda.is_available() and str(protocol['device']) != 'cpu' else None),
                 actual_network_shapes=sorted({tuple(r['network_hw']) for r in sink}))
    del model, result
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return entry, sink


def coordinates_match_one_to_one(a, b, tolerance=.05):
    """Check two unordered box sets match one-to-one within `tolerance` pixels."""
    import numpy as np
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        return False
    if not len(a):
        return True
    distances = np.max(np.abs(a[:, None, :] - b[None, :, :]), axis=2)
    neighbors = []
    for row in distances:
        candidates = np.flatnonzero(row <= tolerance)
        if not len(candidates):
            return False
        neighbors.append(candidates[np.argsort(row[candidates], kind='stable')].tolist())
    owner = [-1] * len(b)

    def assign(left, visited):
        for right in neighbors[left]:
            if visited[right]:
                continue
            visited[right] = True
            if owner[right] == -1 or assign(owner[right], visited):
                owner[right] = left
                return True
        return False

    for left in sorted(range(len(a)), key=lambda i: len(neighbors[i])):
        if not assign(left, [False] * len(b)):
            return False
    return True


def verify_capture(captured, originals):
    expected = {r['name']: r for r in originals}
    if len(captured) != len(expected) or {r['name'] for r in captured} != set(expected):
        raise RuntimeError('Captured image set differs from the declared val set.')
    for r in captured:
        source = expected[r['name']]
        if not coordinates_match_one_to_one(r['gt_xyxy'], source['gt_xyxy']):
            raise RuntimeError('GT coordinate conversion/count mismatch: ' + r['name'])
        if r['original_hw'] != source['original_hw']:
            raise RuntimeError('Image size mismatch: ' + r['name'])
        # Bin by original-image height so rounding cannot move a box across bins.
        r['gt_xyxy'] = source['gt_xyxy']


def save_predictions(path, captured):
    with gzip.open(path, 'wt', encoding='utf-8') as f:
        for row in captured:
            f.write(json.dumps(row, allow_nan=False) + '\n')


def archive(out):
    path = out.with_suffix('.zip')
    with zipfile.ZipFile(path, 'x', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            rel = p.relative_to(out)
            if p.is_file() and rel.parts[0] != '_data' and p.suffix not in {'.pt', '.pyc'}:
                z.write(p, str(rel))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=DEFAULT_PROJECT)
    args = parser.parse_args()
    project = args.project.resolve()
    specs = json.loads((BUNDLE/'models.json').read_text())
    for relative, digest in CODE_SHA.items():
        if sha(project/'night_enhancement_v1'/relative) != digest:
            raise RuntimeError('Enhancement source differs from the audited version: ' + relative)
    for spec in specs:
        if sha(project/spec['weights']) != spec['sha256']:
            raise RuntimeError('Missing or changed checkpoint: ' + spec['name'])
    sys.path.insert(0, str(project/'night_enhancement_v1'))
    import night_joint  # Register the existing enhanced checkpoint class.
    import torch
    import ultralytics
    from diagnostic_stats import summarize, HEIGHT_BINS
    if ultralytics.__version__ != '8.4.157' or not torch.__version__.startswith('2.5.1'):
        raise RuntimeError('Use the existing Ultralytics 8.4.157 / PyTorch 2.5.1 environment; do not upgrade.')
    if not torch.cuda.is_available():
        raise RuntimeError('The rented GPU is not available.')
    if torch.cuda.get_device_properties(0).total_memory < 20*1024**3:
        raise RuntimeError('This fixed batch-32 diagnosis is intended for the 24-GB server GPU.')
    if shutil.disk_usage(project).free < 2*1024**3:
        raise RuntimeError('Keep at least 2 GiB free for the diagnostic outputs.')
    records = inspect_val(project, BUNDLE/'review_manifest.csv')
    out = project/'diagnostics'/('resolution_diagnostic_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True, exist_ok=False)
    source = out/'code_snapshot'
    source.mkdir()
    for p in BUNDLE.iterdir():
        if p.is_file():
            shutil.copy2(p, source/p.name)
    report = dict(status='started', package_revision='1.1-no-scipy',
                  research_training_performed=False, test_evaluated=False,
                  environment=dict(torch=torch.__version__, ultralytics=ultralytics.__version__,
                                   gpu=torch.cuda.get_device_name(0)),
                  protocol=PROTOCOL, image_sizes=[640, 960], seed=42,
                  val_counts=dict(images=1000, positives=202, negatives=798, gt_boxes=772),
                  checkpoints=specs, experiments=[],
                  interpretation='Exploratory validation diagnosis; not a new method, final test, or proof of causality.',
                  matching='Supplementary counts use descending-confidence one-to-one GT matching; official AP is unchanged.',
                  height_bin_units='Original-image box height in pixels; custom diagnostic bins, not COCO AP_small.',
                  reference_check='Historical references use batch=64; all new passes use batch=32. 640 AP95 tolerance is 0.10 pp.',
                  speed_note='Framework batch profiling includes enhancement; not a controlled batch-1 deployment benchmark.')
    start = time.perf_counter()
    ap_rows, error_rows, image_rows, gt_rows = [], [], [], []
    try:
        data = stage_val(records, out/'_data')
        dump(out/'inputs.json', records)
        heights = [box[3]-box[1] for r in records for box in r['gt_xyxy']]
        distribution = [dict(group=label, gt_boxes=sum(lo <= h < hi for h in heights)) for lo, hi, label in HEIGHT_BINS]
        write_csv(out/'gt_height_distribution.csv', distribution)
        print('PRECHECK PASSED: original 1000-image val; six validation passes; no training.', flush=True)
        # Run all 640 px references before the 960 px passes.
        for size in (640, 960):
            for spec in specs:
                print(f'VALIDATING {spec["name"]} at {size}', flush=True)
                entry, captured = evaluate(project/spec['weights'], data, out, spec['name'], size, PROTOCOL)
                verify_capture(captured, records)
                save_predictions(out/f'predictions_{spec["name"]}_{size}.jsonl.gz', captured)
                report['experiments'].append(entry)
                if size == 640:
                    difference = entry['metrics'][PRIMARY] - spec['reference_full_val'][PRIMARY]
                    entry['reference_ap95_difference_pp'] = difference*100
                    if abs(difference) > REFERENCE_AP95_TOLERANCE:
                        raise RuntimeError('640 result differs by more than 0.10 pp from its verified reference: ' + spec['name'])
                ap_rows.append(dict(model=spec['name'], imgsz=size, images=len(captured),
                                    AP50=entry['ap_by_iou']['0.50'], AP75=entry['ap_by_iou']['0.75'],
                                    AP50_95=entry['metrics'][PRIMARY],
                                    elapsed_seconds=entry['elapsed_seconds'],
                                    peak_cuda_allocated_gib=entry['peak_cuda_allocated_gib']))
                totals, by_image, by_gt = summarize(captured, spec['name'], size)
                error_rows.extend(totals)
                image_rows.extend(by_image)
                gt_rows.extend(by_gt)
                write_csv(out/'metrics.csv', ap_rows)
                write_csv(out/'error_summary.csv', error_rows)
                write_csv(out/'per_image_errors.csv', image_rows)
                write_csv(out/'per_gt_diagnostics.csv', gt_rows)
                dump(out/'report.json', report)
                print(f'DONE {spec["name"]} {size}: AP50-95={100*entry["metrics"][PRIMARY]:.4f}%', flush=True)
                del captured
        report['resolution_differences_pp'] = []
        for spec in specs:
            lo = next(r for r in ap_rows if r['model']==spec['name'] and r['imgsz']==640)
            hi = next(r for r in ap_rows if r['model']==spec['name'] and r['imgsz']==960)
            report['resolution_differences_pp'].append(dict(model=spec['name'], **{
                k+'_960_minus_640_pp': 100*(hi[k]-lo[k]) for k in ('AP50', 'AP75', 'AP50_95')}))
        for r in records:
            if sha(r['image']) != r['image_sha256'] or sha(r['label']) != r['label_sha256']:
                raise RuntimeError('An original validation input changed during evaluation.')
        for spec in specs:
            if sha(project/spec['weights']) != spec['sha256']:
                raise RuntimeError('An original checkpoint changed during evaluation.')
        report['original_validation_data_and_checkpoints_unchanged_verified'] = True
        report['status'] = 'complete'
    except Exception:
        report['status'] = 'failed'
        report['error'] = traceback.format_exc()
        raise
    finally:
        report['wall_seconds'] = time.perf_counter() - start
        dump(out/'report.json', report)
        path = archive(out)
        print('DIAGNOSTIC STATUS:', report['status'], flush=True)
        print('SEND THIS ZIP:', path, flush=True)


if __name__ == '__main__':
    main()
