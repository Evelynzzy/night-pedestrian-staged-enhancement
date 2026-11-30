#!/usr/bin/env python3
"""Evaluate every finished run (runs/<arm>_s<seed>/) once on the BDD100K night test split.

    python night_fusion_v1\\evaluate_bdd_test.py --data datasets\\night_pedestrian_v1 --runs runs --device 0

AP from the Ultralytics validator, recall at conf 0.25 / IoU 0.5 by pedestrian height and
lighting, false detections on pedestrian-free images, and gate statistics for gated arms.
Runs that already have a result JSON are skipped.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'night_enhancement_v1')]

ARMS = ['raw', 'frozen', 'hand_gate', 'input_gate', 'fixed_gate', 'fixed_joint', 'feature_gate',
        'raw_p2', 'fixed_gate_p2']
GATED = {'input_gate', 'feature_gate'}
CONF, IOU_MATCH = 0.25, 0.5
H_BINS = [(0, 32, '<32'), (32, 64, '32-64'), (64, 128, '64-128'), (128, 1e9, '>=128')]
LIGHTS = ['dark', 'dim', 'lit', 'glare']


def load_gt(data):
    """Pixel boxes and lighting stratum for every test image (computed once)."""
    import cv2
    rows = []
    for img_path in sorted((data / 'images/test').iterdir()):
        if img_path.suffix.lower() not in {'.jpg', '.jpeg', '.png'}:
            continue
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        h, w = bgr.shape[:2]
        luma = (0.114 * bgr[..., 0] + 0.587 * bgr[..., 1] + 0.299 * bgr[..., 2]) / 255.0
        clipped = bgr.max(axis=2) >= 243
        boxes = []
        label = data / 'labels/test' / (img_path.stem + '.txt')
        text = label.read_text(encoding='utf-8') if label.exists() else ''
        for line in text.split('\n'):
            if not line.strip():
                continue
            _, cx, cy, bw, bh = map(float, line.split())
            x1, y1, x2, y2 = (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h
            ix1, iy1, ix2, iy2 = max(0, int(x1)), max(0, int(y1)), min(w, math.ceil(x2)), min(h, math.ceil(y2))
            pw = x2 - x1
            ex1, ex2 = max(0, int(x1 - pw)), min(w, math.ceil(x2 + pw))
            box_luma = float(luma[iy1:iy2, ix1:ix2].mean()) if ix2 > ix1 and iy2 > iy1 else 0.0
            ring = clipped[iy1:iy2, ex1:ex2]   # box +- one box width
            clip_frac = float(ring.mean()) if ring.size else 0.0
            light = 'glare' if clip_frac >= 0.02 else 'dark' if box_luma < 0.10 else 'dim' if box_luma < 0.25 else 'lit'
            boxes.append(dict(box=[x1, y1, x2, y2], height=y2 - y1, light=light,
                              hbin=next(n for lo, hi, n in H_BINS if lo <= y2 - y1 < hi)))
        rows.append(dict(path=img_path, size=(w, h), boxes=boxes))
    return rows


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def match(gts, preds):
    pairs = sorted(((iou(g, p), i, j) for i, g in enumerate(gts) for j, p in enumerate(preds)), reverse=True)
    hit, used = [False] * len(gts), set()
    for v, i, j in pairs:
        if v < IOU_MATCH:
            break
        if not hit[i] and j not in used:
            hit[i] = True; used.add(j)
    return hit


class Pearson:
    def __init__(self):
        self.n = self.sx = self.sy = self.sxx = self.syy = self.sxy = 0.0

    def add(self, x, y):
        x, y = x.astype(np.float64).ravel(), y.astype(np.float64).ravel()
        self.n += x.size; self.sx += x.sum(); self.sy += y.sum()
        self.sxx += (x * x).sum(); self.syy += (y * y).sum(); self.sxy += (x * y).sum()

    def value(self):
        cov = self.sxy / self.n - self.sx * self.sy / self.n ** 2
        vx = self.sxx / self.n - (self.sx / self.n) ** 2
        vy = self.syy / self.n - (self.sy / self.n) ** 2
        return float(cov / math.sqrt(vx * vy)) if vx > 0 and vy > 0 else None


def gate_stats(model_path, gt, imgsz, device):
    import cv2
    import torch
    import torch.nn.functional as F
    from ultralytics import YOLO
    from fusion_model import photometric_cues
    dev = torch.device('cuda:0' if str(device) not in ('cpu',) and torch.cuda.is_available() else 'cpu')
    model = YOLO(str(model_path)).model.float().eval().to(dev)
    in_box = {k: [] for k in LIGHTS}
    background, corr_luma, corr_clip = [], Pearson(), Pearson()
    with torch.no_grad():
        for row in gt:
            rgb = cv2.cvtColor(cv2.imread(str(row['path'])), cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            r = min(imgsz / h, imgsz / w)
            nh, nw = round(h * r), round(w * r)
            ph, pw = (-nh) % 32, (-nw) % 32
            top, left = ph // 2, pw // 2
            img = cv2.copyMakeBorder(cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR),
                                     top, ph - top, left, pw - left, cv2.BORDER_CONSTANT, value=(114, 114, 114))
            x = torch.from_numpy(img).permute(2, 0, 1)[None].float().div(255).to(dev)
            model(x)
            g = model.last_gate.float()
            if g.shape[-1] > x.shape[-1] // 8:   # input_gate map -> 1/8
                g = F.avg_pool2d(g, 8)
            cues = F.adaptive_avg_pool2d(photometric_cues(x, model.enhance(x)), g.shape[-2:])
            s = x.shape[-1] / g.shape[-1]
            g, cues = g[0, 0].cpu().numpy(), cues[0].cpu().numpy()
            valid = np.zeros_like(g, bool)
            valid[int(top / s):math.ceil((top + nh) / s), int(left / s):math.ceil((left + nw) / s)] = True
            inside = np.zeros_like(valid)
            for b in row['boxes']:
                x1, y1, x2, y2 = b['box']
                gx1, gy1 = int((x1 * r + left) / s), int((y1 * r + top) / s)
                gx2 = max(gx1 + 1, math.ceil((x2 * r + left) / s)); gy2 = max(gy1 + 1, math.ceil((y2 * r + top) / s))
                in_box[b['light']].append(float(g[gy1:gy2, gx1:gx2].mean()))
                inside[gy1:gy2, gx1:gx2] = True
            if (valid & ~inside).any():
                background.append(float(g[valid & ~inside].mean()))
            corr_luma.add(g[valid], cues[0][valid]); corr_clip.add(g[valid], cues[1][valid])
    return dict(gate_in_boxes={k: dict(n=len(v), mean=float(np.mean(v)) if v else None) for k, v in in_box.items()},
                gate_background=float(np.mean(background)) if background else None,
                corr_gate_luminance=corr_luma.value(), corr_gate_clipped=corr_clip.value())


def evaluate_run(run, data, gt, args):
    from ultralytics import YOLO
    best = run / 'weights/best.pt'
    started = time.perf_counter()
    model = YOLO(str(best))
    m = model.val(data=str(data / 'data.yaml'), split='test', imgsz=args.imgsz, batch=args.batch, conf=0.001,
                  iou=0.7, max_det=300, device=args.device, workers=args.workers, plots=False, verbose=False,
                  project=str(args.out), name=run.name + '_val', exist_ok=True)
    ap = dict(ap50=float(m.box.map50), ap75=float(m.box.map75), ap5095=float(m.box.map),
              precision=float(m.box.mp), recall=float(m.box.mr))
    hits, neg_fp, neg_n = [], 0, 0
    for row in gt:   # one image per call keeps RAM bounded
        res = model.predict(str(row['path']), imgsz=args.imgsz, conf=CONF, iou=0.7, device=args.device,
                            verbose=False)[0]
        preds = res.boxes.xyxy.cpu().numpy().tolist()
        if not row['boxes']:
            neg_n += 1; neg_fp += bool(preds)
            continue
        for b, h in zip(row['boxes'], match([b['box'] for b in row['boxes']], preds)):
            hits.append((h, b['hbin'], b['light']))

    def rec(sel):
        sel = list(sel)
        return dict(n=len(sel), recall=float(np.mean([h for h, *_ in sel])) if sel else None)
    out = dict(run=run.name, arm=run.name.rsplit('_s', 1)[0], seed=int(run.name.rsplit('_s', 1)[1]),
               checkpoint=str(best), test_ap=ap,
               recall_conf025=dict(overall=rec(hits),
                                   height={n: rec(x for x in hits if x[1] == n) for *_, n in H_BINS},
                                   lighting={k: rec(x for x in hits if x[2] == k) for k in LIGHTS}),
               negative_images_with_detection=neg_fp / max(neg_n, 1), negative_images=neg_n)
    if out['arm'] in GATED:
        out['gate'] = gate_stats(best, gt, args.imgsz, args.device)
    out['seconds'] = time.perf_counter() - started
    return out


def summarize(results, out_dir):
    by_arm = {}
    for r in results:
        by_arm.setdefault(r['arm'], {})[r['seed']] = r
    arms = [a for a in ARMS if a in by_arm]
    seeds = sorted(set.intersection(*(set(v) for v in by_arm.values())))
    ms = lambda v: f'{np.mean(v) * 100:.2f}' + (f' ({np.std(v, ddof=1) * 100:.2f})' if len(v) > 1 else '')
    lines = [f'Seeds evaluated for every arm: {seeds}', '',
             '| Method | Test AP50 | Test AP75 | Test AP50-95 | Recall@0.25 | Neg. images with FP |',
             '|---|---:|---:|---:|---:|---:|']
    for a in arms:
        rs = [by_arm[a][s] for s in seeds]
        lines.append(f"| {a} | {ms([r['test_ap']['ap50'] for r in rs])} | {ms([r['test_ap']['ap75'] for r in rs])} | "
                     f"{ms([r['test_ap']['ap5095'] for r in rs])} | {ms([r['recall_conf025']['overall']['recall'] for r in rs])} | "
                     f"{ms([r['negative_images_with_detection'] for r in rs])} |")
    lines += ['', 'Mean (sample SD) over seeds, percentage points.', '', 'Paired test AP50-95 difference vs raw (points):']
    for a in arms:
        if a != 'raw' and 'raw' in by_arm:
            d = [(by_arm[a][s]['test_ap']['ap5095'] - by_arm['raw'][s]['test_ap']['ap5095']) * 100 for s in seeds]
            lines.append(f'  {a}: ' + ', '.join(f's{s} {v:+.2f}' for s, v in zip(seeds, d)) + f'   mean {np.mean(d):+.2f}')
    lines += ['', '| Recall@0.25 (mean of seeds) | GT | ' + ' | '.join(arms) + ' |', '|---|---:|' + '---:|' * len(arms)]
    first = by_arm[arms[0]][seeds[0]]['recall_conf025']
    for grp, keys in (('height', [n for *_, n in H_BINS]), ('lighting', LIGHTS)):
        for k in keys:
            cells = []
            for a in arms:
                v = [by_arm[a][s]['recall_conf025'][grp][k]['recall'] for s in seeds]
                cells.append(f'{np.mean(v) * 100:.1f}' if None not in v else '-')
            lines.append(f"| {grp} {k} | {first[grp][k]['n']} | " + ' | '.join(cells) + ' |')
    gated = [a for a in arms if a in GATED]
    if gated:
        lines += ['', '| Gate (1 = enhanced path) | dark | dim | lit | glare | background | corr(g, luma) | corr(g, clipped) |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|']
        for a in gated:
            for s in seeds:
                gs = by_arm[a][s]['gate']
                cell = lambda k: f"{gs['gate_in_boxes'][k]['mean']:.2f}" if gs['gate_in_boxes'][k]['mean'] is not None else '-'
                lines.append(f"| {a} s{s} | {cell('dark')} | {cell('dim')} | {cell('lit')} | {cell('glare')} | "
                             f"{gs['gate_background']:.2f} | {gs['corr_gate_luminance']:+.2f} | {gs['corr_gate_clipped']:+.2f} |")
    text = '\n'.join(lines)
    (out_dir / 'summary.md').write_text(text + '\n', encoding='utf-8')
    with (out_dir / 'per_run.csv').open('w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        wr.writerow(['run', 'arm', 'seed', 'ap50', 'ap75', 'ap5095', 'precision', 'recall', 'recall_conf025'])
        for r in sorted(results, key=lambda r: (ARMS.index(r['arm']), r['seed'])):
            t = r['test_ap']
            wr.writerow([r['run'], r['arm'], r['seed'], t['ap50'], t['ap75'], t['ap5095'], t['precision'], t['recall'],
                         r['recall_conf025']['overall']['recall']])
    print('\n' + text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, required=True, help='folder with data.yaml, images/test, labels/test')
    p.add_argument('--runs', type=Path, required=True)
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--device', default='0')
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--out', type=Path, default=Path('results_test'))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runs = sorted(r for r in args.runs.iterdir() if r.is_dir() and (r / 'completion.json').exists()
                  and r.name.rsplit('_s', 1)[0] in ARMS and r.name.rsplit('_s', 1)[-1].isdigit())
    if not runs:
        raise SystemExit(f'No finished runs found in {args.runs}')
    print('Finished runs:', ', '.join(r.name for r in runs), flush=True)
    todo = [r for r in runs if not (args.out / f'{r.name}.json').exists()]
    gt = load_gt(args.data) if todo else None
    if gt is not None:
        print(f'Test images: {len(gt)}, pedestrian boxes: {sum(len(r["boxes"]) for r in gt)}', flush=True)
    for run in todo:
        print(f'\n=== {run.name} ===', flush=True)
        res = evaluate_run(run, args.data, gt, args)
        (args.out / f'{run.name}.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
        print(f"{run.name}: AP50-95 {res['test_ap']['ap5095'] * 100:.2f}  AP50 {res['test_ap']['ap50'] * 100:.2f}  "
              f"({res['seconds']:.0f} s)", flush=True)
    summarize([json.loads((args.out / f'{r.name}.json').read_text(encoding='utf-8')) for r in runs], args.out)
    print(f'\nSaved: {args.out / "summary.md"} and {args.out / "per_run.csv"}')


if __name__ == '__main__':
    main()
