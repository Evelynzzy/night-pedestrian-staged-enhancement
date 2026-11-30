#!/usr/bin/env python3
"""Side-by-side detection examples of two checkpoints on the test split.

    python night_fusion_v1\\make_comparison_figure.py --data datasets\\night_pedestrian_v1 ^
        --a runs\\raw_s0\\weights\\best.pt --b runs\\fixed_gate_p2_s0\\weights\\best.pt --device 0

Writes summary.txt, per_image.csv, wins.png, losses.png (or selected.png with --images)
and full/<image>.png. Examples are extremes, not typical images. Frames are brightened
for display only.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'night_enhancement_v1')]   # needed to unpickle fusion models

from evaluate_bdd_test import CONF, H_BINS, IOU_MATCH, iou, load_gt   # noqa: E402

HIT, MISS, FALSE = '#00E5FF', '#FF3B6B', '#FFD60A'
STYLE = {'hit': (HIT, '-'), 'miss': (MISS, '--'), 'false': (FALSE, ':')}


def match_pairs(gts, preds):
    """Greedy one-to-one matching as in evaluate_bdd_test; returns gt -> pred index."""
    pairs = sorted(((iou(g, p), i, j) for i, g in enumerate(gts) for j, p in enumerate(preds)), reverse=True)
    g2p, used = {}, set()
    for v, i, j in pairs:
        if v < IOU_MATCH:
            break
        if i not in g2p and j not in used:
            g2p[i] = j; used.add(j)
    return g2p


def predict_all(ckpt, gt, args, tag):
    cache = args.out / f'predictions_{tag}.json'
    key = dict(checkpoint=str(Path(ckpt).resolve()), imgsz=args.imgsz, conf=CONF, n=len(gt))
    if cache.exists():
        saved = json.loads(cache.read_text(encoding='utf-8'))
        if saved['key'] == key:
            print(f'{tag}: cached predictions from {cache}', flush=True)
            return saved['preds']
    from ultralytics import YOLO
    model = YOLO(str(ckpt))
    preds = {}
    for k, row in enumerate(gt):
        res = model.predict(str(row['path']), imgsz=args.imgsz, conf=CONF, iou=0.7, device=args.device,
                            verbose=False)[0]
        preds[row['path'].stem] = [b + [c] for b, c in zip(res.boxes.xyxy.cpu().numpy().tolist(),
                                                            res.boxes.conf.cpu().numpy().tolist())]
        if (k + 1) % 500 == 0:
            print(f'{tag}: {k + 1}/{len(gt)} images', flush=True)
    cache.write_text(json.dumps(dict(key=key, preds=preds)), encoding='utf-8')
    return preds


def score_image(row, pa, pb):
    gts = [b['box'] for b in row['boxes']]
    ma, mb = match_pairs(gts, [p[:4] for p in pa]), match_pairs(gts, [p[:4] for p in pb])
    hts = [b['height'] for b in row['boxes']]
    b_only = [i for i in range(len(gts)) if i in mb and i not in ma]
    a_only = [i for i in range(len(gts)) if i in ma and i not in mb]
    return dict(image=row['path'].stem, gt=len(gts), hits_a=len(ma), hits_b=len(mb),
                false_a=len(pa) - len(ma), false_b=len(pb) - len(mb),
                b_only=len(b_only), a_only=len(a_only),
                b_only_small=sum(hts[i] < 64 for i in b_only), a_only_small=sum(hts[i] < 64 for i in a_only),
                _ma=ma, _mb=mb, _b_only=b_only, _a_only=a_only)


def crop_window(boxes, w, h, min_frac=1 / 3, pad=2.2):
    """Crop with the frame's aspect ratio around `boxes`."""
    if not boxes:
        return 0, 0, w, h
    b = np.array(boxes)
    x1, y1, x2, y2 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    cw = max((x2 - x1) * pad, (y2 - y1) * pad * w / h, w * min_frac)
    cw = min(cw, w); ch = cw * h / w
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    x0 = float(np.clip(cx - cw / 2, 0, w - cw)); y0 = float(np.clip(cy - ch / 2, 0, h - ch))
    return x0, y0, x0 + cw, y0 + ch


def draw(ax, img, row, preds, matched, window, title=None):
    import matplotlib.patches as mpatches
    ax.imshow(img, interpolation='lanczos' if window[2] - window[0] < img.shape[1] else 'antialiased')
    ax.set_xlim(window[0], window[2]); ax.set_ylim(window[3], window[1])
    ax.set_xticks([]); ax.set_yticks([])
    used = set(matched.values())
    boxes = [('hit', preds[j][:4]) for j in matched.values()]
    boxes += [('miss', b['box']) for i, b in enumerate(row['boxes']) if i not in matched]
    boxes += [('false', p[:4]) for j, p in enumerate(preds) if j not in used]
    for kind, (x1, y1, x2, y2) in boxes:
        color, ls = STYLE[kind]
        ax.add_patch(mpatches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color,
                                        linestyle=ls, linewidth=1.8))
    n_false = len(preds) - len(matched)
    cropped = window[2] - window[0] < img.shape[1] - 1
    text = f"found {len(matched)}/{len(row['boxes'])}   false {n_false}"
    ax.text(0.01, 0.98, ('whole frame: ' if cropped else '') + text, transform=ax.transAxes,
            va='top', ha='left', fontsize=9, color='white',
            bbox=dict(facecolor='black', alpha=0.6, edgecolor='none', pad=2))
    if title:
        ax.set_title(title, fontsize=11)


def legend(fig, args, y=0.005):
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=HIT, ls='-', lw=2, label='detected pedestrian'),
               Line2D([], [], color=MISS, ls='--', lw=2, label='missed pedestrian (ground truth)'),
               Line2D([], [], color=FALSE, ls=':', lw=2, label='false detection')]
    leg = fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, fontsize=10,
                     bbox_to_anchor=(0.5, y + 0.012))
    fig.text(0.5, y, f'confidence {CONF}, match IoU {IOU_MATCH}. Frames brightened for display only '
             f'(gamma {args.gamma}); both models saw the original image.', ha='center', va='bottom',
             fontsize=8, color='#555555')
    return leg


def brighten(path, gamma):
    import cv2
    rgb = cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return (255 * (rgb / 255.0) ** gamma).clip(0, 255).astype(np.uint8)


def grid(picks, focus, rows_by_stem, preds_a, preds_b, args, path, heading):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if not picks:
        print(f'No images for {path.name}', flush=True)
        return
    w, h = rows_by_stem[picks[0]['image']]['size']
    panel_w = 6.0; panel_h = panel_w * h / w
    fig, axes = plt.subplots(len(picks), 2, figsize=(2 * panel_w + 0.4, len(picks) * (panel_h + 0.35) + 1.3),
                             squeeze=False)
    for r, s in enumerate(picks):
        row = rows_by_stem[s['image']]
        rw, rh = row['size']
        img = brighten(row['path'], args.gamma)
        win = crop_window(focus(s, row), rw, rh)
        zoom = rw / (win[2] - win[0])
        for c, (preds, m, label) in enumerate([(preds_a[s['image']], s['_ma'], args.label_a),
                                               (preds_b[s['image']], s['_mb'], args.label_b)]):
            draw(axes[r][c], img, row, preds, m, win, title=label if r == 0 else None)
        axes[r][0].set_ylabel(f"{s['image']}\nzoom ×{zoom:.1f}" if zoom > 1.05 else s['image'], fontsize=8)
    fig.suptitle(heading, fontsize=12, y=0.997)
    fig.tight_layout(rect=(0, 0.035, 1, 0.985))
    legend(fig, args)
    fig.savefig(path, dpi=args.dpi)
    plt.close(fig)
    print(f'Saved {path}', flush=True)


def full_frame(s, rows_by_stem, preds_a, preds_b, args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    row = rows_by_stem[s['image']]
    w, h = row['size']
    img = brighten(row['path'], args.gamma)
    fig, axes = plt.subplots(1, 2, figsize=(16, 8 * h / w + 1.2), squeeze=False)
    for c, (preds, m, label) in enumerate([(preds_a[s['image']], s['_ma'], args.label_a),
                                           (preds_b[s['image']], s['_mb'], args.label_b)]):
        draw(axes[0][c], img, row, preds, m, (0, 0, w, h), title=label)
    fig.suptitle(s['image'], fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 0.97))
    legend(fig, args)
    out = args.out / 'full' / f"{s['image']}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=args.dpi)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, required=True, help='folder with images/test and labels/test')
    p.add_argument('--a', type=Path, required=True, help='baseline checkpoint (best.pt)')
    p.add_argument('--b', type=Path, required=True, help='improved checkpoint (best.pt)')
    p.add_argument('--label-a', default='A: Raw YOLOv8n')
    p.add_argument('--label-b', default='B: P2 head + raw/enhanced fusion')
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--device', default='0')
    p.add_argument('--n-wins', type=int, default=6)
    p.add_argument('--n-losses', type=int, default=3)
    p.add_argument('--max-gt', type=int, default=10, help='skip crowded images when choosing examples')
    p.add_argument('--images', nargs='*', default=None, help='test image names (without extension) to draw')
    p.add_argument('--gamma', type=float, default=0.6, help='display brightening; 1.0 = unchanged')
    p.add_argument('--dpi', type=int, default=150)
    p.add_argument('--limit', type=int, default=None, help='only the first N test images (quick check)')
    p.add_argument('--out', type=Path, default=Path('figures/comparison'))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    print('Reading test labels ...', flush=True)
    gt = load_gt(args.data)
    if args.limit:
        gt = gt[:args.limit]
    rows_by_stem = {r['path'].stem: r for r in gt}
    preds_a = predict_all(args.a, gt, args, 'A')
    preds_b = predict_all(args.b, gt, args, 'B')
    scores = [score_image(r, preds_a[r['path'].stem], preds_b[r['path'].stem]) for r in gt]

    public = [k for k in scores[0] if not k.startswith('_')]
    with open(args.out / 'per_image.csv', 'w', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=public); wr.writeheader()
        wr.writerows({k: s[k] for k in public} for s in scores)

    lines = [f'A = {args.a}', f'B = {args.b}', f'{len(gt)} test images, confidence {CONF}, match IoU {IOU_MATCH}', '']
    lines.append(f"{'height':>8} {'GT':>6} {'A found':>8} {'B found':>8} {'only A':>7} {'only B':>7}")
    for lo, hi, name in [(0, 1e9, 'all')] + H_BINS:
        n = fa = fb = oa = ob = 0
        for s in scores:
            row = rows_by_stem[s['image']]
            for i, b in enumerate(row['boxes']):
                if lo <= b['height'] < hi:
                    n += 1; fa += i in s['_ma']; fb += i in s['_mb']
                    oa += i in s['_a_only']; ob += i in s['_b_only']
        lines.append(f'{name:>8} {n:>6} {fa:>8} {fb:>8} {oa:>7} {ob:>7}')
    neg = [s for s in scores if s['gt'] == 0]
    lines += ['', f'pedestrian-free images with a false detection: A {sum(s["false_a"] > 0 for s in neg)}, '
                  f'B {sum(s["false_b"] > 0 for s in neg)} (of {len(neg)})',
              f'false detections in total: A {sum(s["false_a"] for s in scores)}, B {sum(s["false_b"] for s in scores)}']
    (args.out / 'summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines), flush=True)

    def win_focus(s, row):
        return [row['boxes'][i]['box'] for i in s['_b_only']]

    def loss_focus(s, row):
        used = set(s['_mb'].values())
        extra = [p[:4] for j, p in enumerate(preds_b[s['image']]) if j not in used] if s['false_b'] > s['false_a'] else []
        return [row['boxes'][i]['box'] for i in s['_a_only']] + extra

    def any_focus(s, row):
        return (win_focus(s, row) + loss_focus(s, row)) or [b['box'] for b in row['boxes']]

    if args.images:
        by = {s['image']: s for s in scores}
        missing = [i for i in args.images if i not in by]
        if missing:
            raise SystemExit(f'Not in the test split: {missing}')
        picks = [by[i] for i in args.images]
        grid(picks, any_focus, rows_by_stem, preds_a, preds_b, args, args.out / 'selected.png',
             'Selected test images')
    else:
        wins = sorted((s for s in scores if s['b_only'] and not s['a_only'] and s['false_b'] <= s['false_a']
                       and s['gt'] <= args.max_gt),
                      key=lambda s: (-s['b_only_small'], -s['b_only'], s['false_b'] - s['false_a'], s['image']))
        losses = sorted((s for s in scores if (s['a_only'] or s['false_b'] > s['false_a']) and s['gt'] <= args.max_gt),
                        key=lambda s: (-(s['a_only'] + max(0, s['false_b'] - s['false_a'])), s['image']))
        picks = wins[:args.n_wins] + losses[:args.n_losses]
        grid(wins[:args.n_wins], win_focus, rows_by_stem, preds_a, preds_b, args, args.out / 'wins.png',
             'Pedestrians found by B but missed by A')
        grid(losses[:args.n_losses], loss_focus, rows_by_stem, preds_a, preds_b, args, args.out / 'losses.png',
             'Where B is worse: pedestrians it misses, or extra false detections')
        print(f'{len(wins)} images qualify as wins, {len(losses)} as losses (of {len(scores)}).', flush=True)
    for s in picks:
        full_frame(s, rows_by_stem, preds_a, preds_b, args)
    print(f'Full frames in {args.out / "full"}', flush=True)


if __name__ == '__main__':
    main()
