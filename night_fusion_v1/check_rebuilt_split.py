#!/usr/bin/env python3
"""Check a rebuilt night_pedestrian_v1 split against the original records.

    python night_fusion_v1/check_rebuilt_split.py --data datasets/night_pedestrian_v1
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPECTED = dict(train=(5000, 4000, 13186), val=(1000, 202, 772), test=(3929, 853, 2882))


def sha(path, text=False):
    data = path.read_bytes()
    if text:
        data = data.replace(b'\r\n', b'\n')   # Windows line endings
    return hashlib.sha256(data).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--manifest', type=Path, default=HERE.parent / 'night_train960_v1/review_manifest.csv')
    args = p.parse_args()
    ok = True
    summary = json.loads((args.data / 'summary.json').read_text(encoding='utf-8'))['splits']
    for split, (n, pos, boxes) in EXPECTED.items():
        got = summary[split]
        same = (got['images'], got['positive_images'], got['pedestrian_boxes']) == (n, pos, boxes)
        ok &= same
        print(f'{split:5s} images {got["images"]}  positives {got["positive_images"]}  '
              f'boxes {got["pedestrian_boxes"]}  {"OK" if same else "DIFFERENT from original"}')
    rows = list(csv.DictReader(args.manifest.open(encoding='utf-8-sig')))
    bad_img, bad_lab, missing = [], [], []
    for r in rows:
        img = args.data / 'images/val' / r['name']
        lab = args.data / 'labels/val' / (Path(r['name']).stem + '.txt')
        if not img.exists() or not lab.exists():
            missing.append(r['name']); continue
        if sha(img) != r['image_sha256']:
            bad_img.append(r['name'])
        if sha(lab, text=True) != r['label_sha256']:
            bad_lab.append(r['name'])
    print(f'validation images identical to original: {1000 - len(bad_img) - len(missing)}/1000')
    print(f'validation labels identical to original: {1000 - len(bad_lab) - len(missing)}/1000')
    if missing or bad_img or bad_lab:
        ok = False
        print('first differences:', (missing + bad_img + bad_lab)[:5])
    print('RESULT:', 'identical to the original split' if ok else 'NOT identical, see above')


if __name__ == '__main__':
    main()
