#!/usr/bin/env python3
"""Build the fixed BDD100K nighttime pedestrian split (no training).

Train: 4000 images with pedestrians + 1000 without. Validation: 1000 images from
official train. Test: all eligible night images from official val (custom split).
Only `pedestrian` is a target; frames with ignored, crowd or invalid boxes are excluded.
"""

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import random
import shutil
import sys
import tempfile

from PIL import Image, ImageDraw

VERSION = "1.0"
WIDTH, HEIGHT = 1280, 720
DEFAULT_PROJECT = Path("/root/autodl-tmp/night_project")


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def convert_box(box):
    """Return clipped pixel xyxy, normalized YOLO xywh, and clipping status."""
    coords = [float(box[k]) for k in ("x1", "y1", "x2", "y2")]
    if not all(math.isfinite(v) for v in coords):
        raise ValueError("Non-finite box coordinate")
    x1, y1, x2, y2 = coords
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Reversed or zero-area box")
    clipped = [max(0., min(x1, WIDTH)), max(0., min(y1, HEIGHT)),
               max(0., min(x2, WIDTH)), max(0., min(y2, HEIGHT))]
    x1, y1, x2, y2 = clipped
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Box lies outside image")
    xywh = [(x1 + x2) / (2 * WIDTH), (y1 + y2) / (2 * HEIGHT),
            (x2 - x1) / WIDTH, (y2 - y1) / HEIGHT]
    return clipped, xywh, clipped != coords


def load_pool(path, source_split):
    print(f"Reading {path.name} ...", flush=True)
    with path.open(encoding="utf-8") as f:
        frames = json.load(f)
    if not isinstance(frames, list):
        raise ValueError(f"Expected a Scalabel frame list: {path}")
    audit = Counter(annotation_frames=len(frames))
    eligible, excluded, seen = [], [], set()
    for frame in frames:
        attrs = frame.get("attributes") or {}
        if attrs.get("timeofday") != "night":
            continue
        audit["night_frames"] += 1
        name = frame.get("name", "")
        if not name or Path(name).name != name or "\\" in name:
            raise ValueError(f"Unexpected image filename: {name!r}")
        if name in seen:
            raise ValueError(f"Duplicate night annotation: {name}")
        seen.add(name)
        labels = frame.get("labels")
        reason = ""
        boxes, yolo, flags = [], [], []
        clipped_count = 0
        if not isinstance(labels, list):
            reason = "missing_labels_list"
        elif any(x.get("category") == "other person" for x in labels):
            reason = "ambiguous_other_person"
        else:
            for label in labels:
                if label.get("category") != "pedestrian":
                    continue
                a = label.get("attributes") or {}
                keys = ("crowd", "ignore", "ignored", "ignoreInEval")
                if any(bool(a.get(k) or label.get(k)) for k in keys):
                    reason = "ignored_or_crowd_pedestrian"
                    break
                try:
                    pixels, xywh, clipped = convert_box(label["box2d"])
                except (KeyError, TypeError, ValueError, OverflowError):
                    reason = "invalid_pedestrian_box"
                    break
                boxes.append(pixels)
                yolo.append(xywh)
                flags.append(a)
                clipped_count += int(clipped)
        if reason:
            audit[reason] += 1
            excluded.append({"source_split": source_split, "name": name,
                             "reason": reason})
            continue
        audit["eligible"] += 1
        audit["positive" if boxes else "negative"] += 1
        audit["clipped_boxes"] += clipped_count
        eligible.append({"name": name, "source_split": source_split,
                         "group": frame.get("videoName") or Path(name).stem,
                         "attributes": attrs, "boxes": boxes,
                         "yolo": yolo, "box_attributes": flags})
    eligible.sort(key=lambda x: x["name"])
    print(f"  {source_split}: {dict(audit)}", flush=True)
    return eligible, dict(audit), excluded


def choose_splits(pool, test_pool, seed, train_positive, train_negative, val_count):
    if min(train_positive, train_negative, val_count) <= 0:
        raise ValueError("Requested split sizes must be positive")
    # One keyframe per video: refuse data that would split a video across sets.
    groups = [r["group"] for r in pool + test_pool]
    if len(groups) != len(set(groups)):
        raise ValueError("Repeated video groups: a group-aware split is required")
    rng = random.Random(seed)
    positive = [r for r in pool if r["boxes"]]
    negative = [r for r in pool if not r["boxes"]]
    if not positive or not negative or not test_pool:
        raise ValueError("A positive/negative pool or test pool is empty")
    val_positive = round(val_count * len(positive) / len(pool))
    val_negative = val_count - val_positive
    if val_positive < 1 or val_negative < 1:
        raise ValueError("Validation sample is too small for both strata")
    if len(positive) < val_positive + train_positive:
        raise ValueError("Not enough positive official-train night images")
    if len(negative) < val_negative + train_negative:
        raise ValueError("Not enough negative official-train night images")
    rng.shuffle(positive)
    rng.shuffle(negative)
    val = positive[:val_positive] + negative[:val_negative]
    train = (positive[val_positive:val_positive + train_positive]
             + negative[val_negative:val_negative + train_negative])
    splits = {"train": train, "val": val, "test": list(test_pool)}
    names = [r["name"] for rows in splits.values() for r in rows]
    if len(names) != len(set(names)):
        raise ValueError("Image filename overlap between splits")
    for rows in splits.values():
        rows.sort(key=lambda x: x["name"])
    return splits


def make_preview(rows, image_dir, output):
    # Visual checks use training images only.
    positives = [r for r in rows if r["boxes"]]
    negatives = [r for r in rows if not r["boxes"]]
    examples = positives[:4] + negatives[:2]
    panel = Image.new("RGB", (960, 408), (24, 24, 24))
    for i, row in enumerate(examples):
        with Image.open(image_dir / row["name"]) as source:
            tile = source.convert("RGB").resize((320, 180))
        draw = ImageDraw.Draw(tile)
        for x1, y1, x2, y2 in row["boxes"]:
            draw.rectangle((x1 / 4, y1 / 4, x2 / 4, y2 / 4),
                           outline=(0, 255, 100), width=2)
        x, y = (i % 3) * 320, (i // 3) * 204
        panel.paste(tile, (x, y))
        ImageDraw.Draw(panel).text((x + 3, y + 183),
                                  f"{row['name']} | boxes={len(row['boxes'])}",
                                  fill="white")
    panel.save(output)


def write_dataset(raw, output, splits, audit, excluded, config, source_hashes):
    if output.exists():
        raise FileExistsError(f"Output already exists; it will not be modified: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    required = sum((raw / "100k" / r["source_split"] / r["name"]).stat().st_size
                   for rows in splits.values() for r in rows)
    if shutil.disk_usage(output.parent).free < required + 512 * 1024**2:
        raise OSError("Insufficient free disk space for subset and reports")
    staging = Path(tempfile.mkdtemp(prefix=output.name + "_building_", dir=output.parent))
    hashes_seen, stats, manifest = {}, {}, []
    try:
        (staging / "annotations").mkdir()
        for split, rows in splits.items():
            image_dir, label_dir = staging / "images" / split, staging / "labels" / split
            image_dir.mkdir(parents=True)
            label_dir.mkdir(parents=True)
            stats[split] = {"images": len(rows), "positive_images": 0,
                            "negative_images": 0, "pedestrian_boxes": 0}
            for i, row in enumerate(rows, 1):
                source = raw / "100k" / row["source_split"] / row["name"]
                content = source.read_bytes()
                digest = hashlib.sha256(content).hexdigest()
                if digest in hashes_seen and hashes_seen[digest][0] != split:
                    raise ValueError(f"Identical file content across splits: {source.name}")
                hashes_seen[digest] = (split, row["name"])
                with Image.open(io.BytesIO(content)) as image:
                    if image.size != (WIDTH, HEIGHT):
                        raise ValueError(f"{source.name}: image size {image.size}, expected "
                                         "1280x720; annotation alignment needs investigation")
                    image.load()
                (image_dir / row["name"]).write_bytes(content)
                lines = ["0 " + " ".join(f"{v:.10f}" for v in box) for box in row["yolo"]]
                (label_dir / (Path(row["name"]).stem + ".txt")).write_text(
                    "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
                stats[split]["positive_images" if lines else "negative_images"] += 1
                stats[split]["pedestrian_boxes"] += len(lines)
                manifest.append({"split": split, "source_split": row["source_split"],
                                 "name": row["name"], "video_group": row["group"],
                                 "pedestrian_boxes": len(lines), "image_sha256": digest,
                                 "timeofday": "night", "weather": row["attributes"].get("weather", ""),
                                 "scene": row["attributes"].get("scene", "")})
                if i % 500 == 0 or i == len(rows):
                    print(f"  {split}: {i}/{len(rows)}", flush=True)
            (staging / "annotations" / f"{split}.json").write_text(
                json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        with (staging / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(manifest[0]))
            writer.writeheader()
            writer.writerows(manifest)
        (staging / "excluded_frames.json").write_text(
            json.dumps(excluded, ensure_ascii=False, indent=2), encoding="utf-8")
        summary = {"script_version": VERSION, "config": config, "source_sha256": source_hashes,
                   "source_audit": audit, "splits": stats,
                   "evaluation_protocol": "Custom single-class nighttime subset; official val is custom test. "
                       "Not the official BDD100K benchmark. Validation is stratified to eligible train prevalence.",
                   "target": "pedestrian only; excludes rider and other person",
                   "box_convention": "continuous xyxy clipped to [0,1280] x [0,720]; no +1; no size filter",
                   "training_sampling": "Positive-enriched train; validation/test not enriched",
                   "checks": {"disjoint_image_names": True, "disjoint_video_groups": True,
                              "no_identical_file_bytes_across_splits": True,
                              "all_selected_images_decoded_at_1280x720": True}}
        (staging / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        yaml_text = (f"path: {json.dumps(str(output))}\ntrain: images/train\n"
                     "val: images/val\ntest: images/test\nnames:\n  0: pedestrian\n")
        (staging / "data.yaml").write_text(yaml_text, encoding="utf-8")
        make_preview(splits["train"], staging / "images/train", staging / "train_preview.jpg")
        shutil.copy2(Path(__file__), staging / "prepare_script_snapshot.py")
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging)
        raise
    print("\nDATASET READY", flush=True)
    for split, counts in stats.items():
        print(f"{split}: {counts}", flush=True)
    print(f"YAML: {output / 'data.yaml'}")
    print(f"Preview: {output / 'train_preview.jpg'}")
    print(f"Report: {output / 'summary.json'}")
    print("No training has started. Keep these splits fixed for every experiment.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=DEFAULT_PROJECT / "datasets/bdd100k_raw")
    parser.add_argument("--out", type=Path, default=DEFAULT_PROJECT / "datasets/night_pedestrian_v1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-positive", type=int, default=4000)
    parser.add_argument("--train-negative", type=int, default=1000)
    parser.add_argument("--val-count", type=int, default=1000)
    args = parser.parse_args()
    raw, output = args.raw.resolve(), args.out.resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists; choose a new --out: {output}")
    pools, audit, excluded, source_hashes = {}, {}, [], {}
    for split in ("train", "val"):
        path = raw / "labels/det_20" / f"det_{split}.json"
        pools[split], audit[split], removed = load_pool(path, split)
        excluded.extend(removed)
        source_hashes[path.name] = sha256_file(path)
    splits = choose_splits(pools["train"], pools["val"], args.seed,
                           args.train_positive, args.train_negative, args.val_count)
    config = {"seed": args.seed, "train_positive": args.train_positive,
              "train_negative": args.train_negative, "val_count": args.val_count,
              "raw": str(raw), "output": str(output)}
    write_dataset(raw, output, splits, audit, excluded, config, source_hashes)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nSTOPPED: {exc}", file=sys.stderr)
        sys.exit(1)
