# night_fusion_v1: raw/enhanced fusion and a small-object head

This is a follow-up to the staged-enhancement study. There, sending only the Zero-DCE++ output
to YOLOv8n never beat the raw image. Night scenes mix very different cases:
- a pedestrian in a very dark area, who needs brightening;
- one next to a headlight, where enhancement over-exposes;
- a distant one, where brightening also amplifies noise;
- one who is already clearly visible.

The old pipeline had no path that kept the original image. This folder keeps the raw image as
its own path, fuses it with the enhanced path inside the backbone, and tests whether a network
should decide where and how much to use the enhanced features. It also adds a stride-4 (P2)
detection head for small pedestrians.

All other folders are unchanged. The official Zero-DCE++ network and checkpoint are reused.

## Method

```
image x ─┬──────────── raw x ─────────────┐
         └─► Zero-DCE++ ─► E(x) ──────────┴─► YOLOv8n layers 0–4 (shared, one doubled batch)
                                                     │ F_raw        │ F_enh
                         F = F_raw + g · (F_enh − F_raw)  at P3/8  ─► rest of YOLOv8n
```

| Arm | g | Enhancer | Head |
|---|---|---|---|
| `raw` | – (raw image only) | – | P3–P5 |
| `frozen` | – (enhanced image only) | frozen | P3–P5 |
| `fixed_gate` | 0.5 everywhere | frozen | P3–P5 |
| `feature_gate` | learned spatial map | frozen | P3–P5 |
| `fixed_joint` | 0.5 everywhere | fine-tuned by the detection loss | P3–P5 |
| `raw_p2` | – (raw image only) | – | P2–P5 |
| `fixed_gate_p2` | 0.5 everywhere | frozen | P2–P5 |

How each piece works:
- **Learned gate (`feature_gate`):** a small network (about 3k parameters) predicts g from both
  feature maps and four cues of the raw image: luminance, clipped pixels, enhancement gain and
  high-frequency energy. It is trained only by the detection loss and starts at a uniform
  g = 0.5.
- **Joint enhancer (`fixed_joint`):** Zero-DCE++ trains at 0.1× the detector LR, in fp32, with
  the original regularisers (`0.1 · L_bright + 0.01 · L_tv`).
- **P2 head:** the `_p2` arms use `yolov8n-p2.yaml`. COCO weights transfer to 219 of
  437 tensors. In `fixed_gate_p2` the P2 head reads layer 2, so that layer gets the same
  constant mix.
- **Sanity checks:**
  - g = 0 reproduces the plain detector exactly;
  - g = 1 reproduces the enhanced-input detector (max abs difference 3e-4).
- **Not run on BDD100K:** `input_gate` (pixel-level gate) and `hand_gate` (a fixed
  `(1−Y)²` rule) are also implemented.

## Results on BDD100K night

**Protocol:**
- Same custom split as the main study. It was rebuilt and verified byte-identical on the
  validation set (`check_rebuilt_split.py`).
- RTX 3060 Laptop (6 GB), 640 px, batch 8 with nbs 64 (gradient accumulation to an effective
  batch of 64).
- 100 epochs, `warmup_bias_lr 0.1`, seeds 42 / 0 / 123, otherwise `reference_config`.
- The best-validation checkpoint is locked, then evaluated once on the 3,929-image test split.

These numbers are **not** comparable with the 960 px results in the top-level README.

| Method | Test AP50 | Test AP75 | Test AP50–95 | Recall@0.25 | Neg. images with FP |
|---|---:|---:|---:|---:|---:|
| Raw | 48.47 (0.46) | 18.75 (0.44) | 22.69 (0.15) | 45.60 | 7.73 % |
| Frozen | 48.68 (0.52) | 18.39 (0.91) | 22.67 (0.34) | 46.51 | 7.96 % |
| Fixed gate | 49.24 (0.42) | 18.85 (0.47) | 23.08 (0.35) | 47.66 | **7.57 %** |
| Feature gate (learned g) | 49.12 (0.23) | 19.08 (1.22) | 23.12 (0.27) | **48.44** | 8.94 % |
| Fixed gate + joint Zero-DCE++ | 49.41 (0.74) | 18.95 (0.32) | 23.15 (0.18) | 47.28 | 8.24 % |
| Raw + P2 | 49.90 (0.65) | 19.69 (0.44) | 23.61 (0.45) | 47.56 | 8.56 % |
| **Fixed gate + P2** | **50.64** (0.90) | **19.98** (0.81) | **24.02** (0.48) | 47.56 | 8.91 % |

*Mean over seeds (sample SD), percentage points.*

Fusion and the P2 head form a 2 × 2 design:

| Test AP50–95 | without P2 | with P2 | P2 gain |
|---|---:|---:|---:|
| raw only | 22.69 | 23.61 | +0.92 |
| raw + enhanced (g = 0.5) | 23.08 | 24.02 | +0.94 |
| fusion gain | +0.39 | +0.40 | |

Paired test AP50–95 differences per seed (0 / 42 / 123). The paired t-test has df 2, so the
p-values are only indicative.

| Comparison | Per seed | Mean | p |
|---|---|---:|---:|
| Fixed gate − Raw | +0.52 / +0.50 / +0.14 | +0.39 | 0.09 |
| Feature gate − Fixed gate | −0.37 / +0.03 / +0.47 | +0.04 | 0.87 |
| Fixed + joint − Fixed gate | −0.27 / −0.12 / +0.60 | +0.07 | 0.81 |
| Raw + P2 − Raw | +1.45 / +0.50 / +0.82 | +0.92 | 0.08 |
| Fixed + P2 − Fixed gate | +0.77 / +1.17 / +0.88 | +0.94 | 0.02 |
| Fixed + P2 − Raw + P2 | −0.16 / +1.17 / +0.20 | +0.40 | 0.42 |
| **Fixed + P2 − Raw** | +1.29 / +1.67 / +1.01 | **+1.32** | 0.02 |

Recall at confidence 0.25 by pedestrian height (original pixels) and lighting (mean of seeds):

| | GT | Raw | Frozen | Fixed gate | Feature gate | Fixed + joint | Raw + P2 | Fixed + P2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| height <32 px | 518 | 10.7 | 11.5 | 12.0 | 12.2 | 11.5 | 13.1 | **13.7** |
| height 32–64 | 1,135 | 39.2 | 41.3 | 41.4 | **43.8** | 41.6 | 42.5 | 42.6 |
| height 64–128 | 928 | 65.1 | 65.5 | **68.2** | 67.9 | 67.6 | 66.6 | 66.5 |
| height ≥128 | 301 | **69.8** | 67.9 | 69.2 | 68.4 | 67.8 | 67.2 | 66.3 |
| dark (box luma <0.10) | 436 | 51.8 | 52.8 | **54.0** | 53.5 | 53.2 | 53.9 | 53.2 |
| dim (0.10–0.25) | 1,465 | 46.7 | 47.3 | 48.7 | **49.6** | 48.2 | 48.5 | 48.5 |
| lit (≥0.25) | 350 | 36.2 | 37.6 | 38.6 | **40.4** | 38.4 | 38.6 | 39.2 |
| near light (≥2 % clipped) | 631 | 44.1 | 45.1 | 46.0 | **46.6** | 46.0 | 46.0 | 46.1 |

### Findings

- **Keeping the raw path helps, and how the two paths are weighted does not.**
  - All three dual-path variants reach 23.08–23.15, about +0.4 over Raw and Frozen.
  - A learned gate and a detection-tuned enhancer add nothing measurable over a constant
    50/50 mix (+0.04 and +0.07, with seeds disagreeing in sign).
  - The learned gate settles at g ≈ 0.6. It is somewhat lower where the raw image is bright
    or clipped (pixel correlations −0.27 to −0.45 and −0.10 to −0.15), but almost the same
    across lighting strata.
  - The fine-tuned enhancer moved 5.3 % from its official weights without improving detection.
- **The P2 head and fusion are additive.**
  - The fusion gain is +0.39 without P2 and +0.40 with it (seed-paired interaction
    +0.02 ± 0.68). They fix different things.
  - Combined: 24.02 AP50–95, +1.32 over Raw on every seed, and +2.16 AP50.
- **The gain comes from small pedestrians:** Fixed + P2 against Raw raises recall by
  +3.4 points at 32–64 px on every seed, and from 10.7 to 13.7 % below 32 px.
- **Costs:**
  - About 3 points less recall for pedestrians ≥128 px (301 boxes; 5 of 6 P2 runs lower).
  - Slightly more false detections on pedestrian-free images (7.7 → 8.9 %).
  - The P2 detector costs 12.4 vs 8.2 GFLOPs, and the dual path runs layers 0–4 twice.

### Example detections

Raw (seed 0) against Fixed gate + P2 (seed 0, the median gain of the three seeds) on test
images. These examples are chosen automatically by `make_comparison_figure.py`. They are
extremes, not typical images: [more wins](results/figures/wins.png), and
[cases where the new model is worse](results/figures/losses.png). Frames are brightened for
display only.

![examples](results/figures/examples.png)

Over the whole test split (seed 0, confidence 0.25), the new model finds 200 pedestrians that
Raw misses and misses 169 that Raw finds. Below 32 px the counts are 26 vs 17, at 32–64 px
99 vs 56, and at ≥128 px 13 vs 32 (`results/figures/comparison_summary.txt`).

### Limitations

- Three seeds per arm, so the p-values are only indicative.
- Only 640 px input and one split.
- Even with P2, 86 % of pedestrians below 32 px are missed. A larger input, or tiled
  inference on the 1280 × 720 frames, is the natural next step.

## Reproducing

Run from the repository root. You also need:
- the dataset built by `prepare_bdd100k_night.py` in `datasets/night_pedestrian_v1`;
- the COCO `yolov8n.pt` in the root.

The training defaults are the laptop protocol above.

```bash
python night_fusion_v1/check_rebuilt_split.py --data datasets/night_pedestrian_v1

# smoke test: 20 % of the data, 2 epochs; check gpu_peak_gb in runs/smoke/gate_log.json
python night_fusion_v1/train_fusion.py --arm fixed_gate_p2 --data datasets/night_pedestrian_v1/data.yaml \
    --weights yolov8n.pt --out runs/smoke --epochs 2 --fraction 0.2

# all arms, three seeds (folder names must be <arm>_s<seed>)
for arm in raw frozen fixed_gate feature_gate fixed_joint raw_p2 fixed_gate_p2; do
  for s in 42 0 123; do
    python night_fusion_v1/train_fusion.py --arm $arm --data datasets/night_pedestrian_v1/data.yaml \
        --weights yolov8n.pt --out runs/${arm}_s$s --seed $s
  done
done

python night_fusion_v1/evaluate_bdd_test.py --data datasets/night_pedestrian_v1 --runs runs --device 0
python night_fusion_v1/make_comparison_figure.py --data datasets/night_pedestrian_v1 \
    --a runs/raw_s0/weights/best.pt --b runs/fixed_gate_p2_s0/weights/best.pt --device 0
```

If batch 8 does not fit, use `--batch 4` and keep `--nbs 64`. The script stops instead of
letting Ultralytics shrink the batch.

## Files

| File | Purpose |
|---|---|
| `fusion_model.py` | `GatedFusionDetector` (dual-path fusion, gate, P2 support) and `FusionTrainer` |
| `train_fusion.py` | one training run for any arm |
| `evaluate_bdd_test.py` | one-off test evaluation of every finished run, stratified recall, summary tables |
| `make_comparison_figure.py` | side-by-side detection examples of two checkpoints |
| `check_rebuilt_split.py` | checks a rebuilt split against the original validation manifest |
| `results/test/` | per-run test results, `summary.md`, `per_run.csv`, enhancer drift log |
| `results/figures/` | example detections and per-height counts |

Example frames come from BDD100K and are shown for research illustration only.
