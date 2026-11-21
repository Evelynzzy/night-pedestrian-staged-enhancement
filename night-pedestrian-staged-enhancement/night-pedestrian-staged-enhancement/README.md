# Night-Time Pedestrian Detection with Staged Low-Light Enhancement

Does low-light image enhancement actually help a lightweight detector find pedestrians at night?
This project keeps a YOLOv8n detector fixed and compares three ways of using a pretrained
Zero-DCE++ enhancer on a nighttime pedestrian subset of BDD100K, across three random seeds.

**Short answer:** in this setting, no. Staged joint training improved some sub-groups
(the smallest and largest pedestrians, AP75 and seed-to-seed stability) but its overall
test AP50–95 stayed slightly below the raw-image baseline.

## Methods compared

| Method | Pipeline |
|---|---|
| **Raw** | Original RGB image → YOLOv8n |
| **Frozen** | Image → Zero-DCE++ (weights frozen for all 100 epochs) → YOLOv8n |
| **Staged** | Epochs 1–30 as Frozen, then epochs 31–100 train the enhancer and detector jointly |

Enhancement is applied online, after geometric augmentation and letterboxing and before the
detector. During the joint phase the loss is

`L = L_det + 0.1 · L_bright + 0.01 · L_tv`

where `L_bright` discourages changes to already bright pixels and `L_tv` keeps the
enhancement curve map spatially smooth. The enhancer learning rate is 0.1× the detector's.

## Data

Custom single-class (`pedestrian`) split of BDD100K images tagged `timeofday = night`.
`rider` is kept as a separate class. Images with missing, ignored or invalid pedestrian
annotations are excluded and logged by `prepare_bdd100k_night.py`.

| Split | Source | Images | With pedestrians | Pedestrian boxes |
|---|---|---:|---:|---:|
| Train | official train | 5,000 | 4,000 | 13,186 |
| Validation | official train | 1,000 | 202 | 772 |
| Test | official val | 3,929 | 853 | 2,882 |

This is a custom research split, not the official BDD100K test benchmark.

## Training setup

YOLOv8n initialised from COCO weights; Zero-DCE++ from the official checkpoint.
100 epochs, 960 px input, batch 32, AdamW (lr 0.001, cosine decay to 1%, weight decay 0.0005,
3 warm-up epochs), mixed precision. Augmentation: horizontal flip 0.5, translate 0.1,
scale 0.25; HSV, Mosaic and MixUp disabled. Seeds 42, 0 and 123.
For every run the checkpoint with the best **validation** AP50–95 was selected and locked
before the test set was evaluated once.

Environment: single RTX 4090D (24 GB), PyTorch 2.5.1 + CUDA 12.4, Ultralytics 8.4.157.

## Results

Mean over three seeds; sample standard deviation across seeds in brackets (percentage points).

| Method | Val AP50–95 | Test AP50 | Test AP75 | Test AP50–95 |
|---|---:|---:|---:|---:|
| Raw | 27.22 | **54.61** | 22.30 | **26.53** (0.47) |
| Frozen | 27.10 | 54.40 | **22.63** | 26.40 (0.32) |
| Staged | 27.12 | 53.79 | 22.51 | 26.19 (**0.22**) |

Staged scored below Raw on test AP50–95 for all three paired seeds
(−0.72, −0.20 and −0.09 points for seeds 42, 0 and 123).

**Recall by pedestrian height** (original 1280×720 pixels; confidence 0.25, IoU 0.50):

| Height | GT boxes | Raw | Frozen | Staged |
|---|---:|---:|---:|---:|
| < 32 px | 518 | 20.40 | **22.46** | 21.75 |
| 32–64 px | 1,135 | **53.10** | 52.51 | 52.36 |
| 64–128 px | 928 | **73.64** | 70.69 | 71.48 |
| ≥ 128 px | 301 | 69.55 | 68.44 | **70.99** |

Share of pedestrian-free test images with at least one false detection: Raw 12.04%,
Frozen 10.93%, Staged 11.97%.

Mean 100-epoch training time: Raw 25.8 min, Frozen 44.3 min, Staged 71.3 min.

### Findings

- Brighter inputs did not translate into better overall detection. Neither enhancement
  configuration beat the raw-image baseline on test AP50–95.
- Staged training gave local gains: higher recall for the smallest and largest pedestrians,
  higher AP75 than Raw, and the smallest spread across seeds. It lost recall on
  medium-sized pedestrians.
- The large gap between AP50 and AP75 for every method shows that precise localisation,
  not just detection, is the main bottleneck. Small pedestrians remain the hardest case.
- These are descriptive comparisons on one split with three seeds, not significance tests.

### Next steps

- Use the enhancer to guide detector features rather than only transforming the input image.
- Add a higher-resolution (P2) detection head to target small pedestrians.
- Tune the freeze length (e.g. 15 / 30 / 50 epochs) and the constraint weights on validation
  data, then confirm on a fresh, untouched test split.

## Repository layout

```
prepare_bdd100k_night.py      Build the fixed nighttime split from raw BDD100K
night_enhancement_v1/
  night_joint.py              Enhancer + detector model and auxiliary losses
  run_experiment.py           Shared training configuration
  vendor/zero_dce_official.py Unmodified upstream Zero-DCE++ network
  weights/                    Upstream Zero-DCE++ checkpoint (not a trained result)
night_train960_v1/
  staged_adapter.py           30-epoch freeze then joint training
  train_trial.py              One 960 px training run (raw / frozen / staged)
  common.py, ...              Config, checks and diagnostics
night_confirm960_v1/          Seed 0 and 123 confirmation runs
night_final_test_v1/          One-off evaluation of the locked models on the test split
reference_config/             Ultralytics baseline arguments used as the starting config
```

`night_confirm960_v1/engine/` and `night_final_test_v1/engine/` are identical copies of
`night_train960_v1/`, kept so that each stage runs with its own code snapshot.

## Running the code

This repository contains code only. It does **not** include BDD100K images, `yolov8n.pt`,
or the trained `best.pt` checkpoints, so it is not a one-command reproduction.

```bash
pip install -r requirements.txt

# 1. Build the dataset split
python prepare_bdd100k_night.py --raw <bdd100k_raw_dir> --out <project>/datasets/night_pedestrian_v1

# 2. Train one configuration (seed 42)
python -u night_train960_v1/train_trial.py --project <project> --kind staged --output <new_run_dir>
```

`--kind` accepts `raw`, `frozen` or `staged`. Scripts default to the original server path
`/root/autodl-tmp/night_project`; pass `--project` to use another location.
The scripts verify source-file hashes, sample counts and the environment, and refuse to
run if these do not match.

Comments in this repository were shortened for publication; the code logic is unchanged.
The hashes recorded in `locked_models.json` and `seed42_reference.json` describe the original
experiment code and checkpoints, so `run_confirm960.py` and `run_final_test.py` document the
evaluation procedure but will not replay against this cleaned copy.

## Acknowledgements

- **Zero-DCE++**: C. Li, C. Guo and C. C. Loy, "Learning to Enhance Low-Light Image via
  Zero-Reference Deep Curve Estimation", *IEEE TPAMI*, 2022.
  [Official code](https://github.com/Li-Chongyi/Zero-DCE_extension). The network file and
  checkpoint in `night_enhancement_v1/` are redistributed unmodified under
  CC BY-NC 4.0 (academic, non-commercial use). See `night_enhancement_v1/THIRD_PARTY.md`.
- **YOLOv8**: [Ultralytics](https://github.com/ultralytics/ultralytics).
- **BDD100K**: F. Yu et al., [bdd100k](https://github.com/bdd100k/bdd100k).
