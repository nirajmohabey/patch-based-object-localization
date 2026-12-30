# Patch-Based Object Localization

Compare a sliding-window CNN with template matching on synthetic images of bars and squares. The evaluation reports localization precision, recall, and mean average precision.

---

## Model comparison (test set, default config)

| Method | Precision | Recall | F1 | mAP |
|--------|-----------|--------|-----|---------|
| SSD (mean template) | 0.7713 | 0.6320 | 0.6948 | 0.5811 |
| **NCC (mean template)** | 0.8632 | 0.8279 | 0.8452 | 0.8037 |
| CNN patch classifier | 0.1372 | 0.9932 | 0.2411 | 0.7930 |

**Best method:** NCC template matching. It matches the CNN on mAP and makes far fewer false detections. The CNN finds almost every object but about 6 in 7 of its boxes are wrong. No cutoff in the CNN sweep reaches an F1 above 0.25.

This benchmark favors template matching: every object has the same three shapes and a plain background. It does not show how either method handles real photos.

**Cutoffs:** SSD uses 0.45 and NCC uses 0.75, each with the best F1 on the validation images. The CNN uses the fixed 0.55. An earlier version scored templates with a softmax over the three classes. That gave empty background a score near 0.35 and made both baselines look much worse.

**CNN results** come from the original training run and were not repeated.

**CNN AP by class** (0 = horizontal bar, 1 = vertical bar, 2 = square): **0.6516** · **0.7439** · **0.9835**

**Notes:** IoU ≥ 0.5, VOC-style matching; mAP averages the classes that have ground truth; GT boxes are **aligned to the fixed patch window** (centered square) so IoU matches square predictions. Values above are **4 dp**, rounded from [`data/results/metrics.json`](data/results/metrics.json) (seed **42**). Threshold **0.45** reaches **mAP 0.8054**; stride **8** gives **F1 0.2939** vs **0.2411** at stride 4 — see JSON sweeps.

---

## Example: synthetic input → CNN boxes

Fixed **window_size × window_size** proposals after NMS; labels show **class + confidence** (same domain as training).

| Input | CNN predictions |
|:---:|:---:|
| ![Synthetic input](assets/examples/01_input.png) | ![CNN boxes](assets/examples/02_cnn_predictions.png) |

| Second scene | CNN predictions |
|:---:|:---:|
| ![Synthetic input](assets/examples/03_input.png) | ![CNN boxes](assets/examples/04_cnn_predictions.png) |

Regenerate (after `experiments/run_all.py`): `python experiments/render_examples.py`

---

## Problem (scope)

| | |
|--|--|
| **In** | RGB image `H×W×3`, values in `[0,1]` |
| **Out** | Axis-aligned **square** boxes + **class id** + **score** |
| **Task** | **Where** is each object, **which** of three shape classes |

**In scope:** Controlled benchmark, full labels, baselines, and standard detection metrics.  
**Out of scope:** Open-set detection, COCO-style scale/anchor systems, natural-image claims.

---

## Solution

| Piece | What it does |
|--------|----------------|
| **Dataset** | Procedural images; non-overlapping objects; noise; train/val/test with fixed seeds |
| **Baselines** | Per-class mean patch; **SSD** and **NCC** scores at each window |
| **CNN** | Conv stack → softmax over **3 classes + background**; trained with **cross-entropy** on positive/negative crops |
| **Detection** | Sliding window → threshold → **class-wise NMS** → top-k |
| **Evaluation** | IoU, micro P/R/F1, per-class AP, **mAP** |

---

## Architecture (data flow)

```
YAML config
    → synthetic images + GT boxes
    → train CNN + build templates
    → sliding-window scoring (SSD | NCC | CNN)
    → threshold + NMS + top-k
    → predictions
    → IoU matching → P/R/F1 + mAP
    → metrics.json + console table
```

| Module | Role |
|--------|------|
| `configs/default.yaml` | Single source of hyperparameters |
| `dataset/synthetic.py` | Scene generation |
| `models/baselines.py` | Templates, SSD/NCC |
| `models/cnn_patch_classifier.py` | CNN train/load |
| `detection/` | Windowing, NMS, detector API |
| `evaluation/` | IoU, mAP, GT–patch alignment |
| `experiments/run_all.py` | Train, eval, sweeps |
| `experiments/render_examples.py` | README figures |
| `src/cli.py` | `experiment`, `detect` |

---

## Core capabilities

- **Localization** — Dense patch scoring + NMS  
- **Evaluation** — mAP, precision, recall, F1, per-class AP  
- **Baselines** — Same pipeline and metrics as CNN  
- **Experimentation** — Threshold/stride sweeps in JSON  

---

## Tech stack

| Area | Stack |
|------|--------|
| Runtime | Python ≥ 3.10 |
| ML | PyTorch, NumPy |
| Config | PyYAML |
| Images | Pillow, Matplotlib |
| Quality | pytest |

---

## How to run

```bash
pip install -r requirements.txt
python experiments/run_all.py
python experiments/render_examples.py
```

Score the template baselines again without training the CNN:

```bash
python experiments/run_all.py --baselines-only
```

```bash
python -m pytest tests -v
```

```bash
python -m src.cli experiment
python -m src.cli detect path/to/image.png
```

Quick CI-sized run (writes `data/results/metrics_fast.json` only):

```bash
python experiments/run_all.py --config configs/fast.yaml
```

---

## Limitations

- **Synthetic data** — not evidence of natural-image performance  
- **Fixed square window** — no pyramid, no box regression  
- **Not YOLO / Faster R-CNN** — no anchor grid or two-stage detector; this is **patch classification + sliding window**  
- **Cost** — window count scales with resolution and inverse stride  
- **Operating point** — the CNN default skews to **high recall**; its cutoff is not tuned on validation images  

---

## Legacy

`archive/` — old notebook, prior README, and unrelated demo assets. **Not** used by the current pipeline.
