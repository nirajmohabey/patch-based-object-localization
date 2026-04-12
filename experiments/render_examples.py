"""
Save example PNGs for the README: synthetic scene + CNN window boxes.
Requires a trained checkpoint (run experiments/run_all.py first).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset.synthetic import generate_single_image
from detection.pipeline import run_detector_cnn
from models.cnn_patch_classifier import load_model_from_checkpoint
from src.config import load_config

CLASS_LABEL = ("Horizontal bar", "Vertical bar", "Square")
COLORS = ("#e41a1c", "#377eb8", "#4daf4a")


def _save_input(path: Path, image: np.ndarray, title: str) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(4, 4), dpi=150)
    ax.imshow(np.clip(image, 0, 1))
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _save_detections(
    path: Path,
    image: np.ndarray,
    dets,
    title: str,
    max_boxes: int = 16,
) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(4, 4), dpi=150)
    ax.imshow(np.clip(image, 0, 1))
    dets_sorted = sorted(dets, key=lambda d: -d.score)[:max_boxes]
    for d in dets_sorted:
        c = COLORS[d.class_id % len(COLORS)]
        w, h = d.x2 - d.x1, d.y2 - d.y1
        rect = patches.Rectangle(
            (d.x1, d.y1),
            w,
            h,
            linewidth=2,
            edgecolor=c,
            facecolor="none",
        )
        ax.add_patch(rect)
        label = f"{CLASS_LABEL[d.class_id][:3]} {d.score:.2f}"
        ax.text(
            d.x1,
            max(0, d.y1 - 3),
            label,
            color=c,
            fontsize=7,
            fontweight="bold",
            clip_on=True,
        )
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Render example figures into assets/examples/")
    p.add_argument("--config", type=str, default=None, help="YAML config (default: configs/default.yaml)")
    args = p.parse_args()

    cfg_path = Path(args.config) if args.config else ROOT / "configs" / "default.yaml"
    cfg = load_config(cfg_path)
    ckpt = ROOT / cfg["paths"]["checkpoint"]
    if not ckpt.is_file():
        print(f"Checkpoint not found: {ckpt}", file=sys.stderr)
        print("Train first: python experiments/run_all.py", file=sys.stderr)
        sys.exit(1)

    device_str = str(cfg["model"]["train"]["device"])
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    model = load_model_from_checkpoint(ckpt, device)

    ds = cfg["dataset"]
    d = cfg["detection"]
    m = cfg["model"]
    nc = int(ds["num_classes"])

    def _detect(image: np.ndarray):
        return run_detector_cnn(
            image,
            model,
            device,
            num_foreground_classes=nc,
            window_size=int(m["window_size"]),
            stride=int(d["stride"]),
            score_threshold=float(d["score_threshold"]),
            nms_iou_threshold=float(d["nms_iou_threshold"]),
            top_k_per_class=int(d["top_k_per_class"]),
            max_total_detections=int(d["max_total_detections"]),
        )

    rng = np.random.default_rng(12345)
    img, _gt = generate_single_image(
        rng,
        int(ds["image_size"]),
        nc,
        int(ds["min_objects"]),
        int(ds["max_objects"]),
        float(ds["noise_std"]),
        float(ds["background_level"]),
    )
    preds = _detect(img)

    out_dir = ROOT / "assets" / "examples"
    out_dir.mkdir(parents=True, exist_ok=True)

    _save_input(out_dir / "01_input.png", img, "Synthetic input (RGB)")
    _save_detections(
        out_dir / "02_cnn_predictions.png",
        img,
        preds,
        "CNN: sliding-window boxes (class + score)",
    )

    # Second scene (different seed) for variety
    rng2 = np.random.default_rng(54321)
    img2, _ = generate_single_image(
        rng2,
        int(ds["image_size"]),
        nc,
        int(ds["min_objects"]),
        int(ds["max_objects"]),
        float(ds["noise_std"]),
        float(ds["background_level"]),
    )
    preds2 = _detect(img2)
    _save_input(out_dir / "03_input.png", img2, "Synthetic input (RGB)")
    _save_detections(
        out_dir / "04_cnn_predictions.png",
        img2,
        preds2,
        "CNN: sliding-window boxes (class + score)",
    )

    print(f"Wrote {out_dir / '01_input.png'}")
    print(f"Wrote {out_dir / '02_cnn_predictions.png'}")
    print(f"Wrote {out_dir / '03_input.png'}")
    print(f"Wrote {out_dir / '04_cnn_predictions.png'}")


if __name__ == "__main__":
    main()
