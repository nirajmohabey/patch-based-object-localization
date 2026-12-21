"""
CLI: run full experiment pipeline or detect on a single image.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from detection.pipeline import run_detector_cnn
from models.cnn_patch_classifier import load_model_from_checkpoint
from src.config import load_config, repo_root


def _load_image_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as source:
        if max(source.size) > 4096 or source.width * source.height > 4_000_000:
            raise ValueError("Resize the image to at most 4096 per side and 4 megapixels")
        pixels = np.asarray(source.convert("RGB"), dtype=np.float32)
    pixels /= 255.0
    return pixels


def cmd_experiment(_args: argparse.Namespace) -> None:
    from experiments.run_all import main as run_experiment_main

    run_experiment_main()


def cmd_detect(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    ckpt = repo_root() / cfg["paths"]["checkpoint"]
    if not ckpt.is_file():
        raise SystemExit(
            f"Checkpoint not found at {ckpt}. Run `python -m src.cli experiment` first."
        )
    device_str = str(cfg["model"]["train"]["device"])
    if device_str == "auto":
        import torch

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        import torch

        device = torch.device(device_str)

    model = load_model_from_checkpoint(ckpt, device)
    image = _load_image_rgb(Path(args.image))
    h, w, _ = image.shape
    ws = int(cfg["model"]["window_size"])
    if h < ws or w < ws:
        raise SystemExit(f"Image must be at least {ws}x{ws} pixels.")

    preds = run_detector_cnn(
        image,
        model,
        device,
        num_foreground_classes=int(cfg["dataset"]["num_classes"]),
        window_size=ws,
        stride=int(cfg["detection"]["stride"]),
        score_threshold=float(args.threshold or cfg["detection"]["score_threshold"]),
        nms_iou_threshold=float(cfg["detection"]["nms_iou_threshold"]),
        top_k_per_class=int(cfg["detection"]["top_k_per_class"]),
        max_total_detections=int(cfg["detection"]["max_total_detections"]),
    )
    serializable = [
        {
            "x1": d.x1,
            "y1": d.y1,
            "x2": d.x2,
            "y2": d.y2,
            "score": d.score,
            "class_id": d.class_id,
        }
        for d in preds
    ]
    print(json.dumps(serializable, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description="Patch-based object localization")
    sub = p.add_subparsers(dest="command", required=True)

    p_exp = sub.add_parser("experiment", help="Train CNN, run baselines, write metrics.json")
    p_exp.set_defaults(func=cmd_experiment)

    p_det = sub.add_parser("detect", help="Run CNN detector on an image (requires checkpoint)")
    p_det.add_argument("image", type=str, help="Path to RGB image")
    p_det.add_argument("--config", type=str, default=None, help="YAML config path")
    p_det.add_argument("--threshold", type=float, default=None, help="Override score threshold")
    p_det.set_defaults(func=cmd_detect)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
