"""Smoke test: small synthetic split, train, detect, evaluate."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataset.synthetic import generate_split
from detection.pipeline import run_detector_cnn
from evaluation.detection_metrics import evaluate_detections
from models.baselines import BaselineTemplates
from models.cnn_patch_classifier import train_cnn_classifier
from src.config import load_config


def test_pipeline_fast_config():
    cfg = load_config(ROOT / "configs" / "fast.yaml")
    seed = int(cfg["project"]["seed"])
    np.random.seed(seed)
    torch.manual_seed(seed)

    nc = int(cfg["dataset"]["num_classes"])
    imsz = int(cfg["dataset"]["image_size"])
    train_ds = generate_split(
        "train",
        int(cfg["dataset"]["train_samples"]),
        seed,
        imsz,
        nc,
        int(cfg["dataset"]["min_objects"]),
        int(cfg["dataset"]["max_objects"]),
        float(cfg["dataset"]["noise_std"]),
        float(cfg["dataset"]["background_level"]),
    )
    test_ds = generate_split(
        "test",
        int(cfg["dataset"]["test_samples"]),
        seed + 9,
        imsz,
        nc,
        int(cfg["dataset"]["min_objects"]),
        int(cfg["dataset"]["max_objects"]),
        float(cfg["dataset"]["noise_std"]),
        float(cfg["dataset"]["background_level"]),
    )

    rng = np.random.default_rng(seed)
    templates = BaselineTemplates.from_training_data(
        list(train_ds.samples),
        window_size=int(cfg["model"]["window_size"]),
        rng=rng,
    )
    assert len(templates.templates) >= 1

    cnn = cfg["model"]["cnn"]
    tr = train_cnn_classifier(
        train_samples=list(train_ds.samples),
        val_samples=list(train_ds.samples)[:5],
        window_size=int(cfg["model"]["window_size"]),
        num_foreground_classes=nc,
        epochs=int(cfg["model"]["train"]["epochs"]),
        batch_size=int(cfg["model"]["train"]["batch_size"]),
        lr=float(cfg["model"]["train"]["lr"]),
        weight_decay=float(cfg["model"]["train"]["weight_decay"]),
        device_str="cpu",
        seed=seed,
        channels=tuple(int(x) for x in cnn["channels"]),
        hidden=int(cnn["hidden"]),
        dropout=float(cnn["dropout"]),
    )

    device = torch.device("cpu")
    model = tr.model.to(device)
    model.eval()

    gts = [s.boxes for s in test_ds.samples]
    preds = []
    for s in test_ds.samples:
        preds.append(
            run_detector_cnn(
                s.image,
                model,
                device,
                num_foreground_classes=nc,
                window_size=int(cfg["model"]["window_size"]),
                stride=int(cfg["detection"]["stride"]),
                score_threshold=float(cfg["detection"]["score_threshold"]),
                nms_iou_threshold=float(cfg["detection"]["nms_iou_threshold"]),
                top_k_per_class=int(cfg["detection"]["top_k_per_class"]),
                max_total_detections=int(cfg["detection"]["max_total_detections"]),
            )
        )

    hw = [(s.image.shape[0], s.image.shape[1]) for s in test_ds.samples]
    m = evaluate_detections(
        gts,
        preds,
        nc,
        float(cfg["evaluation"]["iou_match_threshold"]),
        patch_eval_window=int(cfg["model"]["window_size"]),
        image_sizes=hw,
    )
    assert 0.0 <= m.precision <= 1.0
    assert 0.0 <= m.recall <= 1.0
    assert m.map_score >= 0.0
