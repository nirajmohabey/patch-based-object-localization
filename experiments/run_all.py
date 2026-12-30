"""
Train CNN, evaluate baselines (SSD template, NCC) and CNN on the test split,
run threshold/stride sweeps, and write results to data/results/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset.synthetic import BBox, SyntheticLocalizationDataset, generate_split
from detection.pipeline import (
    run_detector_baseline_ncc,
    run_detector_baseline_ssd,
    run_detector_cnn,
)
from detection.types import Detection
from evaluation.detection_metrics import evaluate_detections
from models.baselines import BaselineTemplates
from models.cnn_patch_classifier import (
    load_model_from_checkpoint,
    save_checkpoint,
    train_cnn_classifier,
)
from src.config import load_config


def _print_metrics_summary(results: Dict[str, Any]) -> None:
    """Human-readable table; numeric formatting matches README (4 decimal places)."""
    lines = [
        "",
        "=== Test-set metrics (IoU>=0.5, GT aligned to patch window) ===",
        f"{'Method':<22} {'Precision':>10} {'Recall':>10} {'F1':>10} {'mAP':>10}",
        "-" * 64,
    ]
    rows = [
        ("SSD (mean template)", "baseline_ssd"),
        ("NCC (mean template)", "baseline_ncc"),
        ("CNN patch classifier", "cnn"),
    ]
    for label, key in rows:
        r = results[key]
        lines.append(
            f"{label:<22}"
            f"{r['precision']:>10.4f}"
            f"{r['recall']:>10.4f}"
            f"{r['f1']:>10.4f}"
            f"{r['mAP']:>10.4f}"
        )
    lines.append("-" * 64)
    for name, metric in (("mAP", "mAP"), ("F1", "f1")):
        label, key = max(rows, key=lambda row: results[row[1]][metric])
        lines.append(f"Best {name}: {label} ({results[key][metric]:.4f})")
    lines.append("")
    print("\n".join(lines))


def _parse_args():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config (default: configs/default.yaml)",
    )
    p.add_argument(
        "--baselines-only",
        action="store_true",
        help="Score the template baselines again and keep the saved CNN results",
    )
    return p.parse_args()


def _samples_list(ds: SyntheticLocalizationDataset):
    return list(ds.samples)


def _predict_dataset_cnn(
    ds: SyntheticLocalizationDataset,
    model,
    device: torch.device,
    cfg: Dict[str, Any],
) -> List[List[Detection]]:
    m = cfg["model"]
    d = cfg["detection"]
    num_classes = int(cfg["dataset"]["num_classes"])
    out: List[List[Detection]] = []
    for s in ds.samples:
        preds = run_detector_cnn(
            s.image,
            model,
            device,
            num_foreground_classes=num_classes,
            window_size=int(m["window_size"]),
            stride=int(d["stride"]),
            score_threshold=float(d["score_threshold"]),
            nms_iou_threshold=float(d["nms_iou_threshold"]),
            top_k_per_class=int(d["top_k_per_class"]),
            max_total_detections=int(d["max_total_detections"]),
        )
        out.append(preds)
    return out


def _predict_dataset_baseline(
    ds: SyntheticLocalizationDataset,
    templates: BaselineTemplates,
    cfg: Dict[str, Any],
    mode: str,
    thr: float,
) -> List[List[Detection]]:
    m = cfg["model"]
    d = cfg["detection"]
    out: List[List[Detection]] = []
    fn = run_detector_baseline_ssd if mode == "ssd" else run_detector_baseline_ncc
    for s in ds.samples:
        preds = fn(
            s.image,
            templates,
            window_size=int(m["window_size"]),
            stride=int(d["stride"]),
            score_threshold=thr,
            nms_iou_threshold=float(d["nms_iou_threshold"]),
            top_k_per_class=int(d["top_k_per_class"]),
            max_total_detections=int(d["max_total_detections"]),
        )
        out.append(preds)
    return out


def _gt_lists(ds: SyntheticLocalizationDataset) -> List[List[BBox]]:
    return [s.boxes for s in ds.samples]


def _image_sizes(ds: SyntheticLocalizationDataset) -> List[tuple]:
    return [(s.image.shape[0], s.image.shape[1]) for s in ds.samples]


def _at_threshold(preds: List[List[Detection]], thr: float) -> List[List[Detection]]:
    """Drop weak boxes. NMS lets only stronger boxes remove others, so this equals a new run."""
    return [[d for d in image if d.score >= thr] for image in preds]


def main(config_path: Path | None = None, baselines_only: bool = False) -> None:
    path = Path(config_path) if config_path is not None else ROOT / "configs" / "default.yaml"
    cfg = load_config(path)
    seed = int(cfg["project"]["seed"])
    np.random.seed(seed)
    torch.manual_seed(seed)

    ds_cfg = cfg["dataset"]
    num_classes = int(ds_cfg["num_classes"])
    image_size = int(ds_cfg["image_size"])

    results_dir = ROOT / cfg["experiments"]["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)

    train_ds = generate_split(
        "train",
        int(ds_cfg["train_samples"]),
        seed,
        image_size,
        num_classes,
        int(ds_cfg["min_objects"]),
        int(ds_cfg["max_objects"]),
        float(ds_cfg["noise_std"]),
        float(ds_cfg["background_level"]),
    )
    val_ds = generate_split(
        "val",
        int(ds_cfg["val_samples"]),
        seed + 1,
        image_size,
        num_classes,
        int(ds_cfg["min_objects"]),
        int(ds_cfg["max_objects"]),
        float(ds_cfg["noise_std"]),
        float(ds_cfg["background_level"]),
    )
    test_ds = generate_split(
        "test",
        int(ds_cfg["test_samples"]),
        seed + 2,
        image_size,
        num_classes,
        int(ds_cfg["min_objects"]),
        int(ds_cfg["max_objects"]),
        float(ds_cfg["noise_std"]),
        float(ds_cfg["background_level"]),
    )

    rng = np.random.default_rng(seed)
    templates = BaselineTemplates.from_training_data(
        _samples_list(train_ds),
        window_size=int(cfg["model"]["window_size"]),
        rng=rng,
    )

    iou_thr = float(cfg["evaluation"]["iou_match_threshold"])
    gts = _gt_lists(test_ds)
    img_hw = _image_sizes(test_ds)
    win_eval = int(cfg["model"]["window_size"])

    metrics_rel = cfg.get("paths", {}).get("metrics_json")
    out_json = ROOT / metrics_rel if metrics_rel else results_dir / "metrics.json"

    def score(ds: SyntheticLocalizationDataset, preds: List[List[Detection]]):
        return evaluate_detections(
            _gt_lists(ds),
            preds,
            num_classes,
            iou_thr,
            patch_eval_window=win_eval,
            image_sizes=_image_sizes(ds),
        )

    grid = sorted(float(v) for v in cfg["detection"]["baseline_threshold_grid"])
    baselines: Dict[str, Any] = {}
    for mode in ("ssd", "ncc"):
        val_preds = _predict_dataset_baseline(val_ds, templates, cfg, mode, grid[0])
        val_f1 = {thr: score(val_ds, _at_threshold(val_preds, thr)).f1 for thr in grid}
        thr = max(grid, key=val_f1.__getitem__)
        test_preds = _predict_dataset_baseline(test_ds, templates, cfg, mode, thr)
        baselines[f"baseline_{mode}"] = {
            **score(test_ds, test_preds).as_dict(),
            "score_threshold": thr,
            "validation_f1": val_f1[thr],
        }

    if baselines_only:
        results = {**json.loads(out_json.read_text(encoding="utf-8")), **baselines}
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        _print_metrics_summary(results)
        print(f"Updated the baselines in {out_json}")
        return

    device_str = str(cfg["model"]["train"]["device"])
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    tcfg = cfg["model"]["train"]
    cnn_cfg = cfg["model"]["cnn"]
    ch = tuple(int(x) for x in cnn_cfg["channels"])
    tr = train_cnn_classifier(
        train_samples=_samples_list(train_ds),
        val_samples=_samples_list(val_ds),
        window_size=int(cfg["model"]["window_size"]),
        num_foreground_classes=num_classes,
        epochs=int(tcfg["epochs"]),
        batch_size=int(tcfg["batch_size"]),
        lr=float(tcfg["lr"]),
        weight_decay=float(tcfg["weight_decay"]),
        device_str=device_str,
        seed=seed,
        channels=ch,
        hidden=int(cnn_cfg["hidden"]),
        dropout=float(cnn_cfg["dropout"]),
    )

    ckpt_path = ROOT / cfg["paths"]["checkpoint"]
    save_checkpoint(
        tr.model,
        ckpt_path,
        window_size=int(cfg["model"]["window_size"]),
        num_foreground_classes=num_classes,
        channels=ch,
        hidden=int(cfg["model"]["cnn"]["hidden"]),
        dropout=float(cfg["model"]["cnn"]["dropout"]),
    )

    model = load_model_from_checkpoint(ckpt_path, device)

    results: Dict[str, Any] = {
        "train_val_loss_tail": [float(x) for x in tr.history[-3:]],
        **baselines,
    }

    def eval_tag(tag: str, preds: List[List[Detection]]) -> None:
        results[tag] = score(test_ds, preds).as_dict()

    # Several sections need the same settings. Score the test images once per setting.
    cnn_predictions: Dict[tuple, List[List[Detection]]] = {}

    def predict_cnn() -> List[List[Detection]]:
        key = (cfg["detection"]["stride"], cfg["detection"]["score_threshold"])
        if key not in cnn_predictions:
            cnn_predictions[key] = _predict_dataset_cnn(test_ds, model, device, cfg)
        return cnn_predictions[key]

    eval_tag("cnn", predict_cnn())

    # Threshold sweep (CNN)
    sweep_scores: Dict[str, Any] = {}
    base_d = dict(cfg["detection"])
    for thr in cfg["experiments"]["threshold_sweep"]:
        cfg["detection"] = dict(base_d)
        cfg["detection"]["score_threshold"] = float(thr)
        preds = predict_cnn()
        m = evaluate_detections(
            gts,
            preds,
            num_classes,
            iou_thr,
            patch_eval_window=win_eval,
            image_sizes=img_hw,
        )
        sweep_scores[str(thr)] = {
            "f1": m.f1,
            "precision": m.precision,
            "recall": m.recall,
            "mAP": m.map_score,
        }
    cfg["detection"] = base_d
    results["cnn_threshold_sweep"] = sweep_scores

    # Stride sweep (CNN)
    stride_sweep: Dict[str, Any] = {}
    for st in cfg["experiments"]["stride_sweep"]:
        cfg["detection"] = dict(base_d)
        cfg["detection"]["stride"] = int(st)
        preds = predict_cnn()
        m = evaluate_detections(
            gts,
            preds,
            num_classes,
            iou_thr,
            patch_eval_window=win_eval,
            image_sizes=img_hw,
        )
        stride_sweep[str(st)] = {
            "f1": m.f1,
            "mAP": m.map_score,
        }
    cfg["detection"] = base_d
    results["cnn_stride_sweep"] = stride_sweep

    # Failure cases: lowest per-image F1 (CNN)
    preds_cnn = predict_cnn()
    failures = []
    for i, s in enumerate(test_ds.samples):
        m1 = evaluate_detections(
            [gts[i]],
            [preds_cnn[i]],
            num_classes,
            iou_thr,
            patch_eval_window=win_eval,
            image_sizes=[img_hw[i]],
        )
        failures.append((m1.f1, i, len(s.boxes), len(preds_cnn[i])))
    failures.sort(key=lambda t: t[0])
    results["failure_cases_low_f1"] = [
        {"image_index": i, "f1": f1, "num_gt": ng, "num_pred": np_}
        for f1, i, ng, np_ in failures[:8]
    ]

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)

    _print_metrics_summary(results)

    summary = {
        "baseline_ssd": results.get("baseline_ssd"),
        "baseline_ncc": results.get("baseline_ncc"),
        "cnn": results.get("cnn"),
        "cnn_threshold_sweep": results.get("cnn_threshold_sweep"),
        "cnn_stride_sweep": results.get("cnn_stride_sweep"),
    }
    print(json.dumps(summary, indent=2, default=str))
    print(f"Wrote {out_json}")


if __name__ == "__main__":
    args = _parse_args()
    main(Path(args.config) if args.config else None, baselines_only=args.baselines_only)
