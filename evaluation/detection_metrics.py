"""
Per-image and dataset-level detection metrics: matching with IoU,
precision/recall/F1, and mean Average Precision (mAP) per VOC-style pooling.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from dataset.synthetic import BBox
from detection.types import Detection
from evaluation.iou import iou_xyxy


def normalize_gt_to_patch_window(
    images_gt: List[List[BBox]],
    image_sizes: Sequence[Tuple[int, int]],
    window_size: int,
) -> List[List[BBox]]:
    """
    Map each GT box to a fixed window_size square aligned to the object center,
    clipped to image bounds. This matches patch-based localization evaluation where
    predictions are always window_size squares.
    """
    out: List[List[BBox]] = []
    for gt, (H, W) in zip(images_gt, image_sizes):
        row: List[BBox] = []
        for b in gt:
            cx = (b.x1 + b.x2) // 2
            cy = (b.y1 + b.y2) // 2
            half = window_size // 2
            x1 = cx - half
            y1 = cy - half
            x1 = max(0, min(x1, W - window_size))
            y1 = max(0, min(y1, H - window_size))
            row.append(BBox(x1, y1, x1 + window_size, y1 + window_size, b.class_id))
        out.append(row)
    return out


def _box_to_arr(b: BBox | Detection) -> np.ndarray:
    if isinstance(b, BBox):
        return np.array([b.x1, b.y1, b.x2, b.y2], dtype=np.float32)
    return np.array([b.x1, b.y1, b.x2, b.y2], dtype=np.float32)


@dataclass
class PerClassCounts:
    tp: int
    fp: int
    fn: int


@dataclass
class DetectionMetrics:
    """Micro-averaged precision/recall/F1 plus mean AP over classes."""

    precision: float
    recall: float
    f1: float
    map_score: float
    ap_per_class: Dict[int, float]
    counts_per_class: Dict[int, PerClassCounts]

    def as_dict(self) -> dict:
        return {
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "mAP": self.map_score,
            "ap_per_class": {int(k): float(v) for k, v in self.ap_per_class.items()},
            "counts_per_class": {
                int(k): {"tp": v.tp, "fp": v.fp, "fn": v.fn}
                for k, v in self.counts_per_class.items()
            },
        }


def _voc_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    """11-point interpolation optional; use all-point AP (COCO-style integral)."""
    if recall.size == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return ap


def _evaluate_class_voc(
    images_gt: List[List[BBox]],
    images_pred: List[List[Detection]],
    class_id: int,
    iou_threshold: float,
) -> Tuple[float, PerClassCounts]:
    """
    Pool class_id detections across images (sorted by score), assign TP/FP,
    compute AP and aggregate tp/fp/fn for that class.
    """
    total_gt = 0
    for gt in images_gt:
        total_gt += sum(1 for b in gt if b.class_id == class_id)

    # For each image, list of GT boxes for this class
    gts_per_image_local: List[List[BBox]] = []
    for gt in images_gt:
        gts_per_image_local.append([b for b in gt if b.class_id == class_id])

    dets: List[Tuple[float, int, Detection]] = []
    for img_idx, pred in enumerate(images_pred):
        for p in pred:
            if p.class_id == class_id:
                dets.append((p.score, img_idx, p))
    dets.sort(key=lambda t: -t[0])

    matched: Dict[int, set] = {i: set() for i in range(len(images_gt))}

    tp_list: List[int] = []

    for score, img_idx, p in dets:
        gts = gts_per_image_local[img_idx]
        best_k = -1
        best_iou = 0.0
        pb = _box_to_arr(p)
        for k, g in enumerate(gts):
            if k in matched[img_idx]:
                continue
            iou = iou_xyxy(pb, _box_to_arr(g))
            if iou > best_iou:
                best_iou = iou
                best_k = k
        if best_k >= 0 and best_iou >= iou_threshold:
            tp_list.append(1)
            matched[img_idx].add(best_k)
        else:
            tp_list.append(0)

    tp_total = int(sum(tp_list))
    fp_total = len(tp_list) - tp_total

    fn_total = 0
    for img_idx, gts in enumerate(gts_per_image_local):
        fn_total += len(gts) - len(matched[img_idx])

    if not dets and total_gt == 0:
        return 0.0, PerClassCounts(0, 0, 0)

    tp_cum = np.cumsum(np.array(tp_list, dtype=np.float32))
    fp_cum = np.cumsum(1.0 - np.array(tp_list, dtype=np.float32))
    recalls = tp_cum / max(total_gt, 1)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
    ap = _voc_ap(recalls.astype(np.float64), precisions.astype(np.float64))

    counts = PerClassCounts(tp=int(tp_total), fp=int(fp_total), fn=int(fn_total))
    return ap, counts


def evaluate_detections(
    images_gt: List[List[BBox]],
    images_pred: List[List[Detection]],
    num_classes: int,
    iou_match_threshold: float,
    *,
    patch_eval_window: int | None = None,
    image_sizes: Sequence[Tuple[int, int]] | None = None,
) -> DetectionMetrics:
    assert len(images_gt) == len(images_pred)
    if patch_eval_window is not None:
        if image_sizes is None or len(image_sizes) != len(images_gt):
            raise ValueError("image_sizes required when patch_eval_window is set")
        images_gt = normalize_gt_to_patch_window(
            images_gt, image_sizes, patch_eval_window
        )

    ap_per_class: Dict[int, float] = {}
    counts_per_class: Dict[int, PerClassCounts] = {}

    sum_tp = sum_fp = sum_fn = 0
    ap_vals: List[float] = []

    for c in range(num_classes):
        ap, pc = _evaluate_class_voc(images_gt, images_pred, c, iou_match_threshold)
        ap_per_class[c] = ap
        counts_per_class[c] = pc
        # AP is undefined for a class with no ground truth, so it stays out of the mean.
        if pc.tp + pc.fn > 0:
            ap_vals.append(ap)
        sum_tp += pc.tp
        sum_fp += pc.fp
        sum_fn += pc.fn

    prec = sum_tp / max(sum_tp + sum_fp, 1)
    rec = sum_tp / max(sum_tp + sum_fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    map_score = float(np.mean(ap_vals)) if ap_vals else 0.0

    return DetectionMetrics(
        precision=float(prec),
        recall=float(rec),
        f1=float(f1),
        map_score=map_score,
        ap_per_class=ap_per_class,
        counts_per_class=counts_per_class,
    )
