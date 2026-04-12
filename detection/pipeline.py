"""
End-to-end detection: sliding window → raw boxes → NMS → final detections.
"""

from __future__ import annotations

from typing import List

import numpy as np
import torch

from detection.nms import nms
from detection.sliding_window import RawDetection, collect_detections_baseline, collect_detections_cnn_batched
from detection.types import Detection
from models.baselines import BaselineTemplates
from models.cnn_patch_classifier import PatchCNN


def _raw_to_arrays(raw: List[RawDetection]) -> tuple:
    if not raw:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )
    boxes = np.array([[r.x1, r.y1, r.x2, r.y2] for r in raw], dtype=np.float32)
    scores = np.array([r.score for r in raw], dtype=np.float32)
    classes = np.array([r.class_id for r in raw], dtype=np.int64)
    return boxes, scores, classes


def _arrays_to_detections(boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray) -> List[Detection]:
    out: List[Detection] = []
    for i in range(boxes.shape[0]):
        out.append(
            Detection(
                x1=float(boxes[i, 0]),
                y1=float(boxes[i, 1]),
                x2=float(boxes[i, 2]),
                y2=float(boxes[i, 3]),
                score=float(scores[i]),
                class_id=int(classes[i]),
            )
        )
    return out


def run_detector_baseline_ssd(
    image: np.ndarray,
    templates: BaselineTemplates,
    window_size: int,
    stride: int,
    score_threshold: float,
    nms_iou_threshold: float,
    top_k_per_class: int,
    max_total_detections: int,
) -> List[Detection]:
    raw = collect_detections_baseline(
        image, templates, window_size, stride, score_threshold, mode="ssd"
    )
    boxes, scores, classes = _raw_to_arrays(raw)
    boxes, scores, classes = nms(boxes, scores, classes, nms_iou_threshold, top_k_per_class)
    dets = _arrays_to_detections(boxes, scores, classes)
    dets.sort(key=lambda d: -d.score)
    return dets[:max_total_detections]


def run_detector_baseline_ncc(
    image: np.ndarray,
    templates: BaselineTemplates,
    window_size: int,
    stride: int,
    score_threshold: float,
    nms_iou_threshold: float,
    top_k_per_class: int,
    max_total_detections: int,
) -> List[Detection]:
    raw = collect_detections_baseline(
        image, templates, window_size, stride, score_threshold, mode="ncc"
    )
    boxes, scores, classes = _raw_to_arrays(raw)
    boxes, scores, classes = nms(boxes, scores, classes, nms_iou_threshold, top_k_per_class)
    dets = _arrays_to_detections(boxes, scores, classes)
    dets.sort(key=lambda d: -d.score)
    return dets[:max_total_detections]


def run_detector_cnn(
    image: np.ndarray,
    model: PatchCNN,
    device: torch.device,
    num_foreground_classes: int,
    window_size: int,
    stride: int,
    score_threshold: float,
    nms_iou_threshold: float,
    top_k_per_class: int,
    max_total_detections: int,
) -> List[Detection]:
    raw = collect_detections_cnn_batched(
        image,
        model,
        device,
        window_size,
        stride,
        score_threshold,
        num_foreground_classes,
    )
    boxes, scores, classes = _raw_to_arrays(raw)
    boxes, scores, classes = nms(boxes, scores, classes, nms_iou_threshold, top_k_per_class)
    dets = _arrays_to_detections(boxes, scores, classes)
    dets.sort(key=lambda d: -d.score)
    return dets[:max_total_detections]
