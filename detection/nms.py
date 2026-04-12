"""
Greedy Non-Maximum Suppression for axis-aligned boxes.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from evaluation.iou import iou_xyxy


def nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    iou_threshold: float,
    top_k: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Per-class NMS: suppress overlapping predictions of the same class.

    boxes: (N, 4) xyxy
    scores: (N,)
    class_ids: (N,) int

    Returns filtered boxes, scores, class_ids (at most top_k per class before global cap).
    """
    if len(boxes) == 0:
        return boxes, scores, class_ids

    keep_boxes: List[np.ndarray] = []
    keep_scores: List[float] = []
    keep_classes: List[int] = []

    unique_classes = np.unique(class_ids)
    for c in unique_classes:
        idx = np.where(class_ids == c)[0]
        order = idx[np.argsort(-scores[idx])]
        selected: List[int] = []
        while order.size > 0 and len(selected) < top_k:
            i = int(order[0])
            selected.append(i)
            if order.size == 1:
                break
            rest = order[1:]
            ious = np.array(
                [iou_xyxy(boxes[i], boxes[j]) for j in rest],
                dtype=np.float32,
            )
            rest = rest[ious < iou_threshold]
            order = rest

        for i in selected:
            keep_boxes.append(boxes[i])
            keep_scores.append(float(scores[i]))
            keep_classes.append(int(class_ids[i]))

    if not keep_boxes:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )

    return (
        np.stack(keep_boxes, axis=0).astype(np.float32),
        np.array(keep_scores, dtype=np.float32),
        np.array(keep_classes, dtype=np.int64),
    )
