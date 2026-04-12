"""
Sliding-window extraction and batched scoring for baselines and CNN.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal, Tuple

import numpy as np
import torch

from models.baselines import BaselineTemplates, score_patch_all_classes_ncc, score_patch_all_classes_ssd
from models.cnn_patch_classifier import PatchCNN, predict_patch_probs


@dataclass
class RawDetection:
    x1: int
    y1: int
    x2: int
    y2: int
    score: float
    class_id: int


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / (e.sum(axis=axis, keepdims=True) + 1e-12)


def scores_to_confidence(class_scores: np.ndarray) -> Tuple[float, int]:
    """Map vector of per-class scores to (confidence, class_id) via temperature softmax."""
    p = _softmax(class_scores.astype(np.float32) / 0.15, axis=0)
    cid = int(np.argmax(p))
    return float(p[cid]), cid


def slide_windows(
    image: np.ndarray,
    window_size: int,
    stride: int,
) -> List[Tuple[int, int, np.ndarray]]:
    """Yield (x1, y1, patch_hwc) for valid top-left corners."""
    h, w, _ = image.shape
    out: List[Tuple[int, int, np.ndarray]] = []
    for y in range(0, h - window_size + 1, stride):
        for x in range(0, w - window_size + 1, stride):
            patch = image[y : y + window_size, x : x + window_size, :]
            out.append((x, y, patch))
    return out


def collect_detections_baseline(
    image: np.ndarray,
    templates: BaselineTemplates,
    window_size: int,
    stride: int,
    score_threshold: float,
    mode: Literal["ssd", "ncc"],
) -> List[RawDetection]:
    scorer: Callable[[np.ndarray, BaselineTemplates], Tuple[np.ndarray, int]]
    if mode == "ssd":
        scorer = score_patch_all_classes_ssd
    else:
        scorer = score_patch_all_classes_ncc

    dets: List[RawDetection] = []
    for x, y, patch in slide_windows(image, window_size, stride):
        vec, _ = scorer(patch, templates)
        conf, cid = scores_to_confidence(vec)
        if conf >= score_threshold:
            dets.append(
                RawDetection(
                    x1=x,
                    y1=y,
                    x2=x + window_size,
                    y2=y + window_size,
                    score=conf,
                    class_id=cid,
                )
            )
    return dets


def collect_detections_cnn(
    image: np.ndarray,
    model: PatchCNN,
    device: torch.device,
    window_size: int,
    stride: int,
    score_threshold: float,
    num_foreground_classes: int,
) -> List[RawDetection]:
    """
    Foreground confidence = max softmax probability among object classes.
    Ignores background logit for scoring (but could gate with 1-p_bg).
    """
    dets: List[RawDetection] = []
    for x, y, patch in slide_windows(image, window_size, stride):
        probs = predict_patch_probs(model, patch, device)
        fg = probs[:num_foreground_classes]
        cid = int(np.argmax(fg))
        conf = float(fg[cid])
        if conf >= score_threshold:
            dets.append(
                RawDetection(
                    x1=x,
                    y1=y,
                    x2=x + window_size,
                    y2=y + window_size,
                    score=conf,
                    class_id=cid,
                )
            )
    return dets


def collect_detections_cnn_batched(
    image: np.ndarray,
    model: PatchCNN,
    device: torch.device,
    window_size: int,
    stride: int,
    score_threshold: float,
    num_foreground_classes: int,
    batch_size: int = 256,
) -> List[RawDetection]:
    """Faster sliding window using batched forward passes."""
    model.eval()
    coords: List[Tuple[int, int]] = []
    patches: List[np.ndarray] = []
    for x, y, patch in slide_windows(image, window_size, stride):
        coords.append((x, y))
        patches.append(patch)

    dets: List[RawDetection] = []
    if not patches:
        return dets

    for start in range(0, len(patches), batch_size):
        batch = patches[start : start + batch_size]
        xs = torch.stack(
            [
                torch.from_numpy(np.transpose(p.astype(np.float32), (2, 0, 1)))
                for p in batch
            ],
            dim=0,
        ).to(device)
        with torch.no_grad():
            logits = model(xs)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
        for i in range(probs.shape[0]):
            fg = probs[i, :num_foreground_classes]
            cid = int(np.argmax(fg))
            conf = float(fg[cid])
            if conf >= score_threshold:
                x, y = coords[start + i]
                dets.append(
                    RawDetection(
                        x1=x,
                        y1=y,
                        x2=x + window_size,
                        y2=y + window_size,
                        score=conf,
                        class_id=cid,
                    )
                )
    return dets
