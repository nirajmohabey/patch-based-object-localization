"""
Classical baselines: sum-of-squared-differences (template matching)
and normalized cross-correlation (NCC) against class mean templates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

from dataset.synthetic import DetectionSample


@dataclass
class BaselineTemplates:
    """Per-class mean RGB patch templates, shape (C, H, W) in channel-first order."""

    templates: Dict[int, np.ndarray]  # class_id -> (3, H, W) float32
    window_size: int
    background: np.ndarray = field(default_factory=lambda: np.ones(3, dtype=np.float32))  # RGB

    @classmethod
    def from_training_data(
        cls,
        samples: List[DetectionSample],
        window_size: int,
        rng: np.random.Generator,
        max_crops_per_image: int = 4,
    ) -> "BaselineTemplates":
        """Build mean template per class from centered crops around GT boxes."""
        buckets: Dict[int, List[np.ndarray]] = {}
        for s in samples:
            h, w, _ = s.image.shape
            for b in s.boxes:
                cx = (b.x1 + b.x2) // 2
                cy = (b.y1 + b.y2) // 2
                half = window_size // 2
                x1 = _clip(cx - half, 0, w - window_size)
                y1 = _clip(cy - half, 0, h - window_size)
                patch = s.image[y1 : y1 + window_size, x1 : x1 + window_size, :]
                if patch.shape[0] != window_size or patch.shape[1] != window_size:
                    continue
                chw = np.transpose(patch, (2, 0, 1)).astype(np.float32)
                buckets.setdefault(b.class_id, []).append(chw)

            # optional: extra jittered crops
            for _ in range(max(0, max_crops_per_image - len(s.boxes))):
                if not s.boxes:
                    break
                b = s.boxes[int(rng.integers(0, len(s.boxes)))]
                jx = int(rng.integers(-3, 4))
                jy = int(rng.integers(-3, 4))
                cx = _clip((b.x1 + b.x2) // 2 + jx, 0, w - 1)
                cy = _clip((b.y1 + b.y2) // 2 + jy, 0, h - 1)
                half = window_size // 2
                x1 = _clip(cx - half, 0, w - window_size)
                y1 = _clip(cy - half, 0, h - window_size)
                patch = s.image[y1 : y1 + window_size, x1 : x1 + window_size, :]
                if patch.shape[0] == window_size and patch.shape[1] == window_size:
                    chw = np.transpose(patch, (2, 0, 1)).astype(np.float32)
                    buckets.setdefault(b.class_id, []).append(chw)

        templates: Dict[int, np.ndarray] = {}
        for cid, plist in buckets.items():
            if not plist:
                continue
            stacked = np.stack(plist, axis=0).mean(axis=0)
            templates[cid] = stacked.astype(np.float32)

        # fill missing classes with zeros (degenerate but defined)
        all_ids = set()
        for s in samples:
            for b in s.boxes:
                all_ids.add(b.class_id)
        for cid in all_ids:
            if cid not in templates:
                templates[cid] = np.zeros((3, window_size, window_size), dtype=np.float32)

        # Objects cover a small part of each image, so the median pixel is background.
        medians = [np.median(s.image.reshape(-1, 3), axis=0) for s in samples]
        background = np.median(medians, axis=0).astype(np.float32) if medians else np.ones(3, np.float32)
        return cls(templates=templates, window_size=window_size, background=background)


def _clip(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))


def score_patch_ssd(patch_hwc: np.ndarray, tmpl: np.ndarray, background: np.ndarray) -> float:
    """
    Share of the patch's difference from the background that the template explains.
    1 is a perfect match. Empty background scores 0 or less, so a cutoff can reject it.
    patch_hwc: (H, W, 3), tmpl: (3, H, W), background: (3,)
    """
    p = np.transpose(patch_hwc.astype(np.float32), (2, 0, 1))
    to_template = float(np.sum((p - tmpl) ** 2))
    to_background = float(np.sum((p - background.reshape(3, 1, 1)) ** 2))
    return max(-1.0, 1.0 - to_template / (to_background + 1e-8))


def score_patch_ncc(patch_hwc: np.ndarray, tmpl: np.ndarray) -> float:
    """
    Strength of the best channel's normalized cross-correlation, in [0, 1].

    Objects have random colors. An object can be lighter or darker than the template
    in one channel and match the background in another, so the sign and the weak
    channels say nothing about its shape.
    """
    p = np.transpose(patch_hwc.astype(np.float32), (2, 0, 1))
    scores = []
    for c in range(3):
        an = (p[c] - p[c].mean()).reshape(-1)
        bn = (tmpl[c] - tmpl[c].mean()).reshape(-1)
        denom = float(np.linalg.norm(an) * np.linalg.norm(bn) + 1e-8)
        scores.append(abs(float(np.dot(an, bn) / denom)))
    return max(scores)


def score_patch_all_classes_ssd(
    patch_hwc: np.ndarray, templates: BaselineTemplates
) -> Tuple[np.ndarray, int]:
    """Return per-class scores (higher better) and argmax class."""
    scores = []
    for cid in sorted(templates.templates.keys()):
        scores.append(score_patch_ssd(patch_hwc, templates.templates[cid], templates.background))
    arr = np.array(scores, dtype=np.float32)
    best = int(np.argmax(arr)) if arr.size else 0
    cls_ids = sorted(templates.templates.keys())
    best_cid = cls_ids[best] if cls_ids else 0
    return arr, best_cid


def score_patch_all_classes_ncc(
    patch_hwc: np.ndarray, templates: BaselineTemplates
) -> Tuple[np.ndarray, int]:
    scores = []
    for cid in sorted(templates.templates.keys()):
        scores.append(score_patch_ncc(patch_hwc, templates.templates[cid]))
    arr = np.array(scores, dtype=np.float32)
    cls_ids = sorted(templates.templates.keys())
    best = int(np.argmax(arr)) if arr.size else 0
    best_cid = cls_ids[best] if cls_ids else 0
    return arr, best_cid
