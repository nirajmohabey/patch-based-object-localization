"""
Synthetic multi-class localization dataset with ground-truth axis-aligned boxes.

Images are float32 RGB in [0, 1]. Boxes are [x1, y1, x2, y2] with integer
pixel coordinates; x2 > x1, y2 > y1 (x2,y2 exclusive for slicing consistency).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, List, Tuple

import numpy as np


@dataclass(frozen=True)
class BBox:
    x1: int
    y1: int
    x2: int
    y2: int
    class_id: int

    def as_tuple(self) -> Tuple[int, int, int, int]:
        return (self.x1, self.y1, self.x2, self.y2)

    def area(self) -> float:
        return float(max(0, self.x2 - self.x1) * max(0, self.y2 - self.y1))


@dataclass
class DetectionSample:
    image: np.ndarray  # (H, W, 3) float32 [0,1]
    boxes: List[BBox]
    split: str
    index: int


def _clip(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))


def _boxes_overlap(
    ax1: int, ay1: int, ax2: int, ay2: int,
    bx1: int, by1: int, bx2: int, by2: int,
) -> bool:
    return ax1 < bx2 and bx1 < ax2 and ay1 < by2 and by1 < ay2


def _draw_horizontal_bar(
    canvas: np.ndarray, x1: int, y1: int, x2: int, y2: int, rgb: np.ndarray
) -> None:
    canvas[y1:y2, x1:x2, :] = rgb


def _draw_vertical_bar(
    canvas: np.ndarray, x1: int, y1: int, x2: int, y2: int, rgb: np.ndarray
) -> None:
    canvas[y1:y2, x1:x2, :] = rgb


def _draw_square(
    canvas: np.ndarray, x1: int, y1: int, x2: int, y2: int, rgb: np.ndarray
) -> None:
    canvas[y1:y2, x1:x2, :] = rgb


def _random_rgb(rng: np.random.Generator, min_channel: float = 0.15) -> np.ndarray:
    c = rng.random(3).astype(np.float32)
    c = np.clip(c, min_channel, 1.0)
    return c


def _sample_geometry(
    rng: np.random.Generator, class_id: int, image_size: int
) -> Tuple[int, int, int, int]:
    """Return x1,y1,x2,y2 for class template footprint."""
    margin = 4
    if class_id == 0:
        bw = int(rng.integers(28, min(48, image_size - 2 * margin)))
        bh = int(rng.integers(8, 14))
        x1 = int(rng.integers(margin, image_size - margin - bw))
        y1 = int(rng.integers(margin, image_size - margin - bh))
        return x1, y1, x1 + bw, y1 + bh
    if class_id == 1:
        bh = int(rng.integers(28, min(48, image_size - 2 * margin)))
        bw = int(rng.integers(8, 14))
        x1 = int(rng.integers(margin, image_size - margin - bw))
        y1 = int(rng.integers(margin, image_size - margin - bh))
        return x1, y1, x1 + bw, y1 + bh
    if class_id == 2:
        s = int(rng.integers(16, min(28, image_size - 2 * margin)))
        x1 = int(rng.integers(margin, image_size - margin - s))
        y1 = int(rng.integers(margin, image_size - margin - s))
        return x1, y1, x1 + s, y1 + s
    raise ValueError(f"Unknown class_id {class_id}")


def _draw_object(
    canvas: np.ndarray,
    class_id: int,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    rgb: np.ndarray,
) -> None:
    if class_id == 0:
        _draw_horizontal_bar(canvas, x1, y1, x2, y2, rgb)
    elif class_id == 1:
        _draw_vertical_bar(canvas, x1, y1, x2, y2, rgb)
    elif class_id == 2:
        _draw_square(canvas, x1, y1, x2, y2, rgb)
    else:
        raise ValueError(f"Unknown class {class_id}")


def generate_single_image(
    rng: np.random.Generator,
    image_size: int,
    num_classes: int,
    min_objects: int,
    max_objects: int,
    noise_std: float,
    background_level: float,
) -> Tuple[np.ndarray, List[BBox]]:
    img = np.ones((image_size, image_size, 3), dtype=np.float32) * float(background_level)
    n_obj = int(rng.integers(min_objects, max_objects + 1))
    boxes: List[BBox] = []
    tries = 0
    while len(boxes) < n_obj and tries < n_obj * 80:
        tries += 1
        cid = int(rng.integers(0, num_classes))
        x1, y1, x2, y2 = _sample_geometry(rng, cid, image_size)
        ok = True
        for b in boxes:
            if _boxes_overlap(x1, y1, x2, y2, b.x1, b.y1, b.x2, b.y2):
                ok = False
                break
        if not ok:
            continue
        rgb = _random_rgb(rng)
        _draw_object(img, cid, x1, y1, x2, y2, rgb)
        boxes.append(BBox(x1=x1, y1=y1, x2=x2, y2=y2, class_id=cid))

    noise = rng.normal(0.0, noise_std, img.shape).astype(np.float32)
    img = np.clip(img + noise, 0.0, 1.0)
    return img, boxes


class SyntheticLocalizationDataset:
    """In-memory synthetic dataset for a single split."""

    def __init__(self, samples: List[DetectionSample]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> DetectionSample:
        return self.samples[idx]

    def __iter__(self) -> Iterator[DetectionSample]:
        return iter(self.samples)


def generate_split(
    split: str,
    n_samples: int,
    seed: int,
    image_size: int,
    num_classes: int,
    min_objects: int,
    max_objects: int,
    noise_std: float,
    background_level: float,
) -> SyntheticLocalizationDataset:
    rng = np.random.default_rng(seed)
    samples: List[DetectionSample] = []
    for i in range(n_samples):
        img, boxes = generate_single_image(
            rng,
            image_size=image_size,
            num_classes=num_classes,
            min_objects=min_objects,
            max_objects=max_objects,
            noise_std=noise_std,
            background_level=background_level,
        )
        samples.append(DetectionSample(image=img, boxes=boxes, split=split, index=i))
    return SyntheticLocalizationDataset(samples)
