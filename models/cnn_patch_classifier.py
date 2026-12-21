"""
Learned patch classifier: small CNN maps a fixed-size RGB patch to
foreground class logits plus a background logit.

Training objective: multi-class cross-entropy on crops labeled by
object class or background.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from dataset.synthetic import BBox, DetectionSample


def _device_from_config(s: str) -> torch.device:
    if s == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(s)


class PatchCNN(nn.Module):
    """
    Input: (B, 3, H, W) patches in [0,1].
    Output: (B, num_classes + 1) logits — last index is background.
    """

    def __init__(
        self,
        window_size: int,
        num_foreground_classes: int,
        channels: Tuple[int, ...] = (16, 32, 64),
        hidden: int = 128,
        dropout: float = 0.15,
    ):
        super().__init__()
        c1, c2, c3 = channels
        self.conv1 = nn.Conv2d(3, c1, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(c1)
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(c2)
        self.conv3 = nn.Conv2d(c2, c3, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(c3)
        self.pool = nn.MaxPool2d(2)
        # after 3 pools: floor(floor(floor(W/2)/2)/2)
        w = window_size
        for _ in range(3):
            w = w // 2
        flat_dim = c3 * w * w
        self.fc1 = nn.Linear(flat_dim, hidden)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, num_foreground_classes + 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.drop(x)
        return self.fc2(x)


class _PatchCropDataset(Dataset):
    def __init__(
        self,
        samples: List[DetectionSample],
        window_size: int,
        num_fg_classes: int,
        negatives_per_image: int,
        seed: int,
    ):
        self.window_size = window_size
        self.num_fg_classes = num_fg_classes
        self.items: List[Tuple[np.ndarray, int]] = []
        rng = np.random.default_rng(seed)
        bg_label = num_fg_classes

        for s in samples:
            h, w, _ = s.image.shape
            wh = window_size
            if h < wh or w < wh:
                continue

            taken = np.zeros((h, w), dtype=bool)

            for b in s.boxes:
                cx = (b.x1 + b.x2) // 2
                cy = (b.y1 + b.y2) // 2
                half = wh // 2
                x1 = max(0, min(w - wh, cx - half))
                y1 = max(0, min(h - wh, cy - half))
                patch = s.image[y1 : y1 + wh, x1 : x1 + wh, :].copy()
                self.items.append((patch, b.class_id))
                taken[y1 : y1 + wh, x1 : x1 + wh] = True

            n_neg = 0
            attempts = 0
            while n_neg < negatives_per_image and attempts < negatives_per_image * 50:
                attempts += 1
                x1 = int(rng.integers(0, w - wh + 1))
                y1 = int(rng.integers(0, h - wh + 1))
                if taken[y1 : y1 + wh, x1 : x1 + wh].any():
                    continue
                patch = s.image[y1 : y1 + wh, x1 : x1 + wh, :].copy()
                self.items.append((patch, bg_label))
                n_neg += 1

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        patch, y = self.items[idx]
        x = torch.from_numpy(np.transpose(patch, (2, 0, 1))).float()
        return x, torch.tensor(y, dtype=torch.long)


@dataclass
class TrainResult:
    model: PatchCNN
    history: List[float]


def train_cnn_classifier(
    train_samples: List[DetectionSample],
    val_samples: List[DetectionSample],
    window_size: int,
    num_foreground_classes: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    device_str: str,
    seed: int,
    negatives_per_image: int = 6,
    *,
    channels: Tuple[int, ...] = (16, 32, 64),
    hidden: int = 128,
    dropout: float = 0.15,
) -> TrainResult:
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = _device_from_config(device_str)
    train_ds = _PatchCropDataset(
        train_samples, window_size, num_foreground_classes, negatives_per_image, seed
    )
    val_ds = _PatchCropDataset(
        val_samples, window_size, num_foreground_classes, max(2, negatives_per_image // 2), seed + 1
    )
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=False
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = PatchCNN(
        window_size=window_size,
        num_foreground_classes=num_foreground_classes,
        channels=channels,
        hidden=hidden,
        dropout=dropout,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    history: List[float] = []
    for epoch in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            opt.step()

        model.eval()
        vloss = 0.0
        vn = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                logits = model(xb)
                loss = F.cross_entropy(logits, yb)
                vloss += float(loss.item()) * xb.size(0)
                vn += xb.size(0)
        val_loss = vloss / max(vn, 1)
        history.append(val_loss)

    return TrainResult(model=model, history=history)


def save_checkpoint(
    model: PatchCNN,
    path: Path,
    window_size: int,
    num_foreground_classes: int,
    channels: Tuple[int, ...],
    hidden: int,
    dropout: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "window_size": window_size,
            "num_foreground_classes": num_foreground_classes,
            "channels": channels,
            "hidden": hidden,
            "dropout": dropout,
        },
        path,
    )


def load_model_from_checkpoint(path: Path, device: torch.device) -> PatchCNN:
    root = Path(__file__).resolve().parents[1] / "data" / "checkpoints"
    path = path.resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Choose a local model from data/checkpoints")
    max_bytes = 64 * 1024 * 1024
    if path.stat().st_size > max_bytes:
        raise ValueError("Checkpoint exceeds 64 MiB")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    limits = {"window_size": (8, 128), "num_foreground_classes": (1, 256), "hidden": (1, 1024)}
    if not isinstance(ckpt, dict) or set(ckpt) != {*limits, "channels", "dropout", "state_dict"}:
        raise ValueError("Unexpected checkpoint fields")
    for name, (low, high) in limits.items():
        if type(ckpt[name]) is not int or not low <= ckpt[name] <= high:
            raise ValueError(f"Invalid {name}")
    channels = ckpt["channels"]
    if (not isinstance(channels, (tuple, list)) or len(channels) != 3
            or any(type(n) is not int or not 1 <= n <= 256 for n in channels)):
        raise ValueError("Expected three channel sizes between 1 and 256")
    if type(ckpt["dropout"]) not in (float, int) or not 0 <= ckpt["dropout"] < 1:
        raise ValueError("Invalid dropout")
    state = ckpt.pop("state_dict")
    # Validate the architecture on the meta device before allocating model storage.
    with torch.device("meta"):
        expected = PatchCNN(**ckpt).state_dict()
    if not isinstance(state, dict) or state.keys() != expected.keys():
        raise ValueError("Unexpected state dictionary")
    total = 0
    for name, reference in expected.items():
        value = state[name]
        if (type(value) is not torch.Tensor or value.shape != reference.shape
                or value.dtype != reference.dtype or value.layout != torch.strided
                or value.device.type != "cpu" or not value.is_contiguous()):
            raise ValueError(f"Unexpected tensor for {name}")
        total += value.untyped_storage().nbytes()
        if total > max_bytes:
            raise ValueError("Model exceeds 64 MiB")
    m = PatchCNN(**ckpt)
    m.load_state_dict(state)
    m.to(device)
    m.eval()
    return m


@torch.no_grad()
def predict_patch_logits(
    model: PatchCNN, patch_hwc: np.ndarray, device: torch.device
) -> np.ndarray:
    x = torch.from_numpy(np.transpose(patch_hwc.astype(np.float32), (2, 0, 1))).unsqueeze(0)
    x = x.to(device)
    logits = model(x).squeeze(0)
    return logits.cpu().numpy().astype(np.float32)


@torch.no_grad()
def predict_patch_probs(
    model: PatchCNN, patch_hwc: np.ndarray, device: torch.device
) -> np.ndarray:
    logits = predict_patch_logits(model, patch_hwc, device)
    e = np.exp(logits - logits.max())
    return (e / e.sum()).astype(np.float32)
