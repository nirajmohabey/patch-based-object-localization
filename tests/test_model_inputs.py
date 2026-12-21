from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
import torch
from PIL import Image

from detection.sliding_window import collect_detections_cnn_batched, slide_windows
from models.cnn_patch_classifier import PatchCNN, load_model_from_checkpoint, save_checkpoint
from src.cli import _load_image_rgb


def test_checkpoint_round_trip_and_schema():
    directory = Path(__file__).resolve().parents[1] / "data" / "checkpoints"
    directory.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=directory) as tmp:
        path = Path(tmp) / "fixture.pt"
        model = PatchCNN(16, 2)
        save_checkpoint(model, path, 16, 2, (16, 32, 64), 128, 0.15)
        loaded = load_model_from_checkpoint(path, torch.device("cpu"))
        assert not loaded.training
        torch.testing.assert_close(model.state_dict(), loaded.state_dict())
        save_checkpoint(model, path, 16, 3, (16, 32, 64), 128, 0.15)
        with pytest.raises(ValueError, match="tensor"):
            load_model_from_checkpoint(path, torch.device("cpu"))


def test_batches_preserve_window_order():
    image = np.zeros((20, 20, 3), dtype=np.float32)
    model = PatchCNN(16, 2)
    results = collect_detections_cnn_batched(image, model, torch.device("cpu"), 16, 4, 0, 2, 3)
    assert [(row.x1, row.y1) for row in results] == [(0, 0), (4, 0), (0, 4), (4, 4)]
    with pytest.raises(ValueError, match="windows"):
        next(slide_windows(np.zeros((340, 340, 3)), 16, 1))


def test_image_dimensions_checked_before_conversion(tmp_path):
    image = tmp_path / "test.png"
    Image.new("L", (4097, 1)).save(image)
    with pytest.raises(ValueError, match="Resize"):
        _load_image_rgb(image)
