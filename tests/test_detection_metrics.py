"""Metrics worked out by hand, and detectors on an image with one known object."""
import json

import numpy as np
import pytest
import torch

import experiments.run_all as run_all
from dataset.synthetic import BBox
from detection.pipeline import run_detector_baseline_ncc, run_detector_baseline_ssd, run_detector_cnn
from detection.types import Detection
from evaluation.detection_metrics import evaluate_detections
from evaluation.iou import iou_xyxy
from models.baselines import BaselineTemplates


def hit(box, score, class_id=None):
    return Detection(box.x1, box.y1, box.x2, box.y2, score, box.class_id if class_id is None else class_id)


A, B, C = BBox(0, 0, 10, 10, 0), BBox(50, 50, 60, 60, 0), BBox(20, 20, 30, 30, 1)
AWAY = BBox(80, 80, 90, 90, 0)


def test_known_boxes_give_exact_metrics():
    # Class 0: hit (.9), miss (.8), hit (.7) of 2 objects. AP = .5 * 1 + .5 * 2/3.
    # Class 1: one hit of one object. AP = 1.
    m = evaluate_detections([[A, C], [B]], [[hit(A, 0.9), hit(AWAY, 0.8), hit(C, 0.6)], [hit(B, 0.7)]], 2, 0.5)
    assert m.ap_per_class == pytest.approx({0: 5 / 6, 1: 1.0})
    assert m.map_score == pytest.approx(11 / 12)
    assert (m.precision, m.recall, m.f1) == pytest.approx((3 / 4, 1, 6 / 7))
    assert vars(m.counts_per_class[0]) == {"tp": 2, "fp": 1, "fn": 0}


def test_overlap_threshold_duplicates_and_class_are_enforced():
    half = Detection(0, 0, 10, 5, 0.9, 0)  # IoU with A is 0.5.
    assert evaluate_detections([[A]], [[half]], 1, 0.49).recall == 1
    assert evaluate_detections([[A]], [[half]], 1, 0.51).recall == 0
    twice = evaluate_detections([[A]], [[hit(A, 0.9), hit(A, 0.8)]], 1, 0.5)
    assert vars(twice.counts_per_class[0]) == {"tp": 1, "fp": 1, "fn": 0}
    wrong = evaluate_detections([[A]], [[hit(A, 0.9, class_id=1)]], 2, 0.5)
    assert (wrong.precision, wrong.recall, wrong.map_score) == (0, 0, 0)


def test_no_predictions_and_no_objects():
    m = evaluate_detections([[A, C], [B]], [[], []], 2, 0.5)
    assert (m.precision, m.recall, m.f1, m.map_score) == (0, 0, 0, 0)
    assert sum(c.fn for c in m.counts_per_class.values()) == 3
    m = evaluate_detections([[]], [[hit(A, 0.9)]], 1, 0.5)
    assert (m.precision, m.map_score, m.counts_per_class[0].fp) == (0, 0, 1)


def test_class_without_objects_does_not_lower_map():
    assert evaluate_detections([[A]], [[hit(A, 0.9)]], 3, 0.5).map_score == pytest.approx(1)


WINDOW = 16
TARGET = BBox(24, 32, 40, 48, 1)
SETTINGS = dict(window_size=WINDOW, stride=4, nms_iou_threshold=0.35, top_k_per_class=8, max_total_detections=8)


def scene():
    """A plain image with one patterned object, and templates for two different patterns."""
    stripes = np.zeros((WINDOW, WINDOW, 3), np.float32)
    stripes[::4] = stripes[1::4] = 1
    image = np.full((64, 64, 3), 0.5, np.float32)
    image[TARGET.y1:TARGET.y2, TARGET.x1:TARGET.x2] = stripes
    chw = stripes.transpose(2, 0, 1)
    return image, BaselineTemplates({0: chw.transpose(0, 2, 1).copy(), 1: chw}, WINDOW, np.full(3, 0.5, np.float32))


@pytest.mark.parametrize("detect", [run_detector_baseline_ssd, run_detector_baseline_ncc])
def test_baselines_find_the_known_object(detect):
    image, templates = scene()
    best = detect(image, templates, score_threshold=0.9, **SETTINGS)[0]
    assert (best.x1, best.y1, best.x2, best.y2, best.class_id) == (24, 32, 40, 48, 1)


@pytest.mark.parametrize("detect", [run_detector_baseline_ssd, run_detector_baseline_ncc])
def test_baselines_reject_empty_background(detect):
    _, templates = scene()
    noise = np.random.default_rng(0).normal(0.5, 0.04, (64, 64, 3)).astype(np.float32)
    assert detect(noise, templates, score_threshold=0.4, **SETTINGS) == []


def test_ncc_ignores_color(detect=run_detector_baseline_ncc):
    image, templates = scene()
    inverted = 1 - image  # Dark stripes on the same background.
    inverted[..., 1:] = 0.5  # Two channels show nothing.
    best = detect(inverted, templates, score_threshold=0.9, **SETTINGS)[0]
    assert (best.x1, best.y1, best.class_id) == (24, 32, 1)


def test_threshold_after_nms_equals_a_new_run():
    ds = run_all.generate_split("val", 3, 5, 96, 3, 1, 2, 0.04, 0.92)
    cfg = run_all.load_config(run_all.ROOT / "configs/fast.yaml")
    templates = BaselineTemplates.from_training_data(list(ds.samples), 28, np.random.default_rng(0))
    loose = run_all._predict_dataset_baseline(ds, templates, cfg, "ncc", 0.4)
    assert run_all._at_threshold(loose, 0.7) == run_all._predict_dataset_baseline(ds, templates, cfg, "ncc", 0.7)


def test_summary_names_the_real_winner(capsys):
    row = {"precision": 0.5, "recall": 0.5}
    results = {"baseline_ssd": {**row, "f1": 0.2, "mAP": 0.9}, "baseline_ncc": {**row, "f1": 0.8, "mAP": 0.3},
               "cnn": {**row, "f1": 0.1, "mAP": 0.1}}
    run_all._print_metrics_summary(results)
    out = capsys.readouterr().out
    assert "Best mAP: SSD" in out and "Best F1: NCC" in out


class PatternModel(torch.nn.Module):
    """Stands in for the CNN: class 1 for the striped window, background for the rest."""

    def forward(self, x):
        close = ((x - torch.from_numpy(scene()[1].templates[1])).abs().mean((1, 2, 3)) < 0.05).float() * 20
        return torch.stack([torch.zeros_like(close), close, torch.full_like(close, 10)], dim=1)


def test_cnn_path_finds_only_the_known_object():
    args = dict(model=PatternModel(), device=torch.device("cpu"), num_foreground_classes=2, score_threshold=0.5)
    (found,) = run_detector_cnn(scene()[0], **args, **SETTINGS)
    assert found.class_id == 1 and iou_xyxy([found.x1, found.y1, found.x2, found.y2], [24, 32, 40, 48]) > 0.999
    m = evaluate_detections([[TARGET]], [[found]], 2, 0.5)
    assert (m.precision, m.recall, m.map_score) == pytest.approx((1, 1, 1))
    assert run_detector_cnn(np.full((64, 64, 3), 0.5, np.float32), **args, **SETTINGS) == []


def test_experiment_scores_each_setting_once(tmp_path, monkeypatch):
    seen = []
    predict = run_all._predict_dataset_cnn

    def counted(ds, model, device, cfg):
        seen.append((cfg["detection"]["stride"], cfg["detection"]["score_threshold"]))
        return predict(ds, model, device, cfg)

    config = run_all.load_config(run_all.ROOT / "configs/fast.yaml")
    config["dataset"] |= {"train_samples": 12, "val_samples": 4, "test_samples": 4}
    config["model"]["train"]["epochs"] = 1
    config["paths"] = {"checkpoint": "unused.pt", "metrics_json": str(tmp_path / "metrics.json")}
    saved = {}
    monkeypatch.setattr(run_all, "save_checkpoint", lambda model, *_, **__: saved.update(model=model))
    monkeypatch.setattr(run_all, "load_model_from_checkpoint", lambda *_: saved["model"])
    monkeypatch.setattr(run_all, "_predict_dataset_cnn", counted)
    monkeypatch.setattr(run_all, "load_config", lambda _: config)
    run_all.main()
    # Default (4, .45), thresholds .35 and .55 at stride 4, then stride 8. Stride 4 is reused.
    assert sorted(seen) == [(4, 0.35), (4, 0.45), (4, 0.55), (8, 0.45)]
    results = json.loads((tmp_path / "metrics.json").read_text())
    assert results["cnn_stride_sweep"]["4"]["mAP"] == results["cnn"]["mAP"]
