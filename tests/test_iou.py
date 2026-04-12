import numpy as np

from evaluation.iou import iou_xyxy


def test_iou_identical():
    a = np.array([0.0, 0.0, 10.0, 10.0], dtype=np.float32)
    assert abs(iou_xyxy(a, a) - 1.0) < 1e-6


def test_iou_disjoint():
    a = np.array([0.0, 0.0, 10.0, 10.0], dtype=np.float32)
    b = np.array([20.0, 20.0, 30.0, 30.0], dtype=np.float32)
    assert iou_xyxy(a, b) < 1e-6


def test_iou_half_overlap():
    a = np.array([0.0, 0.0, 10.0, 10.0], dtype=np.float32)
    b = np.array([5.0, 0.0, 15.0, 10.0], dtype=np.float32)
    inter = 5.0 * 10.0
    union = 100.0 + 100.0 - inter
    expected = inter / union
    assert abs(iou_xyxy(a, b) - expected) < 1e-5
