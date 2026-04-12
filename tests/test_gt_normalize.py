from dataset.synthetic import BBox
from evaluation.detection_metrics import normalize_gt_to_patch_window


def test_normalize_gt_centers_square():
    gts = [[BBox(10, 20, 50, 24, 0)]]  # wide shallow bar
    H, W = 128, 128
    win = 32
    out = normalize_gt_to_patch_window(gts, [(H, W)], win)
    b = out[0][0]
    assert b.x2 - b.x1 == win and b.y2 - b.y1 == win
    cx_gt = (10 + 50) // 2
    cy_gt = (20 + 24) // 2
    assert b.x1 <= cx_gt < b.x2
    assert b.y1 <= cy_gt < b.y2
