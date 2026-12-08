# Extracted from CV-System develop @ 3e081db5bcb54145e73f9735f2a383ad37ccf1e2
from yolo_park.tracking.geometry import bbox_iou


def test_bbox_iou_for_identical_boxes():
    assert bbox_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0


def test_bbox_iou_for_disjoint_boxes():
    assert bbox_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_bbox_iou_for_partial_overlap():
    assert bbox_iou((0, 0, 10, 10), (5, 5, 15, 15)) == 25 / 175


def test_bbox_iou_for_zero_area_union():
    assert bbox_iou((1, 1, 1, 1), (1, 1, 1, 1)) == 0.0
