# Extracted from CV-System develop @ 3e081db5bcb54145e73f9735f2a383ad37ccf1e2
import numpy as np
import pytest

from yolo_park.tracking.detections import (
    bbox_to_output_coordinates,
    build_detection_results,
)


def test_bbox_to_output_coordinates_scales_and_clips():
    assert bbox_to_output_coordinates(
        (-10, 5, 110, 55), (50, 100), 200, 100
    ) == [0.0, 10.0, 200.0, 100.0]


def test_bbox_to_output_coordinates_rejects_invalid_source_shape():
    with pytest.raises(ValueError, match="Invalid source frame shape"):
        bbox_to_output_coordinates((1, 1, 2, 2), (0, 10), 200, 100)


def test_bbox_to_output_coordinates_rejects_non_finite_coordinates():
    with pytest.raises(ValueError, match="Non-finite tracker bbox"):
        bbox_to_output_coordinates((1, 1, float("nan"), 2), (10, 10), 20, 20)


def test_bbox_to_output_coordinates_rejects_boxes_outside_frame():
    with pytest.raises(ValueError, match="no visible image intersection"):
        bbox_to_output_coordinates((20, 20, 30, 30), (10, 10), 20, 20)


def test_build_detection_results_preserves_native_and_output_boxes():
    records = build_detection_results(
        np.array([[10, 5, 30, 25, 0.9, 1]], dtype=np.float32),
        {1: "car"}, 4, 12.5, 7, (50, 100), 200, 100,
    )

    assert records == [{
        "camera_id": 4,
        "timestamp": 12.5,
        "frame_number": 7,
        "bbox_xyxy": [20.0, 10.0, 60.0, 50.0],
        "bbox_processing_xyxy": [10.0, 5.0, 30.0, 25.0],
        "class_id": 1,
        "class_name": "car",
        "confidence": pytest.approx(0.9),
    }]


def test_build_detection_results_supports_sequence_names_and_fallback():
    rows = np.array([
        [0, 0, 10, 10, 0.8, 0],
        [10, 10, 20, 20, 0.7, 3],
    ])
    records = build_detection_results(rows, ["car"], 1, 2, 3, (20, 20), 20, 20)
    assert [item["class_name"] for item in records] == ["car", "3"]


def test_build_detection_results_skips_short_rows_and_empty_input():
    assert build_detection_results([], {}, 1, 2, 3, (20, 20), 20, 20) == []
    records = build_detection_results(
        np.array([[1, 2, 3, 4, 0.5]]), {}, 1, 2, 3, (20, 20), 20, 20
    )
    assert records == []
