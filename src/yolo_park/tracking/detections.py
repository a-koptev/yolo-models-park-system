# Extracted from CV-System develop @ 3e081db5bcb54145e73f9735f2a383ad37ccf1e2
"""Detection record construction and coordinate conversion helpers."""

from __future__ import annotations

import math

import numpy as np


def bbox_to_output_coordinates(bbox, frame_shape, output_width, output_height):
    """Scale native-source xyxy coordinates into the stable output-image space."""
    frame_height, frame_width = map(int, frame_shape)
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError(f"Invalid source frame shape: {frame_shape!r}")
    sx = output_width / float(frame_width)
    sy = output_height / float(frame_height)
    x1, y1, x2, y2 = map(float, bbox)
    if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
        raise ValueError("Non-finite tracker bbox")
    # Kalman predictions may exceed the image by fractions of a pixel or
    # legitimately straddle its border. Publish their visible intersection.
    x1, x2 = max(0.0, min(frame_width, x1)), max(0.0, min(frame_width, x2))
    y1, y2 = max(0.0, min(frame_height, y1)), max(0.0, min(frame_height, y2))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Tracker bbox has no visible image intersection")
    return [x1 * sx, y1 * sy, x2 * sx, y2 * sy]


def build_detection_results(
    detections, names, camera_id, timestamp, frame_number, frame_shape,
    output_width, output_height,
):
    """Build YOLO records with both output-space and native-source boxes.

    Ultralytics rows are [x1, y1, x2, y2, confidence, class_id].
    """
    array = np.asarray(detections)
    if array.size == 0:
        return []

    records = []
    for row in array.reshape(-1, array.shape[-1]):
        if row.size < 6:
            continue
        class_id = int(row[5])
        if isinstance(names, dict):
            class_name = names.get(class_id, str(class_id))
        elif isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
            class_name = names[class_id]
        else:
            class_name = str(class_id)
        bbox_processing = [float(value) for value in row[:4]]
        records.append({
            "camera_id": int(camera_id),
            "timestamp": float(timestamp),
            "frame_number": int(frame_number),
            "bbox_xyxy": bbox_to_output_coordinates(
                bbox_processing, frame_shape, output_width, output_height
            ),
            "bbox_processing_xyxy": bbox_processing,
            "class_id": class_id,
            "class_name": str(class_name),
            "confidence": float(row[4]),
        })
    return records
