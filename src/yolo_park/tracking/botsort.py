# Extracted from CV-System develop @ 3e081db5bcb54145e73f9735f2a383ad37ccf1e2
"""Adapters for normalizing standalone BoT-SORT tracker output."""

from __future__ import annotations

import numpy as np


def unpack_botsort_output(tracked_objects):
    """Convert standalone BoT-SORT Nx8 output into boxes, IDs, and track tuples."""
    if tracked_objects is None or len(tracked_objects) == 0:
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=int), []
    tracked_objects = np.asarray(tracked_objects)
    boxes = tracked_objects[:, :4].astype(np.float32, copy=False)
    ids = tracked_objects[:, 4].astype(int, copy=False)
    tracks = [(int(track_id), box.tolist()) for track_id, box in zip(ids, boxes)]
    return boxes, ids, tracks
