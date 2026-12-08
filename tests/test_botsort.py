# Extracted from CV-System develop @ 3e081db5bcb54145e73f9735f2a383ad37ccf1e2
import numpy as np

from yolo_park.tracking.botsort import unpack_botsort_output


def test_unpack_botsort_output_handles_none_and_empty_input():
    for value in (None, [], np.empty((0, 8), dtype=np.float32)):
        boxes, ids, tracks = unpack_botsort_output(value)
        assert boxes.shape == (0, 4)
        assert boxes.dtype == np.float32
        assert ids.shape == (0,)
        assert ids.dtype == int
        assert tracks == []


def test_unpack_botsort_output_extracts_boxes_ids_and_track_tuples():
    tracked = np.array(
        [
            [1.25, 2.5, 11.75, 22.0, 7, 0.9, 2, 0],
            [3.0, 4.0, 13.0, 24.0, 12, 0.8, 2, 0],
        ],
        dtype=np.float64,
    )

    boxes, ids, tracks = unpack_botsort_output(tracked)

    assert boxes.dtype == np.float32
    np.testing.assert_allclose(boxes, tracked[:, :4])
    np.testing.assert_array_equal(ids, [7, 12])
    assert tracks == [
        (7, [1.25, 2.5, 11.75, 22.0]),
        (12, [3.0, 4.0, 13.0, 24.0]),
    ]
