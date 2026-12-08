# Extracted from CV-System develop @ 3e081db5bcb54145e73f9735f2a383ad37ccf1e2
import numpy as np
from types import SimpleNamespace

from ultralytics.trackers.basetrack import TrackState
from ultralytics.trackers.utils.kalman_filter import KalmanFilterXYWH

from yolo_park.tracking.TimeAwareBoTSORT import (
    TimeAwareBOTSORT,
    TimeAwareKalmanFilterXYWH,
)


def test_one_nominal_frame_matches_stock_ultralytics_prediction():
    mean = np.array([[100.0, 80.0, 40.0, 20.0, 10.0, -2.0, 0.0, 0.0]])
    covariance = np.eye(8, dtype=np.float64)[None, :, :]

    expected_mean, expected_covariance = KalmanFilterXYWH().multi_predict(
        mean.copy(), covariance.copy()
    )
    actual_mean, actual_covariance = TimeAwareKalmanFilterXYWH().multi_predict_for_deltas(
        mean.copy(), covariance.copy(), np.array([1.0])
    )

    np.testing.assert_allclose(actual_mean, expected_mean, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(
        actual_covariance, expected_covariance, rtol=1e-10, atol=1e-10
    )


def test_prediction_displacement_scales_with_elapsed_time():
    mean = np.array([[100.0, 80.0, 40.0, 20.0, 10.0, -2.0, 0.0, 0.0]])
    covariance = np.eye(8, dtype=np.float64)[None, :, :]

    predicted_mean, _ = TimeAwareKalmanFilterXYWH().multi_predict_for_deltas(
        mean, covariance, np.array([2.5])
    )

    assert predicted_mean[0, 0] == 125.0
    assert predicted_mean[0, 1] == 75.0


def test_tracker_uses_elapsed_seconds_for_each_track_prediction():
    track = SimpleNamespace(
        mean=np.array([100.0, 80.0, 40.0, 20.0, 10.0, -2.0, 0.0, 0.0]),
        covariance=np.eye(8, dtype=np.float64),
        state=TrackState.Tracked,
        _last_prediction_timestamp_s=10.0,
    )
    tracker = SimpleNamespace(_current_timestamp_s=10.1)

    TimeAwareBOTSORT.multi_predict(tracker, [track])

    assert track.mean[0] == 125.0
    assert track.mean[1] == 75.0
    assert track._last_prediction_timestamp_s == 10.1
