# Extracted from CV-System develop @ 3e081db5bcb54145e73f9735f2a383ad37ccf1e2
"""Timestamp-aware BoT-SORT motion prediction for variable-rate camera streams.

The stock Ultralytics Kalman model assumes one nominal 25-FPS frame between
updates. This adapter preserves its 25-FPS calibration while scaling the
constant-velocity transition and process noise by the actual elapsed time.
"""
from __future__ import annotations

import time

import numpy as np
from ultralytics.trackers.bot_sort import BOTrack, BOTSORT
from ultralytics.trackers.utils.kalman_filter import KalmanFilterXYWH
from ultralytics.trackers.utils.stracks import parse_bboxes
from ultralytics.trackers.basetrack import TrackState


class TimeAwareKalmanFilterXYWH(KalmanFilterXYWH):
    """XYWH Kalman filter whose prediction step accepts per-track elapsed time."""

    def multi_predict_for_deltas(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        delta_frames: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        mean = np.asarray(mean, dtype=np.float64)
        covariance = np.asarray(covariance, dtype=np.float64)
        delta = np.asarray(delta_frames, dtype=np.float64).reshape(-1)
        if len(mean) == 0:
            return mean, covariance
        if len(delta) != len(mean):
            raise ValueError("One elapsed-time delta is required for every track")

        # One unit equals one frame at the model's original 25-FPS calibration.
        delta = np.maximum(delta, 1e-3)
        count = len(mean)
        motion = np.repeat(np.eye(8, dtype=np.float64)[None, :, :], count, axis=0)
        indices = np.arange(4)
        motion[:, indices, indices + 4] = delta[:, None]

        std_pos = np.column_stack((
            self._std_weight_position * mean[:, 2],
            self._std_weight_position * mean[:, 3],
            self._std_weight_position * mean[:, 2],
            self._std_weight_position * mean[:, 3],
        ))
        std_vel = np.column_stack((
            self._std_weight_velocity * mean[:, 2],
            self._std_weight_velocity * mean[:, 3],
            self._std_weight_velocity * mean[:, 2],
            self._std_weight_velocity * mean[:, 3],
        ))
        # At delta=1 this is exactly the stock Ultralytics process-noise diagonal.
        process_variance = np.square(np.column_stack((std_pos, std_vel)))
        process_variance *= delta[:, None]
        motion_covariance = np.zeros((count, 8, 8), dtype=np.float64)
        motion_covariance[:, np.arange(8), np.arange(8)] = process_variance

        predicted_mean = np.einsum("nij,nj->ni", motion, mean)
        predicted_covariance = (
            motion @ covariance @ np.transpose(motion, (0, 2, 1))
            + motion_covariance
        )
        return predicted_mean, predicted_covariance


class TimeAwareBOTrack(BOTrack):
    """BoT-SORT track using elapsed-time-aware batched Kalman prediction."""

    shared_kalman = TimeAwareKalmanFilterXYWH()

    @staticmethod
    def multi_predict(stracks: list["TimeAwareBOTrack"]) -> None:
        if not stracks:
            return
        means = np.asarray([track.mean for track in stracks], dtype=np.float64)
        covariances = np.asarray(
            [track.covariance for track in stracks], dtype=np.float64
        )
        deltas = np.asarray(
            [getattr(track, "_time_delta_frames", 1.0) for track in stracks],
            dtype=np.float64,
        )
        for index, track in enumerate(stracks):
            if track.state != TrackState.Tracked:
                means[index][6] = 0.0
                means[index][7] = 0.0

        means, covariances = TimeAwareBOTrack.shared_kalman.multi_predict_for_deltas(
            means, covariances, deltas
        )
        for track, mean, covariance in zip(stracks, means, covariances):
            track.mean = mean
            track.covariance = covariance


class TimeAwareBOTSORT(BOTSORT):
    """BoT-SORT adapter that predicts motion using actual per-camera timestamps."""

    track_class = TimeAwareBOTrack
    REFERENCE_FPS = 25.0

    def __init__(self, args):
        self._current_timestamp_s: float | None = None
        super().__init__(args)

    def update(
        self,
        results,
        img: np.ndarray | None = None,
        *,
        timestamp_s: float | None = None,
        **kwargs,
    ) -> np.ndarray:
        self._current_timestamp_s = (
            float(timestamp_s) if timestamp_s is not None else time.monotonic()
        )
        output = super().update(results, img, **kwargs)
        # Also refresh unconfirmed tracks: they can be matched without entering the
        # confirmed/lost prediction pool on this update.
        for track in list(self.tracked_stracks) + list(self.lost_stracks):
            track._last_prediction_timestamp_s = self._current_timestamp_s
            track._time_delta_frames = 1.0
        return output

    def get_kalmanfilter(self) -> TimeAwareKalmanFilterXYWH:
        return TimeAwareKalmanFilterXYWH()

    def init_track(self, results, img: np.ndarray | None = None) -> list[TimeAwareBOTrack]:
        if len(results) == 0:
            return []
        bboxes = parse_bboxes(results)
        if self.args.with_reid and self.encoder is not None and img is not None:
            features = self.encoder(img, bboxes)
            return [
                TimeAwareBOTrack(xywh, score, cls, feature)
                for xywh, score, cls, feature in zip(
                    bboxes, results.conf, results.cls, features
                )
            ]
        return [
            TimeAwareBOTrack(xywh, score, cls)
            for xywh, score, cls in zip(bboxes, results.conf, results.cls)
        ]

    def multi_predict(self, tracks: list[TimeAwareBOTrack]) -> None:
        if not tracks:
            return
        now_s = self._current_timestamp_s
        if now_s is None:
            now_s = time.monotonic()

        for track in tracks:
            previous_s = getattr(track, "_last_prediction_timestamp_s", None)
            if previous_s is None or float(now_s) <= float(previous_s):
                delta_frames = 1.0
            else:
                delta_frames = (
                    float(now_s) - float(previous_s)
                ) * self.REFERENCE_FPS
            track._time_delta_frames = max(1e-3, float(delta_frames))

        TimeAwareBOTrack.multi_predict(tracks)
        for track in tracks:
            track._last_prediction_timestamp_s = float(now_s)

    def reset(self) -> None:
        super().reset()
        self._current_timestamp_s = None
