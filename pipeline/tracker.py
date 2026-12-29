"""
ByteTrack multi-object tracker wrapper.

ByteTrack is chosen over DeepSORT because:
- It works on detection confidence rather than requiring appearance features
- Better recall on occluded/low-confidence frames (uses "low-confidence" detections
  for matching rather than discarding them)
- Simpler dependency stack
- State-of-the-art on MOT benchmarks with low latency

Each tracked object gets a persistent track_id that forms the basis of visitor_id.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from pipeline.detect import Detection


@dataclass
class Track:
    """A tracked person with persistent identity across frames."""
    track_id: int
    detections: list[Detection] = field(default_factory=list)
    is_confirmed: bool = False
    frames_since_update: int = 0
    # Kalman state: [cx, cy, aspect_ratio, height, vcx, vcy, va, vh]
    mean: Optional[np.ndarray] = None
    covariance: Optional[np.ndarray] = None

    @property
    def last_detection(self) -> Optional[Detection]:
        return self.detections[-1] if self.detections else None

    @property
    def age(self) -> int:
        return len(self.detections)


# ---------------------------------------------------------------------------
# Lightweight ByteTrack implementation
# ---------------------------------------------------------------------------
# Full production ByteTrack would use the official yolov8 integration.
# This implementation covers the core algorithm for educational clarity
# while the run.sh pipeline uses ultralytics' built-in tracker.

class KalmanBoxTracker:
    """
    Kalman filter for bounding box tracking.
    State: [cx, cy, s, r, dcx, dcy, ds]
    where s=scale (area), r=aspect ratio
    """

    count = 0

    def __init__(self, det: Detection) -> None:
        from filterpy.kalman import KalmanFilter

        self.kf = KalmanFilter(dim_x=7, dim_z=4)
        # Constant velocity model
        self.kf.F = np.array([
            [1, 0, 0, 0, 1, 0, 0],
            [0, 1, 0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 0, 1],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 1],
        ], dtype=float)
        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0],
        ], dtype=float)
        self.kf.R[2:, 2:] *= 10.0
        self.kf.P[4:, 4:] *= 1000.0
        self.kf.P *= 10.0
        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01
        self.kf.x[:4] = self._det_to_z(det)

        KalmanBoxTracker.count += 1
        self.track_id = KalmanBoxTracker.count
        self.hits = 0
        self.hit_streak = 0
        self.age = 0
        self.time_since_update = 0
        self.history: list[Detection] = [det]
        self.confidence = det.confidence

    @staticmethod
    def _det_to_z(det: Detection) -> np.ndarray:
        w = det.x2 - det.x1
        h = det.y2 - det.y1
        cx = det.x1 + w / 2
        cy = det.y1 + h / 2
        s = w * h
        r = w / float(h) if h > 0 else 1.0
        return np.array([[cx], [cy], [s], [r]], dtype=float)

    def _state_to_box(self) -> tuple[float, float, float, float]:
        cx, cy, s, r = (
            self.kf.x[0, 0], self.kf.x[1, 0],
            self.kf.x[2, 0], self.kf.x[3, 0],
        )
        w = np.sqrt(abs(s * r))
        h = abs(s) / (w + 1e-6)
        return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2

    def predict(self) -> tuple[float, float, float, float]:
        if self.kf.x[6, 0] + self.kf.x[2, 0] <= 0:
            self.kf.x[6, 0] *= 0.0
        self.kf.predict()
        self.age += 1
        self.time_since_update += 1
        return self._state_to_box()

    def update(self, det: Detection) -> None:
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1
        self.kf.update(self._det_to_z(det))
        self.history.append(det)
        self.confidence = det.confidence


def _iou(box1: tuple, box2: tuple) -> float:
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter + 1e-6
    return inter / union


class ByteTracker:
    """
    Simplified ByteTrack implementation.

    Two-stage matching:
    1. High-confidence detections → IoU match against active tracks
    2. Low-confidence detections → IoU match against unmatched tracks

    This ensures partial occlusions (which lower confidence) still maintain
    track continuity rather than creating new tracks.
    """

    def __init__(
        self,
        max_age: int = 30,
        min_hits: int = 3,
        iou_threshold: float = 0.3,
        high_conf_threshold: float = 0.6,
    ) -> None:
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.high_conf_threshold = high_conf_threshold
        self.trackers: list[KalmanBoxTracker] = []
        self.frame_count = 0

    def update(self, detections: list[Detection]) -> list[tuple[int, Detection]]:
        """
        Update tracker with new detections.
        Returns list of (track_id, detection) for confirmed tracks.
        """
        self.frame_count += 1

        # Predict existing trackers, filtering out any that diverge to NaN
        valid_trackers: list[KalmanBoxTracker] = []
        predicted_boxes: list[tuple[float, float, float, float]] = []
        for t in self.trackers:
            box = t.predict()
            if not np.any(np.isnan(box)):
                valid_trackers.append(t)
                predicted_boxes.append(box)
        self.trackers = valid_trackers

        high_dets = [d for d in detections if d.confidence >= self.high_conf_threshold]
        low_dets = [d for d in detections if d.confidence < self.high_conf_threshold]

        unmatched_trackers = list(range(len(self.trackers)))
        matched_tracker_ids: set[int] = set()

        # Stage 1: Match high-conf detections to trackers
        for det in high_dets:
            best_iou = self.iou_threshold
            best_idx = -1
            for tidx in unmatched_trackers:
                pbox = predicted_boxes[tidx]
                iou_val = _iou(
                    (det.x1, det.y1, det.x2, det.y2),
                    pbox,
                )
                if iou_val > best_iou:
                    best_iou = iou_val
                    best_idx = tidx
            if best_idx >= 0:
                self.trackers[best_idx].update(det)
                matched_tracker_ids.add(best_idx)
                unmatched_trackers.remove(best_idx)
            else:
                # New track
                self.trackers.append(KalmanBoxTracker(det))

        # Stage 2: Match low-conf detections to remaining trackers
        remaining = [i for i in unmatched_trackers]
        for det in low_dets:
            best_iou = self.iou_threshold * 0.5  # lower bar for low-conf
            best_idx = -1
            for tidx in remaining:
                pbox = predicted_boxes[tidx]
                iou_val = _iou(
                    (det.x1, det.y1, det.x2, det.y2),
                    pbox,
                )
                if iou_val > best_iou:
                    best_iou = iou_val
                    best_idx = tidx
            if best_idx >= 0:
                self.trackers[best_idx].update(det)
                remaining.remove(best_idx)

        # Remove dead tracks
        active: list[KalmanBoxTracker] = []
        for t in self.trackers:
            if t.time_since_update <= self.max_age:
                active.append(t)
        self.trackers = active

        # Return confirmed tracks
        results: list[tuple[int, Detection]] = []
        for t in self.trackers:
            if t.hits >= self.min_hits and t.time_since_update == 0:
                det = t.history[-1]
                results.append((t.track_id, det))

        return results
