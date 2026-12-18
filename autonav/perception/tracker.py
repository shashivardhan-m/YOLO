"""ByteTrack-style multi-object tracker with Kalman smoothing and per-session isolation."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from autonav.perception.detector import Detection


def _bbox_iou_matrix(
    boxes_a: Sequence[tuple[int, int, int, int]],
    boxes_b: Sequence[tuple[int, int, int, int]],
) -> np.ndarray:
    """Compute pairwise IoU matrix of shape (len(boxes_a), len(boxes_b))."""
    if not boxes_a or not boxes_b:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)

    a = np.asarray(boxes_a, dtype=np.float64)[:, None, :]  # (N, 1, 4)
    b = np.asarray(boxes_b, dtype=np.float64)[None, :, :]  # (1, M, 4)

    ix1 = np.maximum(a[..., 0], b[..., 0])
    iy1 = np.maximum(a[..., 1], b[..., 1])
    ix2 = np.minimum(a[..., 2], b[..., 2])
    iy2 = np.minimum(a[..., 3], b[..., 3])

    inter_w = np.maximum(0.0, ix2 - ix1)
    inter_h = np.maximum(0.0, iy2 - iy1)
    inter = inter_w * inter_h

    area_a = np.maximum(0.0, a[..., 2] - a[..., 0]) * np.maximum(
        0.0, a[..., 3] - a[..., 1]
    )
    area_b = np.maximum(0.0, b[..., 2] - b[..., 0]) * np.maximum(
        0.0, b[..., 3] - b[..., 1]
    )
    union = np.maximum(1e-9, area_a + area_b - inter)
    return inter / union


class _KalmanBoxFilter:
    """Lightweight 8-state constant-velocity bounding box Kalman filter."""

    def __init__(self, bbox: tuple[int, int, int, int]) -> None:
        cx, cy, w, h = self._to_cxcywh(bbox)
        self.x = np.array([cx, cy, w, h, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.F = np.eye(8, dtype=np.float64)
        for i in range(4):
            self.F[i, i + 4] = 1.0
        self.H = np.zeros((4, 8), dtype=np.float64)
        for i in range(4):
            self.H[i, i] = 1.0
        self.P = np.diag([10.0, 10.0, 10.0, 10.0, 100.0, 100.0, 50.0, 50.0])
        self.Q = np.diag([1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.25, 0.25])
        self.R = np.diag([4.0, 4.0, 6.0, 6.0])

    @staticmethod
    def _to_cxcywh(bbox: tuple[int, int, int, int]) -> tuple[float, float, float, float]:
        x1, y1, x2, y2 = bbox
        w = max(1.0, float(x2 - x1))
        h = max(1.0, float(y2 - y1))
        return x1 + w / 2.0, y1 + h / 2.0, w, h

    def predict(self) -> tuple[int, int, int, int]:
        self.x = self.F @ self.x
        self.x[2] = max(1.0, self.x[2])
        self.x[3] = max(1.0, self.x[3])
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.bbox

    def update(self, bbox: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        z = np.array(self._to_cxcywh(bbox), dtype=np.float64)
        y = z - (self.H @ self.x)
        s = self.H @ self.P @ self.H.T + self.R
        k = self.P @ self.H.T @ np.linalg.inv(s)
        self.x = self.x + k @ y
        self.x[2] = max(1.0, self.x[2])
        self.x[3] = max(1.0, self.x[3])
        self.P = (np.eye(8) - k @ self.H) @ self.P
        return self.bbox

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        cx, cy, w, h = self.x[:4]
        return (
            int(round(cx - w / 2.0)),
            int(round(cy - h / 2.0)),
            int(round(cx + w / 2.0)),
            int(round(cy + h / 2.0)),
        )


@dataclass
class TrackState:
    """State of a single tracked road object across frames."""

    track_id: int
    class_id: int
    label: str
    bbox: tuple[int, int, int, int]
    confidence: float
    kf: _KalmanBoxFilter
    hits: int = 1
    age: int = 1
    time_since_update: int = 0
    confirmed: bool = False
    history: deque[tuple[int, int]] = field(default_factory=lambda: deque(maxlen=32))

    def center(self) -> tuple[int, int]:
        x1, y1, x2, y2 = self.bbox
        return (x1 + x2) // 2, (y1 + y2) // 2


class ByteTracker:
    """Per-session ByteTrack multi-object tracker with two-stage association."""

    def __init__(
        self,
        *,
        high_thresh: float = 0.45,
        low_thresh: float = 0.15,
        match_thresh: float = 0.30,
        max_age: int = 20,
        min_hits: int = 2,
    ) -> None:
        self.high_thresh = float(high_thresh)
        self.low_thresh = float(low_thresh)
        self.match_thresh = float(match_thresh)
        self.max_age = int(max_age)
        self.min_hits = int(min_hits)
        self._next_id = 1
        self._tracks: list[TrackState] = []

    @property
    def active_tracks(self) -> list[TrackState]:
        """Return currently confirmed non-expired tracks."""
        return [t for t in self._tracks if t.confirmed and t.time_since_update == 0]

    @property
    def all_tracks(self) -> list[TrackState]:
        """Return all tracked objects including temporarily occluded tracks."""
        return list(self._tracks)

    def reset(self) -> None:
        """Reset all track state for a clean session start."""
        self._tracks.clear()
        self._next_id = 1

    def _associate(
        self,
        tracks: list[TrackState],
        detections: list[Detection],
        iou_threshold: float,
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        if not tracks or not detections:
            return [], list(range(len(tracks))), list(range(len(detections)))

        track_boxes = [t.bbox for t in tracks]
        det_boxes = [d.bbox for d in detections]
        iou = _bbox_iou_matrix(track_boxes, det_boxes)

        # Enforce same-class matching preference
        for ti, trk in enumerate(tracks):
            for di, det in enumerate(detections):
                if trk.class_id != det.class_id:
                    iou[ti, di] = 0.0

        cost = 1.0 - iou
        row_ind, col_ind = linear_sum_assignment(cost)

        matched: list[tuple[int, int]] = []
        unmatched_tracks = set(range(len(tracks)))
        unmatched_dets = set(range(len(detections)))

        for r, c in zip(row_ind, col_ind, strict=True):
            if iou[r, c] >= iou_threshold:
                matched.append((int(r), int(c)))
                unmatched_tracks.discard(int(r))
                unmatched_dets.discard(int(c))

        return matched, sorted(unmatched_tracks), sorted(unmatched_dets)

    def update(self, detections: Sequence[Detection]) -> list[Detection]:
        """Associate detections across frames and return track-ID enriched Detections."""
        for trk in self._tracks:
            trk.age += 1
            trk.time_since_update += 1
            trk.bbox = trk.kf.predict()

        high_dets = [d for d in detections if d.confidence >= self.high_thresh]
        low_dets = [
            d
            for d in detections
            if self.low_thresh <= d.confidence < self.high_thresh
        ]

        # Stage 1: match high-confidence detections with all live/lost tracks
        matched_1, unmatched_trk_idx, unmatched_high_idx = self._associate(
            self._tracks, high_dets, self.match_thresh
        )

        enriched: list[Detection] = []
        for trk_idx, det_idx in matched_1:
            trk = self._tracks[trk_idx]
            det = high_dets[det_idx]
            trk.bbox = trk.kf.update(det.bbox)
            trk.hits += 1
            trk.time_since_update = 0
            trk.confidence = 0.6 * det.confidence + 0.4 * trk.confidence
            if trk.hits >= self.min_hits:
                trk.confirmed = True
            trk.history.append(trk.center())
            enriched.append(
                det.with_enrichments(track_id=trk.track_id)
            )

        # Stage 2 (ByteTrack): match remaining active tracks with low-confidence detections
        remaining_tracks = [
            self._tracks[i]
            for i in unmatched_trk_idx
            if self._tracks[i].time_since_update <= 2
        ]
        matched_2, _unmatched_2, _ = self._associate(
            remaining_tracks, low_dets, max(0.2, self.match_thresh * 0.8)
        )
        for rem_idx, det_idx in matched_2:
            trk = remaining_tracks[rem_idx]
            det = low_dets[det_idx]
            trk.bbox = trk.kf.update(det.bbox)
            trk.hits += 1
            trk.time_since_update = 0
            trk.confidence = 0.5 * det.confidence + 0.5 * trk.confidence
            if trk.hits >= self.min_hits:
                trk.confirmed = True
            trk.history.append(trk.center())
            enriched.append(
                det.with_enrichments(track_id=trk.track_id)
            )

        # Initialize new tracks for unmatched high-confidence detections
        for det_idx in unmatched_high_idx:
            det = high_dets[det_idx]
            tid = self._next_id
            self._next_id += 1
            kf = _KalmanBoxFilter(det.bbox)
            trk = TrackState(
                track_id=tid,
                class_id=det.class_id,
                label=det.label,
                bbox=det.bbox,
                confidence=det.confidence,
                kf=kf,
                confirmed=self.min_hits <= 1,
            )
            trk.history.append(trk.center())
            self._tracks.append(trk)
            enriched.append(det.with_enrichments(track_id=tid))

        # Expire stale tracks
        self._tracks = [
            trk for trk in self._tracks if trk.time_since_update <= self.max_age
        ]
        return enriched

    def draw_trajectories(self, frame: np.ndarray) -> np.ndarray:
        """Render recent object center trajectories onto frame."""
        out = frame.copy()
        for trk in self._tracks:
            if trk.time_since_update > 1 or len(trk.history) < 2:
                continue
            pts = np.array(list(trk.history), dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(out, [pts], isClosed=False, color=(255, 220, 0), thickness=2)
        return out

    def stats(self) -> dict[str, Any]:
        """Return summary statistics for active and occluded tracks."""
        return {
            "total_tracks": len(self._tracks),
            "active_tracks": len(self.active_tracks),
            "next_track_id": self._next_id,
        }
