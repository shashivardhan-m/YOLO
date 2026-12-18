"""Traffic signal state recognition from cropped traffic-light ROIs."""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

import cv2
import numpy as np

from autonav.perception.detector import Detection


class TrafficSignalState(StrEnum):
    """Supported observational traffic signal states."""

    RED = "RED"
    YELLOW = "YELLOW"
    GREEN = "GREEN"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class SignalObservation:
    """Result of traffic light state classification on a single ROI."""

    state: TrafficSignalState
    confidence: float
    reason: str


class TrafficSignalClassifier:
    """ROI-based traffic signal state classifier with ambiguity rejection and temporal smoothing.

    Explicitly separates object detection ('traffic light' bbox) from state recognition
    (RED / YELLOW / GREEN / UNKNOWN). Small, low-contrast, or ambiguous ROIs yield UNKNOWN.
    """

    def __init__(
        self,
        *,
        min_roi_width: int = 10,
        min_roi_height: int = 16,
        min_score: float = 0.25,
        min_margin: float = 0.08,
        temporal_window: int = 5,
        custom_classifier: Callable[[np.ndarray], SignalObservation] | None = None,
    ) -> None:
        self.min_roi_width = min_roi_width
        self.min_roi_height = min_roi_height
        self.min_score = min_score
        self.min_margin = min_margin
        self.temporal_window = max(1, temporal_window)
        self._custom_classifier = custom_classifier
        self._track_history: dict[int, deque[TrafficSignalState]] = {}

    def classify_roi(self, roi_bgr: np.ndarray) -> SignalObservation:
        """Classify a cropped BGR traffic light image into RED, YELLOW, GREEN, or UNKNOWN."""
        if roi_bgr is None or roi_bgr.size == 0 or roi_bgr.ndim != 3:
            return SignalObservation(TrafficSignalState.UNKNOWN, 0.0, "Empty ROI.")

        h, w = roi_bgr.shape[:2]
        if w < self.min_roi_width or h < self.min_roi_height:
            return SignalObservation(
                TrafficSignalState.UNKNOWN,
                0.0,
                f"ROI too small ({w}x{h}) for reliable signal state classification.",
            )

        if self._custom_classifier is not None:
            return self._custom_classifier(roi_bgr)

        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        hue = hsv[..., 0]
        sat = hsv[..., 1]
        val = hsv[..., 2]

        # Active illuminated lamp pixels tend to have high value and saturation
        bright_sat = (sat >= 90) & (val >= 140)
        if not np.any(bright_sat):
            return SignalObservation(
                TrafficSignalState.UNKNOWN,
                0.0,
                "No sufficiently illuminated signal lamp pixels detected.",
            )

        # Spatial thirds (vertical housing bias: top=red, mid=yellow, bottom=green)
        third = max(1, h // 3)
        top_w = np.ones((h, w), dtype=np.float32)
        mid_w = np.ones((h, w), dtype=np.float32)
        bot_w = np.ones((h, w), dtype=np.float32)
        top_w[:third, :] = 1.25
        mid_w[third : 2 * third, :] = 1.25
        bot_w[2 * third :, :] = 1.25

        red_mask = bright_sat & ((hue <= 12) | (hue >= 165))
        yellow_mask = bright_sat & (hue > 12) & (hue <= 34)
        green_mask = bright_sat & (hue >= 40) & (hue <= 95)

        total_px = float(h * w)
        scores = {
            TrafficSignalState.RED: float(np.sum(red_mask * top_w)) / total_px,
            TrafficSignalState.YELLOW: float(np.sum(mid_w * yellow_mask)) / total_px,
            TrafficSignalState.GREEN: float(np.sum(bot_w * green_mask)) / total_px,
        }

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        best_state, best_score = ranked[0]
        second_score = ranked[1][1]
        margin = best_score - second_score

        # Normalize score into [0, 1] heuristic confidence
        confidence = min(1.0, best_score * 3.0)

        if best_score < self.min_score * 0.25 or margin < self.min_margin * 0.25:
            return SignalObservation(
                TrafficSignalState.UNKNOWN,
                round(confidence, 4),
                "Ambiguous or weak signal illumination.",
            )

        return SignalObservation(
            best_state,
            round(max(0.25, confidence), 4),
            f"Classified {best_state.value} lamp activation.",
        )

    def classify_detections(
        self, frame: np.ndarray, detections: list[Detection]
    ) -> list[Detection]:
        """Classify all 'traffic light' detections in frame with temporal smoothing."""
        if frame is None or frame.size == 0:
            return detections
        h, w = frame.shape[:2]
        enriched: list[Detection] = []

        for det in detections:
            if det.label != "traffic light":
                enriched.append(det)
                continue

            x1 = max(0, min(w - 1, det.bbox[0]))
            y1 = max(0, min(h - 1, det.bbox[1]))
            x2 = max(0, min(w, det.bbox[2]))
            y2 = max(0, min(h, det.bbox[3]))
            if x2 <= x1 or y2 <= y1:
                enriched.append(
                    det.with_enrichments(
                        signal_state=TrafficSignalState.UNKNOWN.value,
                        signal_confidence=0.0,
                    )
                )
                continue

            roi = frame[y1:y2, x1:x2]
            obs = self.classify_roi(roi)
            state = obs.state
            if det.track_id is not None:
                hist = self._track_history.setdefault(
                    det.track_id, deque(maxlen=self.temporal_window)
                )
                hist.append(obs.state)
                non_unknown = [s for s in hist if s != TrafficSignalState.UNKNOWN]
                if non_unknown:
                    state = Counter(non_unknown).most_common(1)[0][0]

            enriched.append(
                det.with_enrichments(
                    signal_state=state.value,
                    signal_confidence=obs.confidence,
                )
            )
        return enriched

    def reset(self) -> None:
        self._track_history.clear()
