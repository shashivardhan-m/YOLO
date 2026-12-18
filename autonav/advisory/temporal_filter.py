"""Temporal hysteresis filter to stabilize observational advisories without suppressing safety alerts."""

from __future__ import annotations

from collections import deque

from autonav.advisory.evaluator import AdvisoryAssessment, AdvisoryState

_VULNERABLE_CLASSES = frozenset({"person", "bicycle", "motorcycle", "stop sign"})


class TemporalAdvisoryFilter:
    """Reduces transient frame-to-frame alert flickering via hysteresis.

    Safety rule: immediate POTENTIAL_HAZARD detections involving vulnerable road
    users (person, bicycle, motorcycle, stop sign) or system errors are never delayed.
    """

    def __init__(
        self,
        *,
        window_size: int = 5,
        clear_hold_frames: int = 2,
    ) -> None:
        self.window_size = max(1, window_size)
        self.clear_hold_frames = max(0, clear_hold_frames)
        self._recent_states: deque[AdvisoryState] = deque(maxlen=self.window_size)
        self._last_hazard: AdvisoryAssessment | None = None
        self._empty_streak = 0

    def update(self, assessment: AdvisoryAssessment) -> AdvisoryAssessment:
        """Apply temporal consistency smoothing to an observational assessment."""
        self._recent_states.append(assessment.state)

        if assessment.state in {
            AdvisoryState.CAMERA_UNAVAILABLE,
            AdvisoryState.INFERENCE_ERROR,
            AdvisoryState.INSUFFICIENT_INFORMATION,
        }:
            self._empty_streak = 0
            return assessment

        if assessment.state == AdvisoryState.POTENTIAL_HAZARD:
            self._empty_streak = 0
            self._last_hazard = assessment
            return assessment

        if assessment.state == AdvisoryState.NO_RELEVANT_DETECTION:
            self._empty_streak += 1
            # Short transient dropout after a recent hazard holds POTENTIAL_HAZARD briefly
            if (
                self._last_hazard is not None
                and self._empty_streak <= self.clear_hold_frames
            ):
                return AdvisoryAssessment(
                    state=AdvisoryState.POTENTIAL_HAZARD,
                    summary=(
                        "Temporally held hazard observation following transient detection dropout; "
                        "monitoring scene."
                    ),
                    detected_classes=self._last_hazard.detected_classes,
                    object_count=self._last_hazard.object_count,
                    hazard_classes_present=self._last_hazard.hazard_classes_present,
                    traffic_signal_present=self._last_hazard.traffic_signal_present,
                    frame_id=assessment.frame_id,
                    timestamp=assessment.timestamp,
                    uncertainty=assessment.uncertainty,
                    object_cues=assessment.object_cues,
                )
            self._last_hazard = None
            return assessment

        self._empty_streak = 0
        self._last_hazard = None
        return assessment

    def reset(self) -> None:
        """Reset filter memory between stream sessions."""
        self._recent_states.clear()
        self._last_hazard = None
        self._empty_streak = 0
