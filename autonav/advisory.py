"""Simulation-only observational advisory evaluation for detected road objects."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from autonav.config import DEFAULT_HAZARD_CLASSES
from autonav.detector import Detection

SIMULATION_NOTICE = (
    "Simulation-only observational advisory; not for real-world vehicle control."
)


class AdvisoryState(StrEnum):
    """Strict observational states replacing unsafe vehicle actuation commands."""

    OBJECT_DETECTED = "OBJECT_DETECTED"
    POTENTIAL_HAZARD = "POTENTIAL_HAZARD"
    MULTIPLE_OBJECTS_DETECTED = "MULTIPLE_OBJECTS_DETECTED"
    NO_RELEVANT_DETECTION = "NO_RELEVANT_DETECTION"
    INSUFFICIENT_INFORMATION = "INSUFFICIENT_INFORMATION"
    CAMERA_UNAVAILABLE = "CAMERA_UNAVAILABLE"
    INFERENCE_ERROR = "INFERENCE_ERROR"


@dataclass(frozen=True)
class AdvisoryAssessment:
    """Structured observational advisory output tied to a specific frame."""

    state: AdvisoryState
    summary: str
    detected_classes: list[str]
    object_count: int
    hazard_classes_present: list[str]
    traffic_signal_present: bool
    frame_id: int
    timestamp: float
    simulation_notice: str = SIMULATION_NOTICE

    def to_dict(self) -> dict[str, Any]:
        """Serialize advisory assessment to a JSON-compatible dictionary."""
        return {
            "state": self.state.value,
            "summary": self.summary,
            "detected_classes": self.detected_classes,
            "object_count": self.object_count,
            "hazard_classes_present": self.hazard_classes_present,
            "traffic_signal_present": self.traffic_signal_present,
            "frame_id": self.frame_id,
            "timestamp": self.timestamp,
            "simulation_notice": self.simulation_notice,
        }


def evaluate_advisory(
    detections: Sequence[Detection] | None,
    *,
    frame_id: int = 0,
    timestamp: float | None = None,
    hazard_classes: Sequence[str] = DEFAULT_HAZARD_CLASSES,
    camera_available: bool = True,
    inference_error: str | None = None,
    frame_quality_ok: bool = True,
) -> AdvisoryAssessment:
    """Evaluate observational advisory state from frame detections.

    Safety invariants:
    1. Missing detections never assert that the road is clear or safe.
    2. Traffic signal detections never suppress pedestrian or other hazard alerts.
    3. Outputs remain strictly observational and simulation-only.

    Args:
        detections: Validated detections from the current frame, or None if unavailable.
        frame_id: Frame sequence number for correlation with the video stream.
        timestamp: UTC epoch timestamp for the observation.
        hazard_classes: Class labels treated as potential road hazards.
        camera_available: Whether the video/camera source is readable.
        inference_error: Non-empty error message if inference failed on this frame.
        frame_quality_ok: False if frame data could not be reliably evaluated.

    Returns:
        AdvisoryAssessment with observational state and non-actuating description.
    """
    ts = time.time() if timestamp is None else float(timestamp)

    if not camera_available:
        return AdvisoryAssessment(
            state=AdvisoryState.CAMERA_UNAVAILABLE,
            summary="Video or camera source is unavailable; no scene observation possible.",
            detected_classes=[],
            object_count=0,
            hazard_classes_present=[],
            traffic_signal_present=False,
            frame_id=frame_id,
            timestamp=ts,
        )

    if inference_error:
        return AdvisoryAssessment(
            state=AdvisoryState.INFERENCE_ERROR,
            summary=f"Detection inference failed ({inference_error}); scene state unknown.",
            detected_classes=[],
            object_count=0,
            hazard_classes_present=[],
            traffic_signal_present=False,
            frame_id=frame_id,
            timestamp=ts,
        )

    if detections is None or not frame_quality_ok:
        return AdvisoryAssessment(
            state=AdvisoryState.INSUFFICIENT_INFORMATION,
            summary="Insufficient frame information to evaluate scene observations.",
            detected_classes=[],
            object_count=0,
            hazard_classes_present=[],
            traffic_signal_present=False,
            frame_id=frame_id,
            timestamp=ts,
        )

    if len(detections) == 0:
        return AdvisoryAssessment(
            state=AdvisoryState.NO_RELEVANT_DETECTION,
            summary=(
                "No configured road objects detected in frame; "
                "absence of detection does not confirm a clear path."
            ),
            detected_classes=[],
            object_count=0,
            hazard_classes_present=[],
            traffic_signal_present=False,
            frame_id=frame_id,
            timestamp=ts,
        )

    unique_labels = sorted({det.label for det in detections})
    hazard_set = set(hazard_classes)
    hazard_present = sorted({det.label for det in detections if det.label in hazard_set})
    traffic_signal_present = any(det.label == "traffic light" for det in detections)

    if hazard_present:
        hazard_list = ", ".join(hazard_present)
        if traffic_signal_present:
            summary = (
                f"Potential road hazard observed ({hazard_list}) alongside "
                f"traffic signal observation; {len(detections)} object(s) in frame."
            )
        elif len(detections) > 1:
            summary = (
                f"Potential road hazard observed ({hazard_list}); "
                f"{len(detections)} relevant objects detected in frame."
            )
        else:
            summary = f"Potential road hazard observed: {hazard_list}."

        return AdvisoryAssessment(
            state=AdvisoryState.POTENTIAL_HAZARD,
            summary=summary,
            detected_classes=unique_labels,
            object_count=len(detections),
            hazard_classes_present=hazard_present,
            traffic_signal_present=traffic_signal_present,
            frame_id=frame_id,
            timestamp=ts,
        )

    if len(detections) > 1:
        return AdvisoryAssessment(
            state=AdvisoryState.MULTIPLE_OBJECTS_DETECTED,
            summary=(
                f"Multiple configured objects observed ({', '.join(unique_labels)}); "
                f"total {len(detections)} detections."
            ),
            detected_classes=unique_labels,
            object_count=len(detections),
            hazard_classes_present=[],
            traffic_signal_present=traffic_signal_present,
            frame_id=frame_id,
            timestamp=ts,
        )

    return AdvisoryAssessment(
        state=AdvisoryState.OBJECT_DETECTED,
        summary=f"Configured object observed in frame: {unique_labels[0]}.",
        detected_classes=unique_labels,
        object_count=len(detections),
        hazard_classes_present=[],
        traffic_signal_present=traffic_signal_present,
        frame_id=frame_id,
        timestamp=ts,
    )
