"""Simulation-only observational advisory evaluation for detected road objects."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from autonav.advisory.risk_assessment import ObjectRiskCue, assess_object_cues
from autonav.advisory.uncertainty import UncertaintyReport, compute_scene_uncertainty
from autonav.config import DEFAULT_HAZARD_CLASSES
from autonav.perception.detector import Detection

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
    uncertainty: UncertaintyReport | None = None
    object_cues: list[ObjectRiskCue] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize advisory assessment to a JSON-compatible dictionary."""
        payload: dict[str, Any] = {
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
        if self.uncertainty is not None:
            payload["uncertainty"] = self.uncertainty.to_dict()
        if self.object_cues:
            payload["object_cues"] = [c.to_dict() for c in self.object_cues[:5]]
        return payload


def evaluate_advisory(
    detections: Sequence[Detection] | None,
    *,
    frame_id: int = 0,
    timestamp: float | None = None,
    hazard_classes: Sequence[str] = DEFAULT_HAZARD_CLASSES,
    camera_available: bool = True,
    inference_error: str | None = None,
    frame_quality_ok: bool = True,
    segmentation_available: bool | None = None,
    depth_available: bool | None = None,
) -> AdvisoryAssessment:
    """Evaluate observational advisory state from frame detections and perception cues.

    Safety invariants:
    1. Missing detections never assert that the road is clear or safe.
    2. Traffic signal detections never suppress pedestrian or other hazard alerts.
    3. Outputs remain strictly observational and simulation-only.
    """
    ts = time.time() if timestamp is None else float(timestamp)
    uncertainty = compute_scene_uncertainty(
        detections,
        camera_available=camera_available,
        inference_error=inference_error,
        frame_quality_ok=frame_quality_ok,
        segmentation_available=segmentation_available,
        depth_available=depth_available,
    )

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
            uncertainty=uncertainty,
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
            uncertainty=uncertainty,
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
            uncertainty=uncertainty,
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
            uncertainty=uncertainty,
        )

    cues = assess_object_cues(detections)
    unique_labels = sorted({det.label for det in detections})
    hazard_set = set(hazard_classes)
    hazard_present = sorted({det.label for det in detections if det.label in hazard_set})
    traffic_signal_present = any(det.label == "traffic light" for det in detections)
    signal_states = sorted(
        {
            det.signal_state
            for det in detections
            if det.label == "traffic light" and det.signal_state
        }
    )

    if hazard_present:
        hazard_list = ", ".join(hazard_present)
        if traffic_signal_present:
            sig_note = (
                f" ({'/'.join(signal_states)})" if signal_states else ""
            )
            summary = (
                f"Potential road hazard observed ({hazard_list}) alongside "
                f"traffic signal observation{sig_note}; {len(detections)} object(s) in frame."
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
            uncertainty=uncertainty,
            object_cues=cues,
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
            uncertainty=uncertainty,
            object_cues=cues,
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
        uncertainty=uncertainty,
        object_cues=cues,
    )
