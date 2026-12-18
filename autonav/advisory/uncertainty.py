"""Uncertainty quantification for multi-modal perception observations."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from autonav.perception.detector import Detection


@dataclass(frozen=True)
class UncertaintyReport:
    """Structured perception uncertainty summary in [0.0, 1.0]."""

    score: float
    level: str  # low | moderate | high
    reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Serialize uncertainty report to JSON-compatible dictionary."""
        return {
            "score": round(self.score, 4),
            "level": self.level,
            "reasons": self.reasons,
        }


def compute_scene_uncertainty(
    detections: Sequence[Detection] | None,
    *,
    camera_available: bool = True,
    inference_error: str | None = None,
    frame_quality_ok: bool = True,
    segmentation_available: bool | None = None,
    depth_available: bool | None = None,
) -> UncertaintyReport:
    """Compute observational scene uncertainty from sensor and model signals."""
    if not camera_available or inference_error or detections is None or not frame_quality_ok:
        reasons = []
        if not camera_available:
            reasons.append("Video/camera source unavailable.")
        if inference_error:
            reasons.append("Object detector inference failure.")
        if detections is None or not frame_quality_ok:
            reasons.append("Frame quality or detection output insufficient.")
        return UncertaintyReport(score=1.0, level="high", reasons=reasons)

    reasons = []
    penalty = 0.0

    if len(detections) == 0:
        penalty += 0.35
        reasons.append(
            "Zero relevant detections observed; absence of detection does not eliminate risk."
        )
    else:
        mean_conf = sum(d.confidence for d in detections) / len(detections)
        if mean_conf < 0.5:
            penalty += 0.35
            reasons.append(f"Low average detection confidence ({mean_conf:.2f}).")
        elif mean_conf < 0.7:
            penalty += 0.15
            reasons.append(f"Moderate average detection confidence ({mean_conf:.2f}).")

        untracked = sum(1 for d in detections if d.track_id is None)
        if untracked == len(detections):
            penalty += 0.1
            reasons.append("Temporal tracking IDs unavailable for current detections.")

        ambiguous_signals = sum(
            1
            for d in detections
            if d.label == "traffic light" and (d.signal_state in {None, "UNKNOWN"})
        )
        if ambiguous_signals > 0:
            penalty += 0.15
            reasons.append("Traffic signal state could not be reliably classified.")

    if segmentation_available is False:
        penalty += 0.1
        reasons.append("Road segmentation module unavailable.")
    if depth_available is False:
        penalty += 0.1
        reasons.append("Relative depth module unavailable.")

    score = min(1.0, max(0.05, penalty))
    level = "low" if score < 0.3 else ("moderate" if score < 0.65 else "high")
    if not reasons:
        reasons.append("High-confidence multi-cue perception observation.")
    return UncertaintyReport(score=round(score, 4), level=level, reasons=reasons)
