"""Observational per-object risk cue scoring (strictly non-actuating)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from autonav.perception.detector import Detection

_CLASS_WEIGHTS: dict[str, float] = {
    "person": 0.45,
    "bicycle": 0.40,
    "motorcycle": 0.38,
    "stop sign": 0.32,
    "car": 0.28,
    "bus": 0.32,
    "truck": 0.32,
    "train": 0.35,
    "traffic light": 0.15,
}


@dataclass(frozen=True)
class ObjectRiskCue:
    """Observational salience score for a single detected road object."""

    label: str
    track_id: int | None
    confidence: float
    relative_depth: float | None
    road_overlap: float | None
    observational_score: float
    note: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize object cue to JSON-compatible dictionary."""
        return {
            "label": self.label,
            "track_id": self.track_id,
            "confidence": round(self.confidence, 4),
            "relative_depth": self.relative_depth,
            "road_overlap": self.road_overlap,
            "observational_score": round(self.observational_score, 4),
            "note": self.note,
        }


def assess_object_cues(detections: Sequence[Detection]) -> list[ObjectRiskCue]:
    """Compute observational risk cues using class, confidence, road overlap, and relative depth."""
    cues: list[ObjectRiskCue] = []
    for det in detections:
        score = _CLASS_WEIGHTS.get(det.label, 0.2)
        notes = [f"class={det.label}", f"conf={det.confidence:.2f}"]

        score += 0.2 * det.confidence

        if det.road_overlap is not None:
            score += 0.2 * det.road_overlap
            if det.road_overlap >= 0.3:
                notes.append(f"on_road_overlap={det.road_overlap:.2f}")

        if det.relative_depth is not None:
            score += 0.2 * det.relative_depth
            notes.append(f"rel_depth={det.relative_depth:.2f}")

        if det.label == "traffic light" and det.signal_state == "RED":
            score += 0.15
            notes.append("signal=RED")

        cues.append(
            ObjectRiskCue(
                label=det.label,
                track_id=det.track_id,
                confidence=det.confidence,
                relative_depth=det.relative_depth,
                road_overlap=det.road_overlap,
                observational_score=min(1.0, round(score, 4)),
                note=", ".join(notes),
            )
        )
    cues.sort(key=lambda c: c.observational_score, reverse=True)
    return cues
