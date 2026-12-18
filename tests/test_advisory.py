"""Unit tests for simulation-only observational advisory logic."""

from __future__ import annotations

from autonav.advisory import SIMULATION_NOTICE, AdvisoryState, evaluate_advisory
from autonav.detector import Detection


def _det(label: str, class_id: int = 0, conf: float = 0.8) -> Detection:
    return Detection(
        class_id=class_id,
        label=label,
        confidence=conf,
        bbox=(10, 10, 50, 50),
        timestamp=1700000000.0,
    )


def test_empty_detections_never_claim_safe_or_clear_road() -> None:
    assessment = evaluate_advisory([], frame_id=10, timestamp=1700000000.0)
    assert assessment.state == AdvisoryState.NO_RELEVANT_DETECTION
    assert "does not confirm a clear path" in assessment.summary.lower()
    assert "move forward" not in assessment.summary.lower()
    assert "road clear" not in assessment.summary.lower()
    assert assessment.simulation_notice == SIMULATION_NOTICE


def test_traffic_signal_does_not_suppress_pedestrian_or_hazard() -> None:
    detections = [
        _det("traffic light", class_id=9, conf=0.88),
        _det("person", class_id=0, conf=0.92),
    ]
    assessment = evaluate_advisory(detections, frame_id=5)
    assert assessment.state == AdvisoryState.POTENTIAL_HAZARD
    assert "person" in assessment.hazard_classes_present
    assert assessment.traffic_signal_present is True
    assert "person" in assessment.summary.lower()
    assert "traffic signal" in assessment.summary.lower()


def test_multiple_simultaneous_detections_observed() -> None:
    detections = [
        _det("car", class_id=2, conf=0.75),
        _det("motorcycle", class_id=3, conf=0.81),
        _det("stop sign", class_id=11, conf=0.90),
    ]
    assessment = evaluate_advisory(detections, frame_id=12)
    assert assessment.state == AdvisoryState.POTENTIAL_HAZARD
    assert assessment.object_count == 3
    assert set(assessment.detected_classes) == {"car", "motorcycle", "stop sign"}

    non_hazard_multi = [
        _det("traffic light", class_id=9, conf=0.85),
        _det("traffic light", class_id=9, conf=0.72),
    ]
    multi_assessment = evaluate_advisory(non_hazard_multi, frame_id=13)
    assert multi_assessment.state == AdvisoryState.MULTIPLE_OBJECTS_DETECTED
    assert multi_assessment.object_count == 2


def test_single_non_hazard_object_detected() -> None:
    assessment = evaluate_advisory([_det("traffic light", class_id=9)], frame_id=3)
    assert assessment.state == AdvisoryState.OBJECT_DETECTED
    assert assessment.traffic_signal_present is True


def test_error_and_unavailable_states() -> None:
    cam_down = evaluate_advisory(None, camera_available=False, frame_id=1)
    assert cam_down.state == AdvisoryState.CAMERA_UNAVAILABLE

    inf_err = evaluate_advisory(None, inference_error="bad tensor", frame_id=2)
    assert inf_err.state == AdvisoryState.INFERENCE_ERROR

    insufficient = evaluate_advisory(None, frame_quality_ok=False, frame_id=3)
    assert insufficient.state == AdvisoryState.INSUFFICIENT_INFORMATION
