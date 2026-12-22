"""Real YOLOv8n and sample-video integration tests (non-mocked)."""

from __future__ import annotations

from pathlib import Path

import cv2
import pytest

from autonav.advisory import AdvisoryState, evaluate_advisory
from autonav.config import DEFAULT_ALLOWED_CLASSES, AppConfig
from autonav.detector import ClassConfigurationError, ObjectDetector

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "yolov8n.pt"
SAMPLE_VIDEO = PROJECT_ROOT / "data" / "samples" / "input.mp4"


@pytest.mark.integration
def test_real_yolov8n_loads_and_validates_coco_classes() -> None:
    if not MODEL_PATH.exists():
        pytest.skip("models/yolov8n.pt not found.")

    detector = ObjectDetector(
        model_path=MODEL_PATH,
        allowed_classes=DEFAULT_ALLOWED_CLASSES,
        confidence_threshold=0.35,
        iou_threshold=0.45,
        imgsz=640,
        device="cpu",
    )
    detector.load()

    assert detector.is_loaded
    assert detector.model_names[3] == "motorcycle"
    assert "person" in detector.model_names.values()
    assert "traffic light" in detector.model_names.values()


@pytest.mark.integration
def test_real_yolov8n_rejects_motorbike_mismatch() -> None:
    if not MODEL_PATH.exists():
        pytest.skip("models/yolov8n.pt not found.")

    bad_detector = ObjectDetector(
        model_path=MODEL_PATH,
        allowed_classes=("person", "motorbike"),
        device="cpu",
    )
    with pytest.raises(ClassConfigurationError, match="motorbike"):
        bad_detector.load()


@pytest.mark.integration
def test_real_yolov8n_inference_on_sample_video_frames() -> None:
    if not MODEL_PATH.exists() or not SAMPLE_VIDEO.exists():
        pytest.skip("models/yolov8n.pt or data/samples/input.mp4 missing.")

    cfg = AppConfig.from_env(
        overrides={
            "testing": True,
            "model_path": MODEL_PATH,
            "device": "cpu",
            "confidence_threshold": 0.25,
        }
    )
    detector = ObjectDetector(
        model_path=cfg.model_path,
        allowed_classes=cfg.allowed_classes,
        confidence_threshold=cfg.confidence_threshold,
        iou_threshold=cfg.iou_threshold,
        imgsz=cfg.inference_imgsz,
        device=cfg.device,
    )
    detector.load()

    cap = cv2.VideoCapture(str(SAMPLE_VIDEO))
    assert cap.isOpened()
    frames_checked = 0
    total_detections = 0
    observed_labels: set[str] = set()

    try:
        while frames_checked < 10:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            frames_checked += 1
            result = detector.detect(frame, frame_id=frames_checked)
            advisory = evaluate_advisory(
                result.detections,
                frame_id=result.frame_id,
                timestamp=result.timestamp,
                hazard_classes=cfg.hazard_classes,
            )
            assert advisory.state in set(AdvisoryState)
            assert "MOVE FORWARD" not in advisory.summary
            assert "ROAD CLEAR" not in advisory.summary
            total_detections += len(result.detections)
            for det in result.detections:
                observed_labels.add(det.label)
                assert det.label in cfg.allowed_classes
                assert 0.0 <= det.confidence <= 1.0
                assert len(det.bbox) == 4
    finally:
        cap.release()

    assert frames_checked > 0
    assert total_detections > 0
    assert observed_labels.issubset(set(cfg.allowed_classes))


@pytest.mark.integration
def test_real_midas_depth_estimator_on_sample_frame() -> None:
    if not SAMPLE_VIDEO.exists():
        pytest.skip("data/samples/input.mp4 missing.")

    from autonav.perception.depth_estimator import MiDaSDepthEstimator, aggregate_object_depth

    est = MiDaSDepthEstimator(device="cpu")
    try:
        est.load()
    except RuntimeError as exc:
        pytest.skip(f"MiDaS weights unavailable offline: {exc}")

    cap = cv2.VideoCapture(str(SAMPLE_VIDEO))
    ret, frame = cap.read()
    cap.release()
    assert ret and frame is not None

    res = est.estimate(frame)
    assert res.available is True
    assert res.unit == "relative"
    assert res.relative_depth_map is not None
    assert res.relative_depth_map.shape == frame.shape[:2]
    val = aggregate_object_depth((100, 100, 300, 300), res.relative_depth_map)
    assert val is not None and 0.0 <= val <= 1.0
