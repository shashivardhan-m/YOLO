"""Unit tests for ObjectDetector, class validation, thresholds, and error handling."""

from __future__ import annotations

from pathlib import Path

import pytest

from autonav.config import DEFAULT_ALLOWED_CLASSES
from autonav.detector import (
    ClassConfigurationError,
    InferenceError,
    ModelLoadError,
    ObjectDetector,
    resolve_device,
    validate_model_classes,
)
from tests.conftest import (
    COCO_SAMPLE_NAMES,
    FakeBoxes,
    FakeResult,
    FakeYOLO,
    make_blank_frame,
)


def test_valid_object_detection_preserves_structured_fields(tmp_path: Path) -> None:
    model_file = tmp_path / "model.pt"
    model_file.write_bytes(b"weights")

    fake_model = FakeYOLO(
        detections_per_call=[
            [([10.4, 20.6, 110.2, 140.8], 0, 0.87)],
        ]
    )
    detector = ObjectDetector(
        model_path=model_file,
        allowed_classes=DEFAULT_ALLOWED_CLASSES,
        confidence_threshold=0.4,
        iou_threshold=0.5,
        imgsz=416,
        device="cpu",
        model_factory=lambda _p: fake_model,
    )
    detector.load()

    frame = make_blank_frame(width=320, height=240)
    result = detector.detect(frame, frame_id=7, timestamp=1700000000.5)

    assert result.frame_id == 7
    assert result.timestamp == 1700000000.5
    assert len(result.detections) == 1
    det = result.detections[0]
    assert det.class_id == 0
    assert det.label == "person"
    assert det.confidence == pytest.approx(0.87)
    assert det.bbox == (10, 21, 110, 141)
    assert det.timestamp == 1700000000.5
    assert result.annotated_frame is not None
    assert fake_model.calls[0]["imgsz"] == 416
    assert fake_model.calls[0]["conf"] == 0.4
    assert fake_model.calls[0]["iou"] == 0.5
    assert fake_model.calls[0]["device"] == "cpu"


def test_motorcycle_class_recognition_and_non_road_filtering(tmp_path: Path) -> None:
    model_file = tmp_path / "model.pt"
    model_file.write_bytes(b"weights")

    fake_model = FakeYOLO(
        detections_per_call=[
            [
                ([20.0, 30.0, 120.0, 180.0], 3, 0.78),  # motorcycle
                ([5.0, 5.0, 50.0, 50.0], 24, 0.91),  # backpack (ignored)
            ],
        ]
    )
    detector = ObjectDetector(
        model_path=model_file,
        allowed_classes=DEFAULT_ALLOWED_CLASSES,
        confidence_threshold=0.35,
        model_factory=lambda _p: fake_model,
    )
    detector.load()

    result = detector.detect(make_blank_frame(), frame_id=1)
    assert len(result.detections) == 1
    assert result.detections[0].label == "motorcycle"
    assert result.detections[0].class_id == 3


def test_invalid_class_mapping_motorbike_rejected(tmp_path: Path) -> None:
    model_file = tmp_path / "model.pt"
    model_file.write_bytes(b"weights")

    fake_model = FakeYOLO(names=COCO_SAMPLE_NAMES)
    detector = ObjectDetector(
        model_path=model_file,
        allowed_classes=("person", "motorbike"),
        model_factory=lambda _p: fake_model,
    )
    with pytest.raises(ClassConfigurationError, match="motorbike"):
        detector.load()

    with pytest.raises(ClassConfigurationError, match="empty"):
        validate_model_classes(COCO_SAMPLE_NAMES, ())


def test_empty_detection_results_handled(tmp_path: Path) -> None:
    model_file = tmp_path / "model.pt"
    model_file.write_bytes(b"weights")

    fake_model = FakeYOLO(detections_per_call=[[]])
    detector = ObjectDetector(
        model_path=model_file,
        allowed_classes=DEFAULT_ALLOWED_CLASSES,
        model_factory=lambda _p: fake_model,
    )
    detector.load()

    result = detector.detect(make_blank_frame(), frame_id=2)
    assert result.detections == []
    assert result.annotated_frame is not None


def test_missing_model_file_raises_model_load_error(tmp_path: Path) -> None:
    detector = ObjectDetector(
        model_path=tmp_path / "does_not_exist.pt",
        allowed_classes=DEFAULT_ALLOWED_CLASSES,
    )
    with pytest.raises(ModelLoadError, match="not found"):
        detector.load()


def test_corrupted_or_incompatible_model_raises_model_load_error(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.pt"
    empty_file.write_bytes(b"")
    detector_empty = ObjectDetector(
        model_path=empty_file, allowed_classes=DEFAULT_ALLOWED_CLASSES
    )
    with pytest.raises(ModelLoadError, match="empty/corrupted"):
        detector_empty.load()

    corrupt_file = tmp_path / "corrupt.pt"
    corrupt_file.write_bytes(b"not-a-zip-or-checkpoint")
    detector_corrupt = ObjectDetector(
        model_path=corrupt_file,
        allowed_classes=DEFAULT_ALLOWED_CLASSES,
        model_factory=lambda _p: (_ for _ in ()).throw(RuntimeError("bad pickle")),
    )
    with pytest.raises(ModelLoadError, match="Failed to load YOLO model"):
        detector_corrupt.load()

    class NoNamesModel:
        pass

    detector_incompatible = ObjectDetector(
        model_path=corrupt_file,
        allowed_classes=DEFAULT_ALLOWED_CLASSES,
        model_factory=lambda _p: NoNamesModel(),
    )
    with pytest.raises(ModelLoadError, match="missing 'names'"):
        detector_incompatible.load()


def test_invalid_model_output_raises_inference_error(tmp_path: Path) -> None:
    model_file = tmp_path / "model.pt"
    model_file.write_bytes(b"weights")

    # Unknown class ID 999
    bad_cls_model = FakeYOLO(
        raw_result_override=[
            FakeResult(boxes=FakeBoxes([[10, 10, 20, 20]], [999], [0.9]))
        ]
    )
    detector = ObjectDetector(
        model_path=model_file,
        allowed_classes=DEFAULT_ALLOWED_CLASSES,
        model_factory=lambda _p: bad_cls_model,
    )
    detector.load()

    with pytest.raises(InferenceError, match="unknown class ID"):
        detector.detect(make_blank_frame(), frame_id=1)

    # Empty result sequence
    empty_seq_model = FakeYOLO(raw_result_override=[])
    detector_empty_seq = ObjectDetector(
        model_path=model_file,
        allowed_classes=DEFAULT_ALLOWED_CLASSES,
        model_factory=lambda _p: empty_seq_model,
    )
    detector_empty_seq.load()
    with pytest.raises(InferenceError, match="empty results"):
        detector_empty_seq.detect(make_blank_frame(), frame_id=1)


def test_device_resolution_falls_back_gracefully() -> None:
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("unknown-gpu") == "cpu"
    resolved = resolve_device("auto")
    assert resolved in {"cpu", "cuda", "mps"}
