"""Phase 6 regression tests for perception failure modes, empty datasets, and bad metrics."""

from __future__ import annotations

from pathlib import Path

import pytest

from autonav.advisory import AdvisoryState, evaluate_advisory
from autonav.config import DEFAULT_ALLOWED_CLASSES, AppConfig
from autonav.evaluation.datasets import dataset_statistics, validate_dataset_integrity
from autonav.evaluation.metrics import evaluate_detection_metrics
from autonav.perception.depth_estimator import DepthAnythingEstimator
from autonav.perception.detector import ObjectDetector
from autonav.perception.segmentation import SegFormerRoadSegmenter
from autonav.perception.traffic_signal import TrafficSignalClassifier, TrafficSignalState
from autonav.streaming.producer import FramePerceptionPipeline
from tests.conftest import FakeYOLO, make_blank_frame


def test_segmentation_and_depth_inference_failures_degrade_safely(
    tmp_path: Path,
) -> None:
    model_file = tmp_path / "m.pt"
    model_file.write_bytes(b"w")
    det = ObjectDetector(
        model_path=model_file,
        allowed_classes=DEFAULT_ALLOWED_CLASSES,
        device="cpu",
        model_factory=lambda _p: FakeYOLO(),
    )
    det.load()

    class BrokenBackend:
        def to(self, _d):
            return self

        def eval(self):
            return self

        def __call__(self, **kwargs):
            raise RuntimeError("GPU OOM")

    seg = SegFormerRoadSegmenter(
        device="cpu",
        backend_loader=lambda _id, _d: (lambda **kw: {}, BrokenBackend()),
    )
    seg.load()
    depth = DepthAnythingEstimator(
        device="cpu",
        backend_loader=lambda _id, _d: (lambda **kw: {}, BrokenBackend()),
    )
    depth.load()

    cfg = AppConfig.from_env(
        overrides={
            "testing": True,
            "model_path": model_file,
            "upload_folder": tmp_path / "uploads",
            "enable_segmentation": True,
            "enable_depth": True,
        }
    )
    pipeline = FramePerceptionPipeline(cfg, det, segmenter=seg, depth_estimator=depth)
    out = pipeline.process_frame(make_blank_frame(), frame_id=1, timestamp=1.0)
    assert out.segmentation_available is False
    assert out.depth_available is False
    assert out.advisory.state == AdvisoryState.NO_RELEVANT_DETECTION
    assert out.advisory.uncertainty is not None
    assert out.advisory.uncertainty.score >= 0.5


def test_empty_dataset_annotations_and_invalid_metric_inputs() -> None:
    integrity = validate_dataset_integrity([])
    assert integrity["valid"] is True
    assert integrity["total_samples"] == 0

    stats = dataset_statistics([])
    assert stats["num_samples"] == 0
    assert stats["mean_boxes_per_frame"] == 0.0

    with pytest.raises(ValueError, match="empty"):
        evaluate_detection_metrics([], [], classes=())

    clf = TrafficSignalClassifier()
    assert clf.classify_roi(make_blank_frame(2, 2)).state == TrafficSignalState.UNKNOWN
    adv = evaluate_advisory(None, frame_quality_ok=False)
    assert adv.state == AdvisoryState.INSUFFICIENT_INFORMATION
