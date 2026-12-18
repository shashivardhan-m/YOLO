"""Performance, latency percentile, telemetry, and bounded-memory tests."""

from __future__ import annotations

from pathlib import Path

from autonav.config import DEFAULT_ALLOWED_CLASSES, AppConfig
from autonav.perception.detector import ObjectDetector
from autonav.streaming.producer import FramePerceptionPipeline
from autonav.utils.performance import LatencyTracker, capture_system_telemetry
from tests.conftest import FakeYOLO, make_blank_frame


def test_latency_tracker_percentiles_and_telemetry() -> None:
    tracker = LatencyTracker(window_size=50)
    for i in range(1, 21):
        tracker.record(inference_ms=float(i), end_to_end_ms=float(i + 2), timestamp=float(i) * 0.05)

    summary = tracker.summary()
    assert summary["samples"] == 20
    assert summary["p50_inference_ms"] is not None
    assert summary["p95_inference_ms"] >= summary["p50_inference_ms"]
    assert summary["p99_inference_ms"] >= summary["p95_inference_ms"]
    assert summary["inference_fps"] > 0

    tel = capture_system_telemetry()
    assert tel.rss_mb > 0
    assert isinstance(tel.to_dict(), dict)


def test_adaptive_frame_skip_reduces_detector_invocations(tmp_path: Path) -> None:
    model_file = tmp_path / "m.pt"
    model_file.write_bytes(b"w")
    fake = FakeYOLO(detections_per_call=[[([10, 10, 50, 50], 2, 0.9)]])
    det = ObjectDetector(
        model_path=model_file,
        allowed_classes=DEFAULT_ALLOWED_CLASSES,
        device="cpu",
        model_factory=lambda _p: fake,
    )
    det.load()

    cfg = AppConfig.from_env(
        overrides={
            "testing": True,
            "model_path": model_file,
            "upload_folder": tmp_path / "uploads",
            "frame_skip": 2,
        }
    )
    pipeline = FramePerceptionPipeline(cfg, det)
    frame = make_blank_frame()
    for i in range(1, 10):
        pipeline.process_frame(frame, frame_id=i, timestamp=float(i))

    # With frame_skip=2 (process 1 of every 3 frames): frames 1, 4, 7 -> 3 calls out of 9
    assert len(fake.calls) == 3
