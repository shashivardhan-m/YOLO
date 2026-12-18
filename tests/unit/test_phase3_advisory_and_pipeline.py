"""Unit tests for Phase 3 uncertainty assessment, temporal filtering, pipeline, and API settings."""

from __future__ import annotations

from pathlib import Path

from autonav.advisory import (
    AdvisoryState,
    TemporalAdvisoryFilter,
    assess_object_cues,
    compute_scene_uncertainty,
    evaluate_advisory,
)
from autonav.app import create_app
from autonav.config import DEFAULT_ALLOWED_CLASSES, AppConfig
from autonav.perception.detector import Detection, ObjectDetector
from autonav.perception.segmentation import SegmentationResult
from autonav.streaming.producer import FramePerceptionPipeline
from tests.conftest import FakeCapture, FakeYOLO, make_blank_frame


def test_uncertainty_risk_cues_and_temporal_filter() -> None:
    # Low-confidence single detection yields higher uncertainty than high-confidence tracked detection
    low_det = Detection(0, "person", 0.38, (10, 20, 40, 80), 1.0)
    high_det = Detection(
        0, "person", 0.92, (10, 20, 40, 80), 1.0, track_id=1, road_overlap=0.9, relative_depth=0.8
    )

    u_low = compute_scene_uncertainty([low_det], segmentation_available=False)
    u_high = compute_scene_uncertainty([high_det], segmentation_available=True, depth_available=True)
    assert u_low.score > u_high.score
    assert u_high.level == "low"

    cues = assess_object_cues([low_det, high_det])
    assert cues[0].observational_score >= cues[1].observational_score
    assert cues[0].track_id == 1

    # Temporal filter holds hazard briefly during 1-frame transient dropout, then clears
    tfilter = TemporalAdvisoryFilter(window_size=5, clear_hold_frames=1)
    haz = evaluate_advisory([high_det], frame_id=1)
    empty1 = evaluate_advisory([], frame_id=2)
    empty2 = evaluate_advisory([], frame_id=3)

    assert tfilter.update(haz).state == AdvisoryState.POTENTIAL_HAZARD
    assert tfilter.update(empty1).state == AdvisoryState.POTENTIAL_HAZARD
    assert tfilter.update(empty2).state == AdvisoryState.NO_RELEVANT_DETECTION


def test_frame_perception_pipeline_with_tracking_and_adaptive_skip(
    tmp_path: Path,
) -> None:
    model_file = tmp_path / "m.pt"
    model_file.write_bytes(b"w")
    cfg = AppConfig.from_env(
        overrides={
            "testing": True,
            "model_path": model_file,
            "upload_folder": tmp_path / "uploads",
            "enable_tracking": True,
            "enable_segmentation": True,
            "enable_traffic_signal": True,
            "frame_skip": 1,
        }
    )
    det = ObjectDetector(
        model_path=model_file,
        allowed_classes=DEFAULT_ALLOWED_CLASSES,
        device="cpu",
        model_factory=lambda _p: FakeYOLO(
            detections_per_call=[[([20, 40, 80, 120], 2, 0.9)]]
        ),
    )
    det.load()

    class FakeSeg:
        is_loaded = True

        def load(self) -> None:
            pass

        def segment(self, frame):
            import numpy as np

            return SegmentationResult(
                available=True,
                road_mask=np.ones(frame.shape[:2], dtype=np.uint8),
                confidence_map=None,
                road_coverage=1.0,
                mean_confidence=0.95,
                inference_time_ms=2.0,
                model_name="fake-seg",
            )

    pipeline = FramePerceptionPipeline(cfg, det, segmenter=FakeSeg())
    f1 = pipeline.process_frame(make_blank_frame(), frame_id=1, timestamp=1.0)
    assert f1.skipped is False
    assert f1.detections[0].track_id == 1
    assert f1.detections[0].road_overlap == 1.0

    # Frame 2 skipped via frame_skip=1 while reusing detections safely
    f2 = pipeline.process_frame(make_blank_frame(), frame_id=2, timestamp=2.0)
    assert f2.skipped is True
    assert pipeline.metrics_summary()["samples"] == 1


def test_runtime_settings_pause_resume_and_export_api(tmp_path: Path) -> None:
    model_file = tmp_path / "m.pt"
    model_file.write_bytes(b"w")
    cfg = AppConfig.from_env(
        overrides={
            "testing": True,
            "model_path": model_file,
            "upload_folder": tmp_path / "uploads",
            "csrf_enabled": False,
        }
    )
    det = ObjectDetector(
        model_path=model_file,
        allowed_classes=DEFAULT_ALLOWED_CLASSES,
        device="cpu",
        model_factory=lambda _p: FakeYOLO(
            detections_per_call=[[([10, 10, 50, 50], 0, 0.88)]]
        ),
    )
    app = create_app(
        cfg,
        detector=det,
        capture_factory=lambda _s: FakeCapture(
            opened=True, frames=[make_blank_frame() for _ in range(5)]
        ),
    )
    client = app.test_client()

    status_resp = client.get("/api/status")
    assert status_resp.status_code == 200
    assert status_resp.get_json()["simulation_only"] is True

    upd_resp = client.post(
        "/api/settings",
        json={
            "confidence_threshold": 0.42,
            "enable_tracking": True,
            "enable_traffic_signal": True,
        },
    )
    assert upd_resp.status_code == 200
    assert upd_resp.get_json()["settings"]["detector"]["confidence_threshold"] == 0.42
    assert upd_resp.get_json()["settings"]["modules"]["tracking"]["enabled"] is True

    bad_upd = client.post("/api/settings", json={"confidence_threshold": 2.0})
    assert bad_upd.status_code == 400

    # Start, pause, resume, export, stop
    start_resp = client.post("/start_stream", json={"source": "live"})
    sid = start_resp.get_json()["stream_id"]
    assert client.post("/pause_stream", json={"stream_id": sid}).status_code == 200
    assert client.post("/resume_stream", json={"stream_id": sid}).status_code == 200
    export_resp = client.get(f"/api/session/{sid}/export")
    assert export_resp.status_code == 200
    assert export_resp.get_json()["stream_id"] == sid
    assert client.post("/stop_stream", json={"stream_id": sid}).status_code == 200
