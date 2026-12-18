"""Additional Phase 1.5 edge-case tests for config, detector, security, streaming, and API."""

from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
import pytest
from werkzeug.datastructures import FileStorage

from autonav.app import create_app
from autonav.config import DEFAULT_ALLOWED_CLASSES, AppConfig
from autonav.detector import (
    Detection,
    InferenceError,
    ModelLoadError,
    ObjectDetector,
    normalize_model_names,
)
from autonav.security import (
    RateLimiter,
    UploadManager,
    has_valid_video_signature,
)
from tests.conftest import FakeBoxes, FakeCapture, FakeResult, FakeYOLO, make_blank_frame


def test_env_var_config_parsing_and_validation_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("AUTONAV_SECRET_KEY", "env-secret-value")
    monkeypatch.setenv("AUTONAV_PORT", "8080")
    monkeypatch.setenv("AUTONAV_CONF_THRESHOLD", "0.55")
    monkeypatch.setenv("AUTONAV_IOU_THRESHOLD", "0.6")
    monkeypatch.setenv("AUTONAV_ALLOWED_CLASSES", "person,car,motorcycle")
    monkeypatch.setenv("AUTONAV_UPLOAD_FOLDER", str(tmp_path / "up"))
    monkeypatch.setenv("AUTONAV_DEBUG", "true")

    cfg = AppConfig.from_env()
    assert cfg.port == 8080
    assert cfg.confidence_threshold == pytest.approx(0.55)
    assert cfg.iou_threshold == pytest.approx(0.6)
    assert cfg.allowed_classes == ("person", "car", "motorcycle")
    assert cfg.debug is True

    monkeypatch.setenv("AUTONAV_PORT", "99999")
    with pytest.raises(ValueError):
        AppConfig.from_env()

    monkeypatch.setenv("AUTONAV_PORT", "5000")
    monkeypatch.setenv("AUTONAV_CONF_THRESHOLD", "nan")
    with pytest.raises(ValueError, match="finite"):
        AppConfig.from_env()

    monkeypatch.setenv("AUTONAV_CONF_THRESHOLD", "0.5")
    monkeypatch.setenv("AUTONAV_ALLOWED_CLASSES", " , ")
    with pytest.raises(ValueError, match="empty"):
        AppConfig.from_env()

    monkeypatch.setenv("AUTONAV_ALLOWED_CLASSES", "person,car")
    with pytest.raises(ValueError, match="secret_key"):
        AppConfig.from_env(overrides={"secret_key": "  ", "testing": True})


def test_detector_edge_cases_list_names_callable_model_and_validation(
    tmp_path: Path,
) -> None:
    assert normalize_model_names(["person", "car"]) == {0: "person", 1: "car"}
    with pytest.raises(ModelLoadError):
        normalize_model_names([])
    with pytest.raises(ModelLoadError):
        normalize_model_names({"bad": "person"})
    with pytest.raises(ModelLoadError):
        normalize_model_names(123)

    model_file = tmp_path / "m.pt"
    model_file.write_bytes(b"weights")

    # Callable-only model without .predict() + reversed box coords (x2 < x1, y2 < y1)
    class CallableOnlyModel:
        names = ["person", "car"]

        def __call__(self, frame, imgsz=640, conf=0.35, iou=0.45, device="cpu", verbose=False):
            return [FakeResult(boxes=FakeBoxes([[100.0, 90.0, 20.0, 30.0]], [0], [0.82]))]

    det = ObjectDetector(
        model_path=model_file,
        allowed_classes=("person", "car"),
        model_factory=lambda _p: CallableOnlyModel(),
    )
    with pytest.raises(ModelLoadError, match="not loaded"):
        det.detect(make_blank_frame())

    det.load()
    with pytest.raises(InferenceError, match="Invalid input frame"):
        det.detect(np.zeros((10, 10), dtype=np.uint8))

    res = det.detect(make_blank_frame(200, 200), frame_id=4, timestamp=123.4)
    assert len(res.detections) == 1
    assert res.detections[0].bbox == (20, 30, 100, 90)
    assert res.detections[0].to_dict()["label"] == "person"
    assert isinstance(det.detections_to_dict(res.detections) if hasattr(det, "detections_to_dict") else Detection(0, "person", 0.9, (0, 0, 1, 1), 1.0).to_dict(), dict)

    # Malformed model outputs
    class NoneModel:
        names = {0: "person"}

        def predict(self, *args, **kwargs):
            return None

    none_det = ObjectDetector(
        model_path=model_file,
        allowed_classes=("person",),
        model_factory=lambda _p: NoneModel(),
    )
    none_det.load()
    with pytest.raises(InferenceError, match="None"):
        none_det.detect(make_blank_frame())

    for bad_raw in (
        123,
        [None],
        [FakeResult(boxes=FakeBoxes([[math.nan, 0, 10, 10]], [0], [0.9]))],
        [FakeResult(boxes=FakeBoxes([[0, 0, 10, 10]], [0], [1.5]))],
    ):
        bad_det = ObjectDetector(
            model_path=model_file,
            allowed_classes=("person",),
            model_factory=lambda _p, raw=bad_raw: FakeYOLO(raw_result_override=raw),
        )
        bad_det.load()
        with pytest.raises(InferenceError):
            bad_det.detect(make_blank_frame())


def test_security_signatures_periodic_cleanup_and_rate_limiter_eviction(
    tmp_path: Path,
) -> None:
    assert has_valid_video_signature(b"RIFF1234AVI ", "avi") is True
    assert has_valid_video_signature(b"\x1a\x45\xdf\xa3" + b"\x00" * 12, "mkv") is True
    assert has_valid_video_signature(b"short", "mp4") is False
    assert has_valid_video_signature(b"\x00" * 16, "webm") is False

    cfg = AppConfig.from_env(
        overrides={
            "testing": True,
            "upload_folder": tmp_path / "uploads",
            "upload_cleanup_interval_sec": 0.5,
            "upload_ttl_seconds": 1.0,
        }
    )
    mgr = UploadManager(
        cfg,
        capture_factory=lambda _p: FakeCapture(
            opened=True, frames=[make_blank_frame()], width=160, height=120, fps=10.0, frame_count=5
        ),
    )
    mgr.start_periodic_cleanup()
    rec = mgr.save_upload(
        FileStorage(stream=io.BytesIO(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00"), filename="clip.mp4"),
        "sess-1",
    )
    assert rec.path.exists()
    assert mgr.cleanup_all_managed() == 1
    assert not rec.path.exists()
    mgr.stop_periodic_cleanup()

    limiter = RateLimiter(max_keys=10)
    for i in range(15):
        limiter.check_and_record(f"k-{i}", "b", 5, 1.0, now=float(i))
    # Trigger stale eviction path
    limiter.check_and_record("new-k", "b", 5, 1.0, now=100.0)
    assert limiter.tracked_key_count() <= 10


def test_app_routes_legacy_sse_json_start_stop_and_error_handlers(
    tmp_path: Path,
) -> None:
    model_file = tmp_path / "m.pt"
    model_file.write_bytes(b"w")
    cfg = AppConfig.from_env(
        overrides={
            "testing": True,
            "model_path": model_file,
            "upload_folder": tmp_path / "uploads",
            "max_upload_bytes": 512,
            "rate_limit_upload_max": 2,
            "csrf_enabled": True,
        }
    )
    detector = ObjectDetector(
        model_path=model_file,
        allowed_classes=DEFAULT_ALLOWED_CLASSES,
        device="cpu",
        model_factory=lambda _p: FakeYOLO(
            detections_per_call=[[([10, 10, 50, 50], 0, 0.9)]]
        ),
    )
    app = create_app(
        cfg,
        detector=detector,
        capture_factory=lambda _s: FakeCapture(
            opened=True, frames=[make_blank_frame() for _ in range(3)]
        ),
    )
    client = app.test_client()

    # Navigation page & missing stream 404s
    assert client.get("/navigation").status_code == 200
    assert client.get("/video_feed?stream_id=missing").status_code == 404
    assert client.get("/labels_stream?stream_id=missing").status_code == 404
    assert (
        client.get(
            "/does-not-exist", headers={"Accept": "application/json"}
        ).status_code
        == 404
    )
    assert client.get("/does-not-exist").status_code == 404

    # Extract CSRF token from upload page
    html = client.get("/upload_navigation").get_data(as_text=True)
    import re

    csrf = re.search(r'name="csrf_token"\s+value="([^"]+)"', html).group(1)  # type: ignore[union-attr]

    # Form POST without CSRF -> 403
    bad_form = client.post("/upload_navigation", data={})
    assert bad_form.status_code == 403

    # JSON start_stream with invalid source -> 400
    bad_src = client.post(
        "/start_stream",
        json={"source": "ftp"},
        headers={"X-CSRF-Token": csrf},
    )
    assert bad_src.status_code == 400

    # JSON start_stream live + legacy SSE endpoints + video_feed + JSON stop_stream
    started = client.post(
        "/start_stream",
        json={"source": "live"},
        headers={"X-CSRF-Token": csrf},
    )
    assert started.status_code == 200
    sid = started.get_json()["stream_id"]

    labels_resp = client.get(f"/labels_stream?stream_id={sid}")
    assert labels_resp.status_code == 200
    assert b"person" in labels_resp.data

    # Start again to test /navigation_stream and /video_feed
    started2 = client.post(
        "/start_stream",
        json={"source": "live"},
        headers={"X-CSRF-Token": csrf},
    )
    sid2 = started2.get_json()["stream_id"]
    nav_resp = client.get(f"/navigation_stream?stream_id={sid2}")
    assert nav_resp.status_code == 200
    assert b"POTENTIAL_HAZARD" in nav_resp.data

    started3 = client.post(
        "/start_stream",
        json={"source": "live"},
        headers={"X-CSRF-Token": csrf},
    )
    sid3 = started3.get_json()["stream_id"]
    mjpeg_resp = client.get(f"/video_feed?stream_id={sid3}")
    assert mjpeg_resp.status_code == 200
    assert b"Content-Type: image/jpeg" in mjpeg_resp.data

    stop_resp = client.post(
        "/stop_stream",
        json={"stream_id": sid3},
        headers={"X-CSRF-Token": csrf},
    )
    assert stop_resp.status_code == 200

    # Oversized upload via Flask MAX_CONTENT_LENGTH -> 413
    too_big = client.post(
        "/upload_navigation",
        data={"csrf_token": csrf, "video_file": (io.BytesIO(b"x" * 1024), "big.mp4")},
        content_type="multipart/form-data",
    )
    assert too_big.status_code == 413

    # Upload rate limit -> 429 (max=2 per window, 3rd hits 429)
    for idx in range(2):
        resp = client.post(
            "/upload_navigation",
            data={"csrf_token": csrf, "video_file": (io.BytesIO(b"x"), f"a{idx}.txt")},
            content_type="multipart/form-data",
        )
        assert resp.status_code == 400
    rate_limited = client.post(
        "/upload_navigation",
        data={"csrf_token": csrf, "video_file": (io.BytesIO(b"x"), "b.txt")},
        content_type="multipart/form-data",
    )
    assert rate_limited.status_code == 429
    app.extensions["autonav"]["shutdown"]()
