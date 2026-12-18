"""Flask API, security header, error response, and frontend integration tests."""

from __future__ import annotations

import io
import json
import re
from pathlib import Path

from autonav.app import create_app
from autonav.config import DEFAULT_ALLOWED_CLASSES, AppConfig
from autonav.detector import ObjectDetector
from tests.conftest import FakeCapture, FakeYOLO, create_valid_mp4_file, make_blank_frame


def _extract_csrf(html: str) -> str:
    match = re.search(r'name="csrf_token"\s+value="([^"]+)"', html)
    if match:
        return match.group(1)
    meta_match = re.search(r'name="csrf-token"\s+content="([^"]+)"', html)
    assert meta_match is not None, "CSRF token missing from rendered HTML"
    return meta_match.group(1)


def _make_test_app(
    test_config: AppConfig,
    *,
    capture_factory: object | None = None,
    load_model_on_startup: bool = True,
):
    detector = ObjectDetector(
        model_path=test_config.model_path,
        allowed_classes=DEFAULT_ALLOWED_CLASSES,
        device="cpu",
        model_factory=lambda _p: FakeYOLO(
            detections_per_call=[[([15, 15, 80, 90], 0, 0.91)]]
        ),
    )
    return create_app(
        test_config,
        detector=detector,
        capture_factory=capture_factory
        or (lambda _src: FakeCapture(opened=True, frames=[make_blank_frame() for _ in range(3)])),
        load_model_on_startup=load_model_on_startup,
    )


def test_security_headers_and_csrf_protection(test_config: AppConfig) -> None:
    app = _make_test_app(test_config)
    client = app.test_client()

    home_resp = client.get("/")
    assert home_resp.status_code == 200
    assert home_resp.headers["X-Content-Type-Options"] == "nosniff"
    assert home_resp.headers["X-Frame-Options"] == "DENY"
    assert "Content-Security-Policy" in home_resp.headers

    # POST without CSRF token must fail with 403 JSON
    no_csrf = client.post("/start_stream", data={"source": "live"})
    assert no_csrf.status_code == 403
    assert no_csrf.get_json()["code"] == "CSRF_ERROR"


def test_frontend_templates_contain_required_fixes(test_config: AppConfig) -> None:
    app = _make_test_app(test_config)
    client = app.test_client()

    live_html = client.get("/live_navigation").get_data(as_text=True)
    assert "encodeURIComponent" in live_html
    assert "events_stream" in live_html
    assert "pagehide" in live_html
    assert 'aria-live="polite"' in live_html
    assert "Simulation-only observational advisory" in live_html
    assert "csrf-token" in live_html

    upload_html = client.get("/upload_navigation").get_data(as_text=True)
    assert 'name="csrf_token"' in upload_html
    assert 'for="video_file"' in upload_html
    assert 'viewport' in upload_html


def test_end_to_end_upload_stream_events_and_cross_session_isolation(
    tmp_path: Path, test_config: AppConfig
) -> None:
    sample_mp4 = create_valid_mp4_file(tmp_path / "road.mp4", num_frames=3)
    app = _make_test_app(
        test_config,
        capture_factory=None,
    )
    # Use real cv2.VideoCapture for this test so uploaded mp4 streams genuinely
    from cv2 import VideoCapture

    app = create_app(
        test_config,
        detector=ObjectDetector(
            model_path=test_config.model_path,
            allowed_classes=DEFAULT_ALLOWED_CLASSES,
            device="cpu",
            model_factory=lambda _p: FakeYOLO(
                detections_per_call=[[([10, 10, 70, 80], 3, 0.88)]]
            ),
        ),
        capture_factory=VideoCapture,
    )

    owner_client = app.test_client()
    attacker_client = app.test_client()

    upload_page = owner_client.get("/upload_navigation").get_data(as_text=True)
    csrf_owner = _extract_csrf(upload_page)

    with sample_mp4.open("rb") as fh:
        upload_resp = owner_client.post(
            "/upload_navigation",
            data={"csrf_token": csrf_owner, "video_file": (fh, "road.mp4")},
            content_type="multipart/form-data",
        )
    assert upload_resp.status_code == 302
    location = upload_resp.headers["Location"]
    assert "source=uploaded" in location
    filename_match = re.search(r"filename=([^&]+)", location)
    assert filename_match is not None
    stored_filename = filename_match.group(1)

    # Unauthenticated direct /uploads/<file> route must not expose files
    direct_resp = attacker_client.get(f"/uploads/{stored_filename}")
    assert direct_resp.status_code == 404

    # Attacker session cannot stream owner's uploaded file
    attacker_page = attacker_client.get("/live_navigation").get_data(as_text=True)
    csrf_attacker = _extract_csrf(attacker_page)
    forbidden = attacker_client.post(
        "/start_stream",
        data={"source": "uploaded", "filename": stored_filename},
        headers={"X-CSRF-Token": csrf_attacker},
    )
    assert forbidden.status_code == 403
    assert forbidden.get_json()["code"] == "FORBIDDEN"

    # Path traversal rejected
    traversal = owner_client.post(
        "/start_stream",
        data={"source": "uploaded", "filename": "../../etc/passwd"},
        headers={"X-CSRF-Token": csrf_owner},
    )
    assert traversal.status_code == 400
    assert traversal.get_json()["code"] == "INVALID_PATH"

    # Owner starts stream successfully
    start_resp = owner_client.post(
        "/start_stream",
        data={"source": "uploaded", "filename": stored_filename},
        headers={"X-CSRF-Token": csrf_owner},
    )
    assert start_resp.status_code == 200
    start_json = start_resp.get_json()
    assert start_json["ok"] is True
    stream_id = start_json["stream_id"]

    # Fetch SSE events and verify motorcycle + POTENTIAL_HAZARD + end event
    sse_resp = owner_client.get(f"/events_stream?stream_id={stream_id}")
    assert sse_resp.status_code == 200
    sse_text = sse_resp.get_data(as_text=True)
    assert "motorcycle" in sse_text
    assert "POTENTIAL_HAZARD" in sse_text
    assert "event: end" in sse_text

    # Parse at least one observation JSON line
    data_lines = [
        line[len("data: "):]
        for line in sse_text.splitlines()
        if line.startswith("data: {")
    ]
    assert data_lines
    parsed = json.loads(data_lines[0])
    assert parsed["stream_id"] == stream_id
    assert parsed["frame_id"] >= 1
    assert parsed["detections"][0]["label"] == "motorcycle"

    # Stop stream cleanly
    stop_resp = owner_client.post(
        "/stop_stream",
        data={"stream_id": stream_id},
        headers={"X-CSRF-Token": csrf_owner},
    )
    assert stop_resp.status_code == 200


def test_api_error_responses_for_disabled_camera_unavailable_model_and_rate_limit(
    tmp_path: Path,
) -> None:
    cfg = AppConfig.from_env(
        overrides={
            "testing": True,
            "model_path": tmp_path / "missing.pt",
            "upload_folder": tmp_path / "uploads",
            "allow_live_camera": False,
            "rate_limit_stream_max": 2,
            "rate_limit_window_sec": 60.0,
        }
    )
    app = create_app(cfg, load_model_on_startup=True)
    client = app.test_client()

    health = client.get("/health")
    assert health.status_code == 503
    assert health.get_json()["model_loaded"] is False

    csrf = _extract_csrf(client.get("/live_navigation").get_data(as_text=True))

    # Model unavailable -> 503 INFERENCE_ERROR
    resp1 = client.post(
        "/start_stream", data={"source": "live"}, headers={"X-CSRF-Token": csrf}
    )
    assert resp1.status_code == 503
    assert resp1.get_json()["code"] == "INFERENCE_ERROR"

    # 2nd request still within limit
    resp2 = client.post(
        "/start_stream", data={"source": "live"}, headers={"X-CSRF-Token": csrf}
    )
    assert resp2.status_code == 503

    # 3rd request hits rate limiter -> 429
    resp3 = client.post(
        "/start_stream", data={"source": "live"}, headers={"X-CSRF-Token": csrf}
    )
    assert resp3.status_code == 429
    assert resp3.get_json()["code"] == "RATE_LIMITED"

    # With loaded model but live camera disabled -> 403 CAMERA_DISABLED
    app2 = _make_test_app(
        AppConfig.from_env(
            overrides={
                "testing": True,
                "model_path": cfg.upload_folder / "m.pt",
                "upload_folder": cfg.upload_folder,
                "allow_live_camera": False,
            }
        ),
        load_model_on_startup=False,
    )
    app2.extensions["autonav"]["detector"]._model = FakeYOLO()
    app2.extensions["autonav"]["detector"]._model_names = {0: "person"}
    client2 = app2.test_client()
    csrf2 = _extract_csrf(client2.get("/live_navigation").get_data(as_text=True))
    cam_disabled = client2.post(
        "/start_stream", data={"source": "live"}, headers={"X-CSRF-Token": csrf2}
    )
    assert cam_disabled.status_code == 403
    assert cam_disabled.get_json()["code"] == "CAMERA_DISABLED"


def test_invalid_upload_displays_flash_error_on_upload_page(
    test_config: AppConfig,
) -> None:
    app = _make_test_app(test_config)
    client = app.test_client()
    csrf = _extract_csrf(client.get("/upload_navigation").get_data(as_text=True))

    resp = client.post(
        "/upload_navigation",
        data={
            "csrf_token": csrf,
            "video_file": (io.BytesIO(b"not-a-video"), "bad.txt"),
        },
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400
    assert b"Unsupported file extension" in resp.data
