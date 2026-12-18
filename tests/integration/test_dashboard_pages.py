"""Integration tests for all 7 Phase 5 dashboard pages, reports API, and XHR upload flow."""

from __future__ import annotations

import re
from pathlib import Path

from autonav.app import create_app
from autonav.config import DEFAULT_ALLOWED_CLASSES, AppConfig
from autonav.perception.detector import ObjectDetector
from tests.conftest import FakeCapture, FakeYOLO, create_valid_mp4_file, make_blank_frame


def test_all_seven_dashboard_pages_and_reports_api(tmp_path: Path) -> None:
    model_file = tmp_path / "m.pt"
    model_file.write_bytes(b"w")
    cfg = AppConfig.from_env(
        overrides={
            "testing": True,
            "model_path": model_file,
            "upload_folder": tmp_path / "uploads",
        }
    )
    det = ObjectDetector(
        model_path=model_file,
        allowed_classes=DEFAULT_ALLOWED_CLASSES,
        device="cpu",
        model_factory=lambda _p: FakeYOLO(),
    )
    app = create_app(
        cfg,
        detector=det,
        capture_factory=lambda _s: FakeCapture(opened=True, frames=[make_blank_frame()]),
    )
    client = app.test_client()

    routes = (
        "/",
        "/overview",
        "/navigation",
        "/live_navigation",
        "/upload_navigation",
        "/model-comparison",
        "/research-analytics",
        "/settings",
        "/system-health",
    )
    for route in routes:
        resp = client.get(route)
        assert resp.status_code == 200, f"Route {route} failed with {resp.status_code}"
        html = resp.get_data(as_text=True)
        assert "AutoNav AI" in html
        assert "Simulation-only observational advisory" in html

    # Reports API returns real reports/ directory data if present
    rep_resp = client.get("/api/reports")
    assert rep_resp.status_code == 200
    assert rep_resp.get_json()["ok"] is True

    # Figure route rejects traversal
    assert client.get("/reports/figures/../../secret.txt").status_code in {400, 404}

    # XHR drag-and-drop JSON upload flow
    mp4_path = create_valid_mp4_file(tmp_path / "clip.mp4", num_frames=3)
    upload_html = client.get("/upload_navigation").get_data(as_text=True)
    csrf = re.search(r'name="csrf_token"\s+value="([^"]+)"', upload_html).group(1)  # type: ignore[union-attr]

    from cv2 import VideoCapture

    app_real_cap = create_app(
        cfg,
        detector=det,
        capture_factory=VideoCapture,
    )
    client2 = app_real_cap.test_client()
    csrf2 = re.search(
        r'name="csrf_token"\s+value="([^"]+)"',
        client2.get("/upload_navigation").get_data(as_text=True),
    ).group(1)  # type: ignore[union-attr]
    with mp4_path.open("rb") as fh:
        xhr_resp = client2.post(
            "/upload_navigation",
            data={"csrf_token": csrf2, "video_file": (fh, "clip.mp4")},
            headers={"X-Requested-With": "XMLHttpRequest", "Accept": "application/json"},
            content_type="multipart/form-data",
        )
    assert xhr_resp.status_code == 200
    payload = xhr_resp.get_json()
    assert payload["ok"] is True
    assert payload["metadata"]["width"] == 160
    assert "live_navigation" in payload["redirect_url"]
    _ = csrf
