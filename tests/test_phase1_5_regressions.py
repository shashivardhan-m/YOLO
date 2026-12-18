"""Phase 1.5 reliability, concurrency, decoding, cleanup, and security regression tests."""

from __future__ import annotations

import concurrent.futures
import json
import math
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from autonav.app import create_app
from autonav.config import DEFAULT_ALLOWED_CLASSES, AppConfig
from autonav.detector import ObjectDetector
from autonav.security import RateLimiter, UploadManager
from autonav.streaming import StreamSessionManager, SubscriberChannel
from tests.conftest import FakeCapture, FakeYOLO, make_blank_frame


def _loaded_detector(test_config: AppConfig, delay_sec: float = 0.0) -> ObjectDetector:
    class SlowOrThreadSafeYOLO(FakeYOLO):
        def __init__(self) -> None:
            super().__init__(detections_per_call=[[([10, 10, 60, 60], 0, 0.9)]])
            self.active_calls = 0
            self.max_concurrent = 0

        def predict(self, source, imgsz=640, conf=0.25, iou=0.45, device="cpu", verbose=False):
            self.active_calls += 1
            self.max_concurrent = max(self.max_concurrent, self.active_calls)
            if delay_sec > 0:
                time.sleep(delay_sec)
            try:
                return super().predict(source, imgsz=imgsz, conf=conf, iou=iou, device=device, verbose=verbose)
            finally:
                self.active_calls -= 1

    det = ObjectDetector(
        model_path=test_config.model_path,
        allowed_classes=DEFAULT_ALLOWED_CLASSES,
        device="cpu",
        model_factory=lambda _p: SlowOrThreadSafeYOLO(),
    )
    det.load()
    return det


def test_atomic_concurrent_capacity_and_reservation_release(tmp_path: Path) -> None:
    model_file = tmp_path / "m.pt"
    model_file.write_bytes(b"w")
    cfg = AppConfig.from_env(
        overrides={
            "testing": True,
            "model_path": model_file,
            "upload_folder": tmp_path / "uploads",
            "max_concurrent_sessions": 2,
            "target_playback_fps": 0.0,
        }
    )
    detector = _loaded_detector(cfg)

    class SlowOpenCap(FakeCapture):
        def read(self) -> tuple[bool, np.ndarray | None]:
            if not self._opened:
                return False, None
            time.sleep(0.02)
            return True, make_blank_frame()

    def cap_factory(src: object) -> SlowOpenCap:
        time.sleep(0.05)
        if src == "fail":
            return SlowOpenCap(opened=False)
        return SlowOpenCap(opened=True)

    mgr = StreamSessionManager(cfg, detector, capture_factory=cap_factory)

    # First test: startup failure releases reservation cleanly
    sess_fail, err_fail = mgr.start_session(
        owner_session_id="u-fail", source="fail", is_live=False
    )
    assert sess_fail is None and err_fail is not None
    assert mgr.active_session_count() == 0

    # 5 distinct users race for max_concurrent_sessions=2 simultaneously
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        futures = [
            pool.submit(
                mgr.start_session,
                owner_session_id=f"user-{i}",
                source=f"v-{i}.mp4",
                is_live=False,
            )
            for i in range(5)
        ]
        results = [f.result(timeout=5.0) for f in futures]

    succeeded = [s for s, e in results if s is not None]
    failed = [e for s, e in results if s is None]
    assert len(succeeded) == 2
    assert len(failed) == 3
    assert mgr.active_session_count() == 2

    mgr.stop_all()
    assert mgr.active_session_count() == 0


def test_same_owner_concurrent_starts_never_spawn_duplicate_workers(
    test_config: AppConfig,
) -> None:
    detector = _loaded_detector(test_config)
    opened_caps: list[FakeCapture] = []

    class LiveCap(FakeCapture):
        def read(self) -> tuple[bool, np.ndarray | None]:
            if not self._opened:
                return False, None
            time.sleep(0.01)
            return True, make_blank_frame()

    def cap_factory(_src: object) -> LiveCap:
        time.sleep(0.03)
        c = LiveCap(opened=True)
        opened_caps.append(c)
        return c

    mgr = StreamSessionManager(test_config, detector, capture_factory=cap_factory)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [
            pool.submit(
                mgr.start_session,
                owner_session_id="same-owner",
                source=0,
                is_live=True,
            )
            for _ in range(4)
        ]
        results = [f.result(timeout=5.0) for f in futures]

    assert all(s is not None and err is None for s, err in results)
    assert mgr.active_session_count() == 1
    mgr.stop_all()
    assert all(c.release_calls == 1 for c in opened_caps)


def test_zero_decoded_frames_and_truncated_video_treated_as_error(
    test_config: AppConfig,
) -> None:
    detector = _loaded_detector(test_config)

    # Zero decodable frames from uploaded file
    empty_video_cap = FakeCapture(opened=True, frames=[], frame_count=0)
    mgr1 = StreamSessionManager(
        test_config, detector, capture_factory=lambda _s: empty_video_cap
    )
    sess1, err1 = mgr1.start_session(
        owner_session_id="u1", source="corrupt.mp4", is_live=False
    )
    assert sess1 is not None and err1 is None
    events1 = list(sess1.iter_sse_events("events"))
    sess1.join(timeout=2.0)
    assert sess1.status == "failed"
    assert any("event: error" in e for e in events1)

    # Truncated file: container declares 50 frames, only 3 decode
    truncated_cap = FakeCapture(
        opened=True,
        frames=[make_blank_frame() for _ in range(3)],
        frame_count=50,
    )
    mgr2 = StreamSessionManager(
        test_config, detector, capture_factory=lambda _s: truncated_cap
    )
    sess2, _ = mgr2.start_session(
        owner_session_id="u2", source="truncated.mp4", is_live=False
    )
    assert sess2 is not None
    events2 = list(sess2.iter_sse_events("events"))
    sess2.join(timeout=2.0)
    assert sess2.status == "failed"
    assert any("truncated" in e.lower() for e in events2)


def test_event_queue_size_one_preserves_terminal_event_for_slow_and_late_subscribers(
    tmp_path: Path,
) -> None:
    model_file = tmp_path / "m.pt"
    model_file.write_bytes(b"w")
    cfg = AppConfig.from_env(
        overrides={
            "testing": True,
            "model_path": model_file,
            "upload_folder": tmp_path / "uploads",
            "event_queue_size": 1,
            "frame_queue_size": 1,
            "target_playback_fps": 0.0,
        }
    )
    detector = _loaded_detector(cfg)
    cap = FakeCapture(opened=True, frames=[make_blank_frame() for _ in range(6)])
    mgr = StreamSessionManager(cfg, detector, capture_factory=lambda _s: cap)

    sess, _ = mgr.start_session(
        owner_session_id="u1", source="short.mp4", is_live=False
    )
    assert sess is not None
    sess.join(timeout=3.0)

    # Late subscriber with queue_size=1 still receives terminal end event
    late_events = list(sess.iter_sse_events("events"))
    assert len(late_events) == 1
    assert "event: end" in late_events[0]

    # Direct SubscriberChannel overflow test with maxsize=1
    ch = SubscriberChannel(maxsize=1)
    from autonav.streaming import StreamEvent

    obs1 = StreamEvent("observation", "s", 1, 1.0, [], [], {})
    obs2 = StreamEvent("observation", "s", 2, 2.0, [], [], {})
    term = StreamEvent("end", "s", 2, 3.0, [], [], {}, "done", end_of_stream=True)
    assert ch.push(obs1) is False
    assert ch.push(obs2) is True
    assert ch.push(term) is True
    ch.close()
    popped, closed = ch.pop(timeout=0.1)
    assert closed is False and popped == term
    popped2, closed2 = ch.pop(timeout=0.1)
    assert popped2 is None and closed2 is True


def test_orphaned_upload_cleanup_protects_active_streams_and_user_files(
    tmp_path: Path,
) -> None:
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    cfg = AppConfig.from_env(
        overrides={
            "testing": True,
            "upload_folder": upload_dir,
            "upload_ttl_seconds": 10.0,
        }
    )
    # Pre-existing user dataset (non-UUID filename) must never be deleted
    dataset_file = upload_dir / "original_road.mp4"
    dataset_file.write_bytes(b"keep-me")

    # Orphaned UUID upload from prior restart + sidecar
    orphan_id = "a" * 32
    orphan_file = upload_dir / f"{orphan_id}.mp4"
    orphan_file.write_bytes(b"orphan")
    meta_dir = upload_dir / ".autonav_meta"
    meta_dir.mkdir()
    (meta_dir / f"{orphan_id}.json").write_text(
        json.dumps({"upload_id": orphan_id, "stored_filename": f"{orphan_id}.mp4", "created_at": 1.0}),
        encoding="utf-8",
    )

    # Active UUID upload currently streaming must be protected even if old
    active_id = "b" * 32
    active_file = upload_dir / f"{active_id}.mp4"
    active_file.write_bytes(b"active-stream")
    (meta_dir / f"{active_id}.json").write_text(
        json.dumps({"upload_id": active_id, "stored_filename": f"{active_id}.mp4", "created_at": 1.0}),
        encoding="utf-8",
    )

    mgr = UploadManager(cfg, active_paths_provider=lambda: {active_file})
    removed = mgr.cleanup_expired_uploads(now=1000.0)
    assert removed == 1
    assert not orphan_file.exists()
    assert not (meta_dir / f"{orphan_id}.json").exists()
    assert active_file.exists()
    assert dataset_file.exists()


def test_rate_limiter_bounds_memory_and_detector_serializes_concurrent_predict(
    test_config: AppConfig,
) -> None:
    limiter = RateLimiter(max_keys=10)
    for i in range(50):
        limiter.check_and_record(f"ip-{i}", "stream", 5, 60.0, now=float(i))
    assert limiter.tracked_key_count() <= 10

    detector = _loaded_detector(test_config, delay_sec=0.01)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = [
            pool.submit(detector.detect, make_blank_frame(), frame_id=i)
            for i in range(6)
        ]
        results = [f.result(timeout=5.0) for f in futs]
    assert len(results) == 6
    assert detector._model.max_concurrent == 1  # type: ignore[attr-defined]


def test_config_rejects_nan_inf_and_invalid_bounds(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="finite"):
        AppConfig.from_env(
            overrides={
                "testing": True,
                "upload_folder": tmp_path,
                "confidence_threshold": math.nan,
            }
        )
    with pytest.raises(ValueError, match="finite"):
        AppConfig.from_env(
            overrides={
                "testing": True,
                "upload_folder": tmp_path,
                "iou_threshold": math.inf,
            }
        )
    with pytest.raises(ValueError, match="session_cookie_samesite"):
        AppConfig.from_env(
            overrides={
                "testing": True,
                "upload_folder": tmp_path,
                "session_cookie_samesite": "Invalid",
            }
        )


def test_security_sanitized_health_cookies_remote_camera_and_frontend_race_guards(
    tmp_path: Path,
) -> None:
    secret_path = tmp_path / "private_dir" / "missing_weights.pt"
    cfg = AppConfig.from_env(
        overrides={
            "testing": True,
            "model_path": secret_path,
            "upload_folder": tmp_path / "uploads",
            "allow_live_camera": True,
            "allow_remote_camera": False,
            "csrf_enabled": False,
        }
    )
    app = create_app(cfg, load_model_on_startup=True)
    client = app.test_client()

    health_resp = client.get("/health")
    assert health_resp.status_code == 503
    health_text = health_resp.get_data(as_text=True)
    assert "private_dir" not in health_text
    assert "missing_weights.pt" not in health_text
    assert health_resp.get_json()["model_status"] == "unavailable"

    # Session cookie flags strengthened
    set_cookie = health_resp.headers.get("Set-Cookie", "")
    assert "autonav_session=" in set_cookie
    assert "HttpOnly" in set_cookie
    assert "SameSite=Lax" in set_cookie

    # Remote IP blocked from accessing live camera when allow_remote_camera=False
    loaded_cfg = AppConfig.from_env(
        overrides={
            "testing": True,
            "model_path": tmp_path / "m.pt",
            "upload_folder": tmp_path / "uploads",
            "allow_live_camera": True,
            "allow_remote_camera": False,
            "csrf_enabled": False,
        }
    )
    (tmp_path / "m.pt").write_bytes(b"w")
    det = _loaded_detector(loaded_cfg)
    app2 = create_app(
        loaded_cfg,
        detector=det,
        capture_factory=lambda _s: FakeCapture(opened=True, frames=[make_blank_frame()]),
    )
    client2 = app2.test_client()
    remote_resp = client2.post(
        "/start_stream",
        data={"source": "live"},
        environ_base={"REMOTE_ADDR": "203.0.113.42"},
    )
    assert remote_resp.status_code == 403
    assert remote_resp.get_json()["code"] == "REMOTE_CAMERA_FORBIDDEN"

    # Frontend startup race guards present in rendered HTML
    live_html = client2.get("/live_navigation").get_data(as_text=True)
    assert "AbortController" in live_html
    assert "streamGeneration" in live_html
    assert "stopRemoteStream" in live_html


def test_repeated_stream_lifecycle_leaves_zero_leaked_threads(
    test_config: AppConfig,
) -> None:
    detector = _loaded_detector(test_config)
    mgr = StreamSessionManager(
        test_config,
        detector,
        capture_factory=lambda _s: FakeCapture(
            opened=True, frames=[make_blank_frame() for _ in range(4)]
        ),
    )

    before = {t.name for t in threading.enumerate()}
    for i in range(10):
        sess, err = mgr.start_session(
            owner_session_id=f"cycle-{i}", source=f"v{i}.mp4", is_live=False
        )
        assert sess is not None and err is None
        sess.join(timeout=2.0)

    time.sleep(0.05)
    after = {t.name for t in threading.enumerate()}
    leaked_stream_threads = [name for name in (after - before) if name.startswith("autonav-")]
    assert leaked_stream_threads == []
    assert mgr.active_session_count() == 0
