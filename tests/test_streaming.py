"""Concurrency, isolation, failure handling, and resource cleanup tests for streaming."""

from __future__ import annotations

import json
import time

import cv2
import numpy as np

from autonav.advisory import AdvisoryState
from autonav.config import DEFAULT_ALLOWED_CLASSES, AppConfig
from autonav.detector import ObjectDetector
from autonav.streaming import StreamSessionManager
from tests.conftest import FakeCapture, FakeYOLO, make_blank_frame


def _loaded_detector(
    test_config: AppConfig, detections_per_call: list[list[tuple[list[float], int, float]]] | None = None
) -> ObjectDetector:
    det = ObjectDetector(
        model_path=test_config.model_path,
        allowed_classes=DEFAULT_ALLOWED_CLASSES,
        device="cpu",
        model_factory=lambda _p: FakeYOLO(detections_per_call=detections_per_call),
    )
    det.load()
    return det


def test_camera_opening_failure_returns_error_and_releases_nothing(
    test_config: AppConfig,
) -> None:
    detector = _loaded_detector(test_config)
    closed_cap = FakeCapture(opened=False)
    manager = StreamSessionManager(
        test_config, detector, capture_factory=lambda _src: closed_cap
    )

    sess, err = manager.start_session(
        owner_session_id="user-1", source=0, is_live=True
    )
    assert sess is None
    assert err is not None and "unavailable" in err.lower()
    assert closed_cap.release_calls == 1
    assert manager.active_session_count() == 0


def test_video_decoding_failure_emits_error_and_cleans_up(
    test_config: AppConfig,
) -> None:
    detector = _loaded_detector(test_config)
    # Live camera opens, then immediately fails to read a frame
    failing_cap = FakeCapture(opened=True, frames=[])
    manager = StreamSessionManager(
        test_config, detector, capture_factory=lambda _src: failing_cap
    )

    sess, err = manager.start_session(
        owner_session_id="user-1", source=0, is_live=True
    )
    assert sess is not None and err is None

    events = list(sess.iter_sse_events("events"))
    sess.join(timeout=2.0)

    assert failing_cap.release_calls == 1
    assert sess.status == "failed"
    assert any("event: error" in e for e in events)
    assert any(AdvisoryState.CAMERA_UNAVAILABLE.value in e for e in events)


def test_jpeg_encoding_failure_handled_gracefully(test_config: AppConfig) -> None:
    detector = _loaded_detector(test_config)
    frames = [make_blank_frame() for _ in range(10)]
    cap = FakeCapture(opened=True, frames=frames)

    def broken_encoder(_ext: str, _img: np.ndarray, _params: list[int]) -> tuple[bool, None]:
        return False, None

    manager = StreamSessionManager(
        test_config,
        detector,
        capture_factory=lambda _src: cap,
        jpeg_encoder=broken_encoder,
    )

    sess, err = manager.start_session(
        owner_session_id="user-1", source="sample.mp4", is_live=False
    )
    assert sess is not None and err is None

    events = list(sess.iter_sse_events("events"))
    sess.join(timeout=2.0)

    assert sess.status == "failed"
    assert cap.release_calls == 1
    assert any("JPEG encoding failed" in e for e in events)


def test_stream_start_stop_restart_and_no_stale_alerts(
    test_config: AppConfig,
) -> None:
    detector = _loaded_detector(
        test_config,
        detections_per_call=[[([10, 10, 60, 60], 0, 0.9)]],
    )

    class InfiniteCap(FakeCapture):
        def read(self) -> tuple[bool, np.ndarray | None]:
            if not self._opened:
                return False, None
            time.sleep(0.01)
            return True, make_blank_frame()

    captures: list[InfiniteCap] = []

    def cap_factory(_src: object) -> InfiniteCap:
        c = InfiniteCap(opened=True)
        captures.append(c)
        return c

    manager = StreamSessionManager(
        test_config, detector, capture_factory=cap_factory
    )

    s1, err1 = manager.start_session(
        owner_session_id="user-1", source=0, is_live=True
    )
    assert s1 is not None and err1 is None
    time.sleep(0.05)

    assert manager.stop_session("user-1", s1.stream_id) is True
    assert s1.status == "stopped"
    assert captures[0].release_calls == 1

    # Restart creates a completely new stream_id with fresh frame_id=1
    s2, err2 = manager.start_session(
        owner_session_id="user-1", source=0, is_live=True
    )
    assert s2 is not None and err2 is None
    assert s2.stream_id != s1.stream_id

    sub_id, q = s2.subscribe_events()
    first_event = q.get(timeout=2.0)
    s2.unsubscribe_events(sub_id)
    assert first_event is not None
    assert first_event.stream_id == s2.stream_id
    assert first_event.frame_id >= 1

    manager.stop_all()
    assert captures[1].release_calls == 1


def test_concurrent_session_isolation_stop_a_does_not_stop_b(
    test_config: AppConfig,
) -> None:
    detector = _loaded_detector(test_config)

    class InfiniteCap(FakeCapture):
        def read(self) -> tuple[bool, np.ndarray | None]:
            if not self._opened:
                return False, None
            time.sleep(0.01)
            return True, make_blank_frame()

    caps: dict[int | str, InfiniteCap] = {}

    def cap_factory(src: int | str) -> InfiniteCap:
        c = InfiniteCap(opened=True)
        caps[src] = c
        return c

    manager = StreamSessionManager(
        test_config, detector, capture_factory=cap_factory
    )

    sess_a, _ = manager.start_session(
        owner_session_id="user-a", source="video_a.mp4", is_live=False
    )
    sess_b, _ = manager.start_session(
        owner_session_id="user-b", source="video_b.mp4", is_live=False
    )
    assert sess_a is not None and sess_b is not None

    # User A cannot stop or access User B's stream
    assert manager.get_authorized_session("user-a", sess_b.stream_id) is None
    assert manager.stop_session("user-a", sess_b.stream_id) is False
    assert sess_b.status == "running"

    # Stopping User A leaves User B actively running
    assert manager.stop_session("user-a", sess_a.stream_id) is True
    assert sess_a.status == "stopped"
    assert caps["video_a.mp4"].release_calls == 1
    assert sess_b.status == "running"
    assert caps["video_b.mp4"].release_calls == 0

    manager.stop_all()
    assert caps["video_b.mp4"].release_calls == 1


def test_queue_overflow_handling_and_end_of_video(test_config: AppConfig) -> None:
    small_cfg = AppConfig.from_env(
        overrides={
            "testing": True,
            "model_path": test_config.model_path,
            "upload_folder": test_config.upload_folder,
            "frame_queue_size": 2,
            "event_queue_size": 2,
            "target_playback_fps": 0.0,
        }
    )
    detector = _loaded_detector(
        small_cfg,
        detections_per_call=[[([10, 10, 80, 80], 3, 0.85)]],
    )
    frames = [make_blank_frame() for _ in range(8)]
    cap = FakeCapture(opened=True, frames=frames)
    manager = StreamSessionManager(
        small_cfg, detector, capture_factory=lambda _s: cap
    )

    sess, err = manager.start_session(
        owner_session_id="user-1", source="clip.mp4", is_live=False
    )
    assert sess is not None and err is None

    # Subscribe before wait? Wait for completion so bounded queue drops older frames cleanly
    sess.join(timeout=3.0)
    assert sess.status == "completed"
    assert cap.release_calls == 1
    assert sess.frame_drops >= 1

    # Fresh SSE connection on completed stream receives terminal end event and exits cleanly
    events = list(sess.iter_sse_events("events"))
    assert len(events) == 1
    assert "event: end" in events[0]


def test_end_of_video_event_emitted_and_client_disconnect_stops_worker(
    test_config: AppConfig,
) -> None:
    detector = _loaded_detector(
        test_config,
        detections_per_call=[[([10, 10, 40, 40], 2, 0.77)]],
    )
    frames = [make_blank_frame() for _ in range(3)]
    eof_cap = FakeCapture(opened=True, frames=frames)
    manager = StreamSessionManager(
        test_config, detector, capture_factory=lambda _s: eof_cap
    )

    sess, _ = manager.start_session(
        owner_session_id="user-1", source="eof.mp4", is_live=False
    )
    assert sess is not None

    sub_id, q = sess.subscribe_events()
    collected = []
    while True:
        item = q.get(timeout=2.0)
        if item is None:
            break
        collected.append(item)
    sess.unsubscribe_events(sub_id)
    sess.join(timeout=2.0)

    assert any(ev.event_type == "end" and ev.end_of_stream for ev in collected)
    assert eof_cap.release_calls == 1

    # Now verify MJPEG client disconnect cleanly stops an infinite live stream
    class SlowLiveCap(FakeCapture):
        def read(self) -> tuple[bool, np.ndarray | None]:
            if not self._opened:
                return False, None
            time.sleep(0.01)
            return True, make_blank_frame()

    live_cap = SlowLiveCap(opened=True)
    manager2 = StreamSessionManager(
        test_config, detector, capture_factory=lambda _s: live_cap
    )
    live_sess, _ = manager2.start_session(
        owner_session_id="user-2", source=0, is_live=True
    )
    assert live_sess is not None

    gen = live_sess.iter_mjpeg()
    first_chunk = next(gen)
    assert b"Content-Type: image/jpeg" in first_chunk
    gen.close()  # Simulate client disconnecting mid-stream

    live_sess.join(timeout=2.0)
    assert live_sess.status == "stopped"
    assert live_cap.release_calls == 1


def test_real_cv2_imencode_produces_valid_jpeg(test_config: AppConfig) -> None:
    frame = make_blank_frame()
    ok, buf = cv2.imencode(".jpg", frame)
    assert ok is True
    assert buf is not None and buf.size > 0
    payload = json.dumps({"ok": True})
    assert payload
