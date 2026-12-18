"""Thread-safe registry managing isolated stream sessions with atomic reservations."""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from autonav.config import AppConfig
from autonav.perception.depth_estimator import BaseDepthEstimator
from autonav.perception.detector import BaseObjectDetector
from autonav.perception.segmentation import BaseRoadSegmenter
from autonav.perception.traffic_signal import TrafficSignalClassifier
from autonav.streaming.session import StreamSession


class StreamSessionManager:
    """Thread-safe registry managing isolated stream sessions with atomic capacity reservations."""

    def __init__(
        self,
        config: AppConfig,
        detector: BaseObjectDetector | None = None,
        *,
        detector_provider: Callable[[], BaseObjectDetector] | None = None,
        config_provider: Callable[[], AppConfig] | None = None,
        segmenter_provider: Callable[[], BaseRoadSegmenter | None] | None = None,
        depth_provider: Callable[[], BaseDepthEstimator | None] | None = None,
        signal_classifier: TrafficSignalClassifier | None = None,
        capture_factory: Callable[[str | int], Any] = cv2.VideoCapture,
        jpeg_encoder: Callable[[str, np.ndarray, list[int]], tuple[bool, Any]] = cv2.imencode,
    ) -> None:
        self.config = config
        self.detector = detector
        self._detector_provider = detector_provider
        self._config_provider = config_provider
        self._segmenter_provider = segmenter_provider
        self._depth_provider = depth_provider
        self._signal_classifier = signal_classifier
        self._capture_factory = capture_factory
        self._jpeg_encoder = jpeg_encoder
        self._lock = threading.RLock()
        self._sessions: dict[str, StreamSession] = {}
        self._owner_active: dict[str, str] = {}
        self._owner_locks: dict[str, threading.Lock] = {}
        self._reservations: set[str] = set()
        self._recent_sessions: list[dict[str, Any]] = []

    def _active_config(self) -> AppConfig:
        return self._config_provider() if self._config_provider else self.config

    def _active_detector(self) -> BaseObjectDetector:
        if self._detector_provider is not None:
            return self._detector_provider()
        assert self.detector is not None
        return self.detector

    def _get_owner_lock(self, owner_session_id: str) -> threading.Lock:
        with self._lock:
            lock = self._owner_locks.get(owner_session_id)
            if lock is None:
                lock = threading.Lock()
                self._owner_locks[owner_session_id] = lock
            return lock

    def start_session(
        self,
        *,
        owner_session_id: str,
        source: str | int,
        is_live: bool,
        startup_timeout_sec: float = 5.0,
        show_segmentation_overlay: bool = True,
        show_depth_inset: bool = False,
    ) -> tuple[StreamSession | None, str | None]:
        """Atomically reserve capacity, serialize per-owner startup, and launch stream."""
        owner_lock = self._get_owner_lock(owner_session_id)
        with owner_lock:
            reservation_id = uuid.uuid4().hex
            previous_session: StreamSession | None = None
            cfg = self._active_config()

            with self._lock:
                self._prune_finished_locked()

                prev_id = self._owner_active.pop(owner_session_id, None)
                if prev_id:
                    previous_session = self._sessions.get(prev_id)

                active_count = sum(
                    1
                    for sess in self._sessions.values()
                    if not sess.ended_event.is_set()
                    and sess is not previous_session
                )
                if (
                    active_count + len(self._reservations)
                    >= cfg.max_concurrent_sessions
                ):
                    return (
                        None,
                        "Maximum concurrent stream limit reached; try again shortly.",
                    )

                self._reservations.add(reservation_id)

            try:
                if previous_session is not None:
                    previous_session.stop(reason="Replaced by new stream start request.")
                    previous_session.join(timeout=2.0)

                stream_id = uuid.uuid4().hex
                session_obj = StreamSession(
                    stream_id=stream_id,
                    owner_session_id=owner_session_id,
                    source=source,
                    is_live=is_live,
                    detector=self._active_detector(),
                    config=cfg,
                    capture_factory=self._capture_factory,
                    jpeg_encoder=self._jpeg_encoder,
                    segmenter=(
                        self._segmenter_provider() if self._segmenter_provider else None
                    ),
                    depth_estimator=(
                        self._depth_provider() if self._depth_provider else None
                    ),
                    signal_classifier=self._signal_classifier,
                    show_segmentation_overlay=show_segmentation_overlay,
                    show_depth_inset=show_depth_inset,
                )

                with self._lock:
                    self._sessions[stream_id] = session_obj
                    self._owner_active[owner_session_id] = stream_id
                    self._reservations.discard(reservation_id)

                ok, err = session_obj.start(startup_timeout_sec=startup_timeout_sec)
                if not ok:
                    session_obj.join(timeout=1.0)
                    with self._lock:
                        if self._owner_active.get(owner_session_id) == stream_id:
                            self._owner_active.pop(owner_session_id, None)
                        self._sessions.pop(stream_id, None)
                    return None, err

                with self._lock:
                    self._recent_sessions.insert(
                        0,
                        {
                            "stream_id": stream_id,
                            "source_type": "live" if is_live else "uploaded",
                            "created_at": session_obj.created_at,
                            "status": session_obj.status,
                        },
                    )
                    del self._recent_sessions[20:]

                return session_obj, None
            finally:
                with self._lock:
                    self._reservations.discard(reservation_id)

    def get_authorized_session(
        self, owner_session_id: str, stream_id: str | None = None
    ) -> StreamSession | None:
        """Retrieve a stream session owned by owner_session_id."""
        with self._lock:
            target_id = stream_id or self._owner_active.get(owner_session_id)
            if not target_id:
                return None
            sess = self._sessions.get(target_id)
            if sess is None or sess.owner_session_id != owner_session_id:
                return None
            return sess

    def stop_session(
        self, owner_session_id: str, stream_id: str | None = None
    ) -> bool:
        """Stop only the stream belonging to owner_session_id."""
        with self._lock:
            target_id = stream_id or self._owner_active.get(owner_session_id)
            if not target_id:
                return False
            sess = self._sessions.get(target_id)
            if sess is None or sess.owner_session_id != owner_session_id:
                return False
            if self._owner_active.get(owner_session_id) == target_id:
                self._owner_active.pop(owner_session_id, None)

        sess.stop(reason="Stream stopped by user.")
        sess.join(timeout=2.0)
        return True

    def stop_all(self) -> None:
        """Stop and join all active stream sessions (for graceful app shutdown)."""
        with self._lock:
            sessions = list(self._sessions.values())
            self._owner_active.clear()
        for sess in sessions:
            sess.stop(reason="Server shutting down.")
        for sess in sessions:
            sess.join(timeout=2.0)

    def active_session_count(self) -> int:
        """Return count of currently non-ended sessions."""
        with self._lock:
            return sum(
                1 for sess in self._sessions.values() if not sess.ended_event.is_set()
            )

    def active_source_paths(self) -> set[Path]:
        """Return resolved Paths for video files currently in use by active sessions."""
        with self._lock:
            paths: set[Path] = set()
            for sess in self._sessions.values():
                if (
                    not sess.ended_event.is_set()
                    and not sess.is_live
                    and isinstance(sess.source, str)
                ):
                    paths.add(Path(sess.source).resolve())
            return paths

    def telemetry_overview(self) -> dict[str, Any]:
        """Return aggregate worker and queue telemetry across active sessions."""
        with self._lock:
            active = [
                sess.telemetry_snapshot()
                for sess in self._sessions.values()
                if not sess.ended_event.is_set()
            ]
            recent = []
            for entry in self._recent_sessions[:10]:
                sess = self._sessions.get(entry["stream_id"])
                item = dict(entry)
                if sess is not None:
                    item["status"] = sess.status
                recent.append(item)
            return {
                "active_count": len(active),
                "active_sessions": active,
                "recent_sessions": recent,
            }

    def _prune_finished_locked(self) -> None:
        now = time.time()
        stale_ids = [
            sid
            for sid, sess in self._sessions.items()
            if sess.ended_event.is_set() and (now - sess.created_at) > 300.0
        ]
        for sid in stale_ids:
            sess = self._sessions.pop(sid, None)
            if sess and self._owner_active.get(sess.owner_session_id) == sid:
                self._owner_active.pop(sess.owner_session_id, None)
