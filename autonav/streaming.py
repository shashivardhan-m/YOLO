"""Thread-safe, session-isolated producer-consumer video streaming engine."""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Full, Queue
from typing import Any

import cv2
import numpy as np

from autonav.advisory import AdvisoryState, evaluate_advisory
from autonav.config import AppConfig
from autonav.detector import InferenceError, ModelLoadError, ObjectDetector

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EncodedFramePacket:
    """A single JPEG-encoded frame ready for MJPEG delivery."""

    stream_id: str
    frame_id: int
    timestamp: float
    jpeg_bytes: bytes


@dataclass(frozen=True)
class StreamEvent:
    """Synchronized SSE payload tied to a specific stream and frame."""

    event_type: str  # observation | status | error | end
    stream_id: str
    frame_id: int
    timestamp: float
    labels: list[str]
    detections: list[dict[str, Any]]
    advisory: dict[str, Any]
    message: str = ""
    end_of_stream: bool = False

    def to_json(self) -> str:
        """Serialize event to JSON for SSE transmission."""
        return json.dumps(
            {
                "event_type": self.event_type,
                "stream_id": self.stream_id,
                "frame_id": self.frame_id,
                "timestamp": self.timestamp,
                "labels": self.labels,
                "detections": self.detections,
                "advisory": self.advisory,
                "message": self.message,
                "end_of_stream": self.end_of_stream,
            }
        )


def _put_drop_oldest(q: Queue[Any], item: Any) -> bool:
    """Insert into a bounded queue, dropping the oldest entry if full."""
    dropped = False
    while True:
        try:
            q.put_nowait(item)
            return dropped
        except Full:
            dropped = True
            try:
                q.get_nowait()
            except Empty:
                return dropped


class SubscriberChannel:
    """Bounded per-subscriber event buffer that preserves terminal events even at size=1."""

    def __init__(self, maxsize: int) -> None:
        self.maxsize = max(1, int(maxsize))
        self._cond = threading.Condition()
        self._buffer: deque[StreamEvent] = deque(maxlen=self.maxsize)
        self._terminal_event: StreamEvent | None = None
        self._terminal_delivered = False
        self._closed = False

    def push(self, event: StreamEvent) -> bool:
        """Enqueue event with drop-oldest overflow; returns True if an old event dropped."""
        with self._cond:
            dropped = len(self._buffer) >= self.maxsize
            if event.end_of_stream:
                self._terminal_event = event
                self._terminal_delivered = False
            self._buffer.append(event)
            self._cond.notify_all()
            return dropped

    def close(self, terminal_event: StreamEvent | None = None) -> None:
        """Mark channel closed without displacing queued terminal events."""
        with self._cond:
            if terminal_event is not None and self._terminal_event is None:
                self._terminal_event = terminal_event
            self._closed = True
            self._cond.notify_all()

    def get(self, timeout: float = 0.5) -> StreamEvent | None:
        """Compatibility wrapper returning next StreamEvent or None when closed."""
        event, is_closed = self.pop(timeout=timeout)
        if event is not None:
            return event
        if is_closed:
            return None
        raise Empty

    def pop(self, timeout: float = 0.5) -> tuple[StreamEvent | None, bool]:
        """Retrieve next event or (None, is_closed) on timeout/EOF."""
        with self._cond:
            if not self._buffer and not self._closed:
                self._cond.wait(timeout=timeout)

            if self._buffer:
                ev = self._buffer.popleft()
                if ev.end_of_stream:
                    self._terminal_delivered = True
                return ev, False

            if self._closed:
                if self._terminal_event is not None and not self._terminal_delivered:
                    self._terminal_delivered = True
                    return self._terminal_event, False
                return None, True

            return None, False


class StreamSession:
    """Isolated video inference and streaming session for a single user/tab."""

    def __init__(
        self,
        *,
        stream_id: str,
        owner_session_id: str,
        source: str | int,
        is_live: bool,
        detector: ObjectDetector,
        config: AppConfig,
        capture_factory: Callable[[str | int], Any] = cv2.VideoCapture,
        jpeg_encoder: Callable[[str, np.ndarray, list[int]], tuple[bool, Any]] = cv2.imencode,
    ) -> None:
        self.stream_id = stream_id
        self.owner_session_id = owner_session_id
        self.source = source
        self.is_live = is_live
        self.detector = detector
        self.config = config
        self._capture_factory = capture_factory
        self._jpeg_encoder = jpeg_encoder

        self.created_at = time.time()
        self.last_activity_at = time.monotonic()

        self.cancel_event = threading.Event()
        self.ended_event = threading.Event()
        self._ready_event = threading.Event()
        self._lock = threading.RLock()

        self._status = "initializing"
        self._startup_error: str | None = None
        self._terminal_event: StreamEvent | None = None
        self._frame_queue: Queue[EncodedFramePacket | None] = Queue(
            maxsize=config.frame_queue_size
        )
        self._subscribers: dict[str, SubscriberChannel] = {}
        self._worker_thread: threading.Thread | None = None
        self._active_mjpeg_clients = 0
        self._frame_drops = 0
        self._event_drops = 0

    @property
    def status(self) -> str:
        """Return current session lifecycle state."""
        with self._lock:
            return self._status

    @property
    def frame_drops(self) -> int:
        """Return total dropped frames caused by slow MJPEG consumers."""
        with self._lock:
            return self._frame_drops

    @property
    def event_drops(self) -> int:
        """Return total dropped SSE events caused by slow subscribers."""
        with self._lock:
            return self._event_drops

    def start(self, startup_timeout_sec: float = 5.0) -> tuple[bool, str | None]:
        """Start the dedicated producer worker thread and wait for source validation."""
        with self._lock:
            if self._worker_thread is not None:
                return False, "Stream worker already started."
            self._worker_thread = threading.Thread(
                target=self._run_producer,
                name=f"autonav-stream-{self.stream_id[:8]}",
                daemon=True,
            )
            self._worker_thread.start()

        if not self._ready_event.wait(timeout=startup_timeout_sec):
            self.stop(reason="Timed out waiting for video source initialization.")
            return False, "Timed out opening video source."

        with self._lock:
            if self._startup_error is not None:
                return False, self._startup_error
        return True, None

    def stop(self, reason: str = "Stream stopped by client.") -> None:
        """Signal graceful cancellation and wake all waiting consumers."""
        with self._lock:
            if (
                self._status in {"stopped", "completed", "failed"}
                and self.cancel_event.is_set()
            ):
                return
            self.cancel_event.set()
            if self._status in {"initializing", "running"}:
                self._status = "stopped"

        self._publish_event(
            StreamEvent(
                event_type="status",
                stream_id=self.stream_id,
                frame_id=0,
                timestamp=time.time(),
                labels=[],
                detections=[],
                advisory=evaluate_advisory(
                    None,
                    frame_id=0,
                    camera_available=True,
                    frame_quality_ok=False,
                ).to_dict(),
                message=reason,
                end_of_stream=True,
            )
        )
        _put_drop_oldest(self._frame_queue, None)

    def join(self, timeout: float = 2.0) -> None:
        """Wait for the producer worker thread to exit and release its capture."""
        thread = self._worker_thread
        if (
            thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=timeout)

    def subscribe_events(self) -> tuple[str, SubscriberChannel]:
        """Register an isolated bounded channel for an SSE consumer."""
        sub_id = uuid.uuid4().hex
        channel = SubscriberChannel(maxsize=self.config.event_queue_size)
        with self._lock:
            self._subscribers[sub_id] = channel
            if self.ended_event.is_set():
                channel.close(terminal_event=self._terminal_event)
        return sub_id, channel

    def unsubscribe_events(self, sub_id: str) -> None:
        """Unregister an SSE consumer channel."""
        with self._lock:
            channel = self._subscribers.pop(sub_id, None)
        if channel is not None:
            channel.close()

    def _publish_event(self, event: StreamEvent | None) -> None:
        with self._lock:
            if event is not None and event.end_of_stream:
                self._terminal_event = event
            channels = list(self._subscribers.values())

        if event is None:
            for ch in channels:
                ch.close(terminal_event=self._terminal_event)
            return

        dropped_any = 0
        for ch in channels:
            if ch.push(event):
                dropped_any += 1
        if dropped_any:
            with self._lock:
                self._event_drops += dropped_any

    def _encode_frame(self, frame: np.ndarray) -> bytes | None:
        ok, encoded = self._jpeg_encoder(
            ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.config.jpeg_quality]
        )
        if not ok or encoded is None or getattr(encoded, "size", 0) == 0:
            return None
        return bytes(encoded.tobytes())

    def _emit_terminal_error(
        self,
        *,
        frame_id: int,
        message: str,
        camera_available: bool = True,
        inference_error: str | None = None,
    ) -> None:
        advisory = evaluate_advisory(
            None,
            frame_id=frame_id,
            camera_available=camera_available,
            inference_error=inference_error,
        )
        with self._lock:
            self._status = "failed"
        self._publish_event(
            StreamEvent(
                event_type="error",
                stream_id=self.stream_id,
                frame_id=frame_id,
                timestamp=advisory.timestamp,
                labels=[],
                detections=[],
                advisory=advisory.to_dict(),
                message=message,
                end_of_stream=True,
            )
        )

    def _run_producer(self) -> None:
        cap: Any = None
        frame_id = 0
        consecutive_encode_failures = 0

        try:
            cap = self._capture_factory(self.source)
            if cap is None or not cap.isOpened():
                err_msg = (
                    "Camera device is unavailable or permission was denied."
                    if self.is_live
                    else "Unable to open uploaded video file."
                )
                with self._lock:
                    self._startup_error = err_msg
                self._ready_event.set()
                self._emit_terminal_error(
                    frame_id=0,
                    message=err_msg,
                    camera_available=not self.is_live,
                    inference_error=err_msg if not self.is_live else None,
                )
                return

            expected_frames = (
                int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                if not self.is_live
                else 0
            )

            with self._lock:
                self._status = "running"
            self._ready_event.set()

            frame_interval = (
                (1.0 / self.config.target_playback_fps)
                if (not self.is_live and self.config.target_playback_fps > 0)
                else 0.0
            )

            while not self.cancel_event.is_set():
                loop_start = time.monotonic()

                if (
                    loop_start - self.last_activity_at
                    > self.config.stream_idle_timeout_sec
                ):
                    logger.info(
                        "Stopping idle stream session=%s after timeout.", self.stream_id
                    )
                    self.stop(reason="Stream closed due to inactivity timeout.")
                    break

                ret, frame = cap.read()
                if not ret or frame is None or getattr(frame, "size", 0) == 0:
                    if self.is_live:
                        self._emit_terminal_error(
                            frame_id=frame_id,
                            message="Camera read failed during active stream.",
                            camera_available=False,
                        )
                    elif frame_id == 0:
                        self._emit_terminal_error(
                            frame_id=0,
                            message="Video file contains no decodable frames.",
                            camera_available=True,
                            inference_error="Zero decodable video frames.",
                        )
                    elif (
                        expected_frames >= 10
                        and frame_id < expected_frames - max(3, int(expected_frames * 0.1))
                    ):
                        self._emit_terminal_error(
                            frame_id=frame_id,
                            message="Video decoding terminated prematurely (corrupted or truncated file).",
                            camera_available=True,
                            inference_error="Premature video decode failure.",
                        )
                    else:
                        advisory = evaluate_advisory(
                            None,
                            frame_id=frame_id,
                            camera_available=True,
                            frame_quality_ok=False,
                        )
                        with self._lock:
                            self._status = "completed"
                        self._publish_event(
                            StreamEvent(
                                event_type="end",
                                stream_id=self.stream_id,
                                frame_id=frame_id,
                                timestamp=advisory.timestamp,
                                labels=[],
                                detections=[],
                                advisory=advisory.to_dict(),
                                message="Video playback completed.",
                                end_of_stream=True,
                            )
                        )
                    break

                frame_id += 1
                now_ts = time.time()

                try:
                    inference = self.detector.detect(
                        frame, frame_id=frame_id, timestamp=now_ts
                    )
                    advisory = evaluate_advisory(
                        inference.detections,
                        frame_id=frame_id,
                        timestamp=now_ts,
                        hazard_classes=self.config.hazard_classes,
                        camera_available=True,
                    )
                    output_frame = (
                        inference.annotated_frame
                        if inference.annotated_frame is not None
                        else frame
                    )
                    detections_payload = [d.to_dict() for d in inference.detections]
                    labels_payload = sorted({d.label for d in inference.detections})
                    event_type = "observation"
                    event_msg = ""
                except (InferenceError, ModelLoadError) as exc:
                    logger.error(
                        "Inference error on stream=%s frame=%d: %s",
                        self.stream_id,
                        frame_id,
                        exc,
                    )
                    advisory = evaluate_advisory(
                        None,
                        frame_id=frame_id,
                        timestamp=now_ts,
                        camera_available=True,
                        inference_error="Frame inference failed.",
                    )
                    output_frame = frame
                    detections_payload = []
                    labels_payload = []
                    event_type = "error"
                    event_msg = "Frame inference failed."

                jpeg_bytes = self._encode_frame(output_frame)
                if jpeg_bytes is None:
                    consecutive_encode_failures += 1
                    logger.warning(
                        "JPEG encoding failed on stream=%s frame=%d (consecutive=%d).",
                        self.stream_id,
                        frame_id,
                        consecutive_encode_failures,
                    )
                    self._publish_event(
                        StreamEvent(
                            event_type="error",
                            stream_id=self.stream_id,
                            frame_id=frame_id,
                            timestamp=now_ts,
                            labels=labels_payload,
                            detections=detections_payload,
                            advisory=advisory.to_dict(),
                            message="Frame JPEG encoding failed.",
                            end_of_stream=False,
                        )
                    )
                    if consecutive_encode_failures >= 5:
                        self._emit_terminal_error(
                            frame_id=frame_id,
                            message="Stream stopped after repeated JPEG encoding failures.",
                            camera_available=True,
                            inference_error="Repeated JPEG encoding failures.",
                        )
                        break
                    continue

                consecutive_encode_failures = 0

                packet = EncodedFramePacket(
                    stream_id=self.stream_id,
                    frame_id=frame_id,
                    timestamp=now_ts,
                    jpeg_bytes=jpeg_bytes,
                )
                if _put_drop_oldest(self._frame_queue, packet):
                    with self._lock:
                        self._frame_drops += 1

                self._publish_event(
                    StreamEvent(
                        event_type=event_type,
                        stream_id=self.stream_id,
                        frame_id=frame_id,
                        timestamp=now_ts,
                        labels=labels_payload,
                        detections=detections_payload,
                        advisory=advisory.to_dict(),
                        message=event_msg,
                        end_of_stream=False,
                    )
                )

                if frame_interval > 0:
                    elapsed = time.monotonic() - loop_start
                    remaining = frame_interval - elapsed
                    if remaining > 0:
                        self.cancel_event.wait(timeout=remaining)

        except Exception as exc:  # pragma: no cover - defensive guard
            logger.exception(
                "Unhandled exception in producer thread for stream=%s: %s",
                self.stream_id,
                exc,
            )
            with self._lock:
                self._startup_error = self._startup_error or "Internal stream error."
            self._ready_event.set()
            self._emit_terminal_error(
                frame_id=frame_id,
                message="Stream encountered an internal error.",
                camera_available=True,
                inference_error="Internal stream error.",
            )
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception as exc:
                    logger.warning(
                        "Error releasing capture for stream=%s: %s", self.stream_id, exc
                    )
            self._ready_event.set()
            self.ended_event.set()
            _put_drop_oldest(self._frame_queue, None)
            self._publish_event(None)

    def iter_mjpeg(self) -> Iterator[bytes]:
        """Yield MJPEG multipart frame chunks until stream end or client disconnect."""
        with self._lock:
            self._active_mjpeg_clients += 1
        self.last_activity_at = time.monotonic()

        try:
            while not self.cancel_event.is_set():
                try:
                    packet = self._frame_queue.get(timeout=0.5)
                except Empty:
                    if self.ended_event.is_set():
                        break
                    continue

                if packet is None:
                    break

                self.last_activity_at = time.monotonic()
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + f"X-Frame-ID: {packet.frame_id}\r\n\r\n".encode("ascii")
                    + packet.jpeg_bytes
                    + b"\r\n"
                )
        finally:
            with self._lock:
                self._active_mjpeg_clients = max(0, self._active_mjpeg_clients - 1)
                remaining_viewers = self._active_mjpeg_clients
            if remaining_viewers == 0 and not self.ended_event.is_set():
                logger.info(
                    "MJPEG client disconnected for stream=%s; stopping producer.",
                    self.stream_id,
                )
                self.stop(reason="Video client disconnected.")

    def iter_sse_events(self, channel: str = "events") -> Iterator[str]:
        """Yield SSE formatted messages for 'events', 'labels', or 'navigation' channels."""
        sub_id, sub_channel = self.subscribe_events()
        self.last_activity_at = time.monotonic()
        try:
            while True:
                event, is_closed = sub_channel.pop(timeout=0.5)
                if event is None:
                    if is_closed:
                        break
                    yield ": keepalive\n\n"
                    continue

                self.last_activity_at = time.monotonic()
                if channel == "labels":
                    payload = ", ".join(event.labels) if event.labels else "None"
                    yield f"data: {payload}\n\n"
                elif channel == "navigation":
                    state = event.advisory.get(
                        "state", AdvisoryState.INSUFFICIENT_INFORMATION.value
                    )
                    yield f"data: {state}\n\n"
                else:
                    yield f"event: {event.event_type}\ndata: {event.to_json()}\n\n"

                if event.end_of_stream:
                    break
        finally:
            self.unsubscribe_events(sub_id)


class StreamSessionManager:
    """Thread-safe registry managing isolated stream sessions with atomic capacity reservations."""

    def __init__(
        self,
        config: AppConfig,
        detector: ObjectDetector,
        *,
        capture_factory: Callable[[str | int], Any] = cv2.VideoCapture,
        jpeg_encoder: Callable[[str, np.ndarray, list[int]], tuple[bool, Any]] = cv2.imencode,
    ) -> None:
        self.config = config
        self.detector = detector
        self._capture_factory = capture_factory
        self._jpeg_encoder = jpeg_encoder
        self._lock = threading.RLock()
        self._sessions: dict[str, StreamSession] = {}
        self._owner_active: dict[str, str] = {}
        self._owner_locks: dict[str, threading.Lock] = {}
        self._reservations: set[str] = set()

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
    ) -> tuple[StreamSession | None, str | None]:
        """Atomically reserve capacity, serialize per-owner startup, and launch stream."""
        owner_lock = self._get_owner_lock(owner_session_id)
        with owner_lock:
            reservation_id = uuid.uuid4().hex
            previous_session: StreamSession | None = None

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
                    >= self.config.max_concurrent_sessions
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
                    detector=self.detector,
                    config=self.config,
                    capture_factory=self._capture_factory,
                    jpeg_encoder=self._jpeg_encoder,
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
