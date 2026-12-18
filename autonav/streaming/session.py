"""Isolated video inference and streaming session for a single client."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from queue import Empty, Queue
from typing import Any

import cv2
import numpy as np

from autonav.advisory.evaluator import AdvisoryState, evaluate_advisory
from autonav.config import AppConfig
from autonav.perception.depth_estimator import BaseDepthEstimator
from autonav.perception.detector import (
    BaseObjectDetector,
    InferenceError,
    ModelLoadError,
)
from autonav.perception.segmentation import BaseRoadSegmenter
from autonav.perception.traffic_signal import TrafficSignalClassifier
from autonav.streaming.events import (
    EncodedFramePacket,
    StreamEvent,
    SubscriberChannel,
    _put_drop_oldest,
)
from autonav.streaming.producer import FramePerceptionPipeline

logger = logging.getLogger(__name__)


class StreamSession:
    """Isolated video inference and streaming session for a single user/tab."""

    def __init__(
        self,
        *,
        stream_id: str,
        owner_session_id: str,
        source: str | int,
        is_live: bool,
        detector: BaseObjectDetector,
        config: AppConfig,
        capture_factory: Callable[[str | int], Any] = cv2.VideoCapture,
        jpeg_encoder: Callable[[str, np.ndarray, list[int]], tuple[bool, Any]] = cv2.imencode,
        segmenter: BaseRoadSegmenter | None = None,
        depth_estimator: BaseDepthEstimator | None = None,
        signal_classifier: TrafficSignalClassifier | None = None,
        show_segmentation_overlay: bool = True,
        show_depth_inset: bool = False,
    ) -> None:
        self.stream_id = stream_id
        self.owner_session_id = owner_session_id
        self.source = source
        self.is_live = is_live
        self.detector = detector
        self.config = config
        self._capture_factory = capture_factory
        self._jpeg_encoder = jpeg_encoder

        self.pipeline = FramePerceptionPipeline(
            config,
            detector,
            segmenter=segmenter,
            depth_estimator=depth_estimator,
            signal_classifier=signal_classifier,
            show_segmentation_overlay=show_segmentation_overlay,
            show_depth_inset=show_depth_inset,
        )

        self.created_at = time.time()
        self.last_activity_at = time.monotonic()

        self.cancel_event = threading.Event()
        self.pause_event = threading.Event()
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
        self._history: list[dict[str, Any]] = []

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

    def pause(self) -> None:
        """Pause frame reading/inference without releasing capture."""
        self.pause_event.set()
        with self._lock:
            if self._status == "running":
                self._status = "paused"

    def resume(self) -> None:
        """Resume paused video stream."""
        self.pause_event.clear()
        with self._lock:
            if self._status == "paused":
                self._status = "running"

    def history_snapshot(self) -> list[dict[str, Any]]:
        """Return recorded per-frame analysis summaries for export."""
        with self._lock:
            return list(self._history)

    def telemetry_snapshot(self) -> dict[str, Any]:
        """Return live queue, drop, and pipeline latency metrics."""
        with self._lock:
            return {
                "stream_id": self.stream_id,
                "status": self._status,
                "is_live": self.is_live,
                "frame_queue_depth": self._frame_queue.qsize(),
                "frame_queue_max": self.config.frame_queue_size,
                "frame_drops": self._frame_drops,
                "event_drops": self._event_drops,
                "subscribers": len(self._subscribers),
                "pipeline": self.pipeline.metrics_summary(),
            }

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
            self.pause_event.clear()
            self.cancel_event.set()
            if self._status in {"initializing", "running", "paused"}:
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
                if self.pause_event.is_set():
                    self.cancel_event.wait(timeout=0.05)
                    self.last_activity_at = time.monotonic()
                    continue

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
                        and frame_id
                        < expected_frames - max(3, int(expected_frames * 0.1))
                    ):
                        self._emit_terminal_error(
                            frame_id=frame_id,
                            message=(
                                "Video decoding terminated prematurely "
                                "(corrupted or truncated file)."
                            ),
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
                                metrics=self.pipeline.metrics_summary(),
                            )
                        )
                    break

                frame_id += 1
                now_ts = time.time()

                try:
                    processed = self.pipeline.process_frame(
                        frame, frame_id=frame_id, timestamp=now_ts
                    )
                    advisory_dict = processed.advisory.to_dict()
                    output_frame = processed.annotated_frame
                    detections_payload = [d.to_dict() for d in processed.detections]
                    labels_payload = sorted({d.label for d in processed.detections})
                    event_type = "observation"
                    event_msg = ""
                    metrics_payload = self.pipeline.metrics_summary()
                    with self._lock:
                        if len(self._history) < 2000:
                            self._history.append(
                                {
                                    "frame_id": frame_id,
                                    "timestamp": now_ts,
                                    "state": processed.advisory.state.value,
                                    "labels": labels_payload,
                                    "object_count": len(processed.detections),
                                    "inference_time_ms": processed.inference_time_ms,
                                }
                            )
                except (InferenceError, ModelLoadError) as exc:
                    logger.error(
                        "Inference error on stream=%s frame=%d: %s",
                        self.stream_id,
                        frame_id,
                        exc,
                    )
                    advisory_dict = evaluate_advisory(
                        None,
                        frame_id=frame_id,
                        timestamp=now_ts,
                        camera_available=True,
                        inference_error="Frame inference failed.",
                    ).to_dict()
                    output_frame = frame
                    detections_payload = []
                    labels_payload = []
                    event_type = "error"
                    event_msg = "Frame inference failed."
                    metrics_payload = None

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
                            advisory=advisory_dict,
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
                        advisory=advisory_dict,
                        message=event_msg,
                        end_of_stream=False,
                        metrics=metrics_payload,
                    )
                )

                if frame_interval > 0:
                    elapsed = time.monotonic() - loop_start
                    remaining = frame_interval - elapsed
                    if remaining > 0:
                        self.cancel_event.wait(timeout=remaining)

        except Exception as exc:  # pragma: no cover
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
