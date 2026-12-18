"""Streaming packet, SSE event, and bounded subscriber channel primitives."""

from __future__ import annotations

import json
import threading
from collections import deque
from dataclasses import dataclass
from queue import Empty, Full, Queue
from typing import Any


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
    metrics: dict[str, Any] | None = None

    def to_json(self) -> str:
        """Serialize event to JSON for SSE transmission."""
        payload: dict[str, Any] = {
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
        if self.metrics is not None:
            payload["metrics"] = self.metrics
        return json.dumps(payload)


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
    """Bounded per-subscriber event buffer preserving terminal events even at size=1."""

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
