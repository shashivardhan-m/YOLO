"""Session identity, CSRF tokens, rate limiting, and defensive HTTP headers."""

from __future__ import annotations

import secrets
import threading
import time
import uuid
from collections import defaultdict, deque
from typing import Any

from flask import Request, Response, session


def get_or_create_client_session_id() -> str:
    """Return the current Flask session's unique client ID, creating one if absent."""
    client_id = session.get("client_id")
    if not isinstance(client_id, str) or not client_id:
        client_id = uuid.uuid4().hex
        session["client_id"] = client_id
    return client_id


def get_or_create_csrf_token() -> str:
    """Return the current session's CSRF token, creating one if absent."""
    token = session.get("_csrf_token")
    if not isinstance(token, str) or not token:
        token = secrets.token_urlsafe(32)
        session["_csrf_token"] = token
    return token


def validate_csrf_token(req: Request) -> bool:
    """Validate CSRF token from request header or form payload against session token."""
    expected = session.get("_csrf_token")
    if not isinstance(expected, str) or not expected:
        return False
    provided = req.headers.get("X-CSRF-Token") or req.form.get("csrf_token") or ""
    if not isinstance(provided, str) or not provided:
        return False
    return secrets.compare_digest(expected, provided)


def is_local_request(req: Request) -> bool:
    """Return True if the request originates from loopback/local host."""
    remote = (req.remote_addr or "").strip()
    return remote in {"", "127.0.0.1", "::1", "localhost"}


def get_client_identifier(req: Request) -> str:
    """Derive a stable identifier for rate limiting without trusting spoofed headers."""
    client_id = session.get("client_id")
    remote = req.remote_addr or "unknown"
    if isinstance(client_id, str) and client_id:
        return f"{remote}:{client_id}"
    return remote


def apply_security_headers(response: Response, *, no_store: bool = False) -> Response:
    """Attach defensive HTTP security headers to outgoing Flask responses."""
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault(
        "Permissions-Policy", "camera=(self), microphone=(), geolocation=()"
    )
    response.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'self'; "
        "script-src 'self' 'unsafe-inline'; "
        "style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data: blob:; "
        "connect-src 'self'; "
        "object-src 'none'; "
        "frame-ancestors 'none'; "
        "base-uri 'self'; "
        "form-action 'self'",
    )
    if no_store:
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
    return response


def safe_error_payload(message: str, code: str) -> dict[str, Any]:
    """Build a standardized, non-leaking JSON error payload."""
    return {"ok": False, "error": message, "code": code}


class RateLimiter:
    """Thread-safe bounded in-memory sliding-window rate limiter."""

    def __init__(self, max_keys: int = 4096) -> None:
        self._max_keys = max(10, int(max_keys))
        self._lock = threading.Lock()
        self._events: dict[tuple[str, str], deque[float]] = defaultdict(deque)
        self._last_seen: dict[tuple[str, str], float] = {}

    def tracked_key_count(self) -> int:
        """Return number of keys currently held in memory."""
        with self._lock:
            return len(self._events)

    def check_and_record(
        self,
        key: str,
        bucket: str,
        max_requests: int,
        window_sec: float,
        *,
        now: float | None = None,
    ) -> tuple[bool, float]:
        """Record an attempt if below threshold; otherwise return retry-after seconds."""
        current = time.monotonic() if now is None else now
        cutoff = current - window_sec
        composite = (key, bucket)

        with self._lock:
            if len(self._events) >= self._max_keys and composite not in self._events:
                self._evict_locked(cutoff)

            timestamps = self._events[composite]
            while timestamps and timestamps[0] <= cutoff:
                timestamps.popleft()

            self._last_seen[composite] = current

            if len(timestamps) >= max_requests:
                retry_after = max(0.0, window_sec - (current - timestamps[0]))
                return False, retry_after

            timestamps.append(current)
            return True, 0.0

    def _evict_locked(self, cutoff: float) -> None:
        stale = [k for k, dq in self._events.items() if not dq or dq[-1] <= cutoff]
        for k in stale:
            self._events.pop(k, None)
            self._last_seen.pop(k, None)

        while len(self._events) >= self._max_keys and self._last_seen:
            oldest_key = min(self._last_seen, key=self._last_seen.get)  # type: ignore[arg-type]
            self._events.pop(oldest_key, None)
            self._last_seen.pop(oldest_key, None)
