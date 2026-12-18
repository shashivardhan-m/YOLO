"""Security utilities: path containment, upload validation, CSRF, rate limiting, and headers."""

from __future__ import annotations

import logging
import os
import secrets
import threading
import time
import uuid
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
from flask import Request, Response, session
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

from autonav.config import AppConfig

logger = logging.getLogger(__name__)


class PathTraversalError(ValueError):
    """Raised when a file path attempts to escape its permitted root directory."""


class MediaValidationError(ValueError):
    """Raised when an uploaded file fails extension, signature, size, or decode checks."""


class UploadSizeError(MediaValidationError):
    """Raised when an uploaded file exceeds configured byte limits."""


@dataclass(frozen=True)
class VideoMetadata:
    """Validated metadata extracted from an uploaded video container."""

    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float


@dataclass(frozen=True)
class UploadRecord:
    """Metadata record for an uploaded video scoped to a browser session."""

    upload_id: str
    stored_filename: str
    original_filename: str
    owner_session_id: str
    path: Path
    created_at: float
    size_bytes: int
    metadata: VideoMetadata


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


def resolve_contained_path(base_dir: Path, filename: str) -> Path:
    """Resolve a single filename inside base_dir, rejecting any traversal attempt.

    Args:
        base_dir: Trusted root upload directory.
        filename: Untrusted filename string.

    Returns:
        Canonical resolved Path inside base_dir.

    Raises:
        PathTraversalError: If filename is empty, contains separators, or escapes base_dir.
    """
    if not filename or not isinstance(filename, str):
        raise PathTraversalError("Empty or invalid filename.")
    if "\x00" in filename:
        raise PathTraversalError("Null byte in filename.")
    if "/" in filename or "\\" in filename or filename in {".", ".."}:
        raise PathTraversalError(f"Invalid path characters in filename: {filename!r}")

    base_resolved = base_dir.resolve()
    candidate = (base_resolved / filename).resolve()

    if not candidate.is_relative_to(base_resolved) or candidate == base_resolved:
        raise PathTraversalError(
            f"Resolved path escapes upload directory: {filename!r}"
        )
    return candidate


def extract_allowed_extension(
    filename: str, allowed_extensions: frozenset[str]
) -> str:
    """Validate and return the lowercase file extension against the allowlist."""
    cleaned = secure_filename(filename)
    if "." not in cleaned:
        raise MediaValidationError("Uploaded file must include a valid extension.")
    ext = cleaned.rsplit(".", 1)[1].lower()
    if ext not in allowed_extensions:
        raise MediaValidationError(
            f"Unsupported file extension '.{ext}'. Allowed: {sorted(allowed_extensions)}"
        )
    return ext


def has_valid_video_signature(header: bytes, ext: str) -> bool:
    """Verify container magic bytes match the declared video extension."""
    if len(header) < 12:
        return False

    ext_lower = ext.lower()
    if ext_lower in {"mp4", "mov"}:
        box_type = header[4:8]
        return box_type in {b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip"}
    if ext_lower == "avi":
        return header[:4] == b"RIFF" and header[8:12] == b"AVI "
    if ext_lower == "mkv":
        return header[:4] == b"\x1a\x45\xdf\xa3"
    return False


def validate_video_file(
    path: Path,
    ext: str,
    config: AppConfig,
    *,
    capture_factory: Callable[[str], Any] = cv2.VideoCapture,
) -> VideoMetadata:
    """Validate container signature, dimensions, duration, and decodability.

    Args:
        path: Path to the saved candidate video file.
        ext: Lowercase validated file extension.
        config: Application configuration containing limits.
        capture_factory: Factory returning an OpenCV-like VideoCapture object.

    Returns:
        VideoMetadata describing the validated video stream.

    Raises:
        MediaValidationError: If validation fails for any reason.
    """
    if not path.exists() or not path.is_file():
        raise MediaValidationError("Uploaded file does not exist on disk.")

    size_bytes = path.stat().st_size
    if size_bytes <= 0:
        raise MediaValidationError("Uploaded file is empty.")
    if size_bytes > config.max_upload_bytes:
        raise UploadSizeError(
            f"Uploaded file exceeds maximum allowed size of {config.max_upload_bytes} bytes."
        )

    with path.open("rb") as handle:
        header = handle.read(32)
    if not has_valid_video_signature(header, ext):
        raise MediaValidationError(
            f"File content does not match a valid .{ext} video container."
        )

    cap = capture_factory(str(path))
    try:
        if cap is None or not cap.isOpened():
            raise MediaValidationError("Unable to open uploaded file as a valid video.")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        ret, first_frame = cap.read()
        if not ret or first_frame is None or getattr(first_frame, "size", 0) == 0:
            raise MediaValidationError("Uploaded video contains no decodable frames.")

        if width <= 0 or height <= 0:
            height, width = first_frame.shape[:2]

        if width <= 0 or height <= 0:
            raise MediaValidationError("Invalid video frame dimensions.")
        if width > config.max_video_width or height > config.max_video_height:
            raise MediaValidationError(
                f"Video resolution {width}x{height} exceeds limit "
                f"{config.max_video_width}x{config.max_video_height}."
            )

        duration_sec = (frame_count / fps) if (fps > 0 and frame_count > 0) else 0.0
        if duration_sec > config.max_video_duration_sec:
            raise MediaValidationError(
                f"Video duration {duration_sec:.1f}s exceeds maximum "
                f"{config.max_video_duration_sec:.1f}s."
            )

        return VideoMetadata(
            width=width,
            height=height,
            fps=fps,
            frame_count=frame_count,
            duration_sec=duration_sec,
        )
    finally:
        if cap is not None:
            cap.release()


class UploadManager:
    """Thread-safe manager for session-isolated UUID uploads and automatic cleanup."""

    def __init__(
        self,
        config: AppConfig,
        *,
        capture_factory: Callable[[str], Any] = cv2.VideoCapture,
    ) -> None:
        self.config = config
        self.upload_dir = config.upload_folder.resolve()
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self._capture_factory = capture_factory
        self._lock = threading.RLock()
        self._records: dict[str, UploadRecord] = {}
        self._filename_index: dict[str, str] = {}

    def save_upload(
        self, file_storage: FileStorage | None, owner_session_id: str
    ) -> UploadRecord:
        """Persist and validate a user-uploaded video with UUID naming and session isolation."""
        self.cleanup_expired_uploads()

        if file_storage is None or not file_storage.filename:
            raise MediaValidationError("No video file was provided.")

        original_name = secure_filename(file_storage.filename)
        if not original_name:
            raise MediaValidationError("Invalid filename.")

        ext = extract_allowed_extension(original_name, self.config.allowed_extensions)
        upload_id = uuid.uuid4().hex
        stored_filename = f"{upload_id}.{ext}"
        target_path = resolve_contained_path(self.upload_dir, stored_filename)

        bytes_written = 0
        chunk_size = 64 * 1024
        try:
            with target_path.open("wb") as out_file:
                while True:
                    chunk = file_storage.stream.read(chunk_size)
                    if not chunk:
                        break
                    bytes_written += len(chunk)
                    if bytes_written > self.config.max_upload_bytes:
                        raise UploadSizeError(
                            f"Uploaded file exceeds maximum allowed size of "
                            f"{self.config.max_upload_bytes} bytes."
                        )
                    out_file.write(chunk)

            metadata = validate_video_file(
                target_path,
                ext,
                self.config,
                capture_factory=self._capture_factory,
            )
        except Exception:
            if target_path.exists():
                try:
                    target_path.unlink()
                except OSError as cleanup_exc:
                    logger.warning(
                        "Failed to remove rejected upload '%s': %s",
                        target_path,
                        cleanup_exc,
                    )
            raise

        record = UploadRecord(
            upload_id=upload_id,
            stored_filename=stored_filename,
            original_filename=original_name,
            owner_session_id=owner_session_id,
            path=target_path,
            created_at=time.time(),
            size_bytes=bytes_written,
            metadata=metadata,
        )

        with self._lock:
            self._records[upload_id] = record
            self._filename_index[stored_filename] = upload_id

        logger.info(
            "Saved validated upload_id=%s (%dx%d, %.1fs, %d bytes) for session=%s.",
            upload_id,
            metadata.width,
            metadata.height,
            metadata.duration_sec,
            bytes_written,
            owner_session_id[:8],
        )
        return record

    def get_authorized_upload(
        self, identifier: str, owner_session_id: str
    ) -> UploadRecord:
        """Retrieve an upload record only if containment and session ownership pass."""
        if not identifier or not isinstance(identifier, str):
            raise PathTraversalError("Invalid upload identifier.")

        # Validate single-segment filename/ID to reject path traversal immediately.
        resolve_contained_path(self.upload_dir, identifier)

        with self._lock:
            upload_id = self._filename_index.get(identifier, identifier)
            record = self._records.get(upload_id)

        if record is None:
            raise FileNotFoundError(f"Uploaded video not found: {identifier!r}")

        if record.owner_session_id != owner_session_id:
            raise PermissionError(
                "Unauthorized access: uploaded video belongs to another session."
            )

        resolved = resolve_contained_path(self.upload_dir, record.stored_filename)
        if not resolved.exists():
            with self._lock:
                self._records.pop(record.upload_id, None)
                self._filename_index.pop(record.stored_filename, None)
            raise FileNotFoundError("Uploaded video is no longer available.")

        return record

    def cleanup_expired_uploads(self, now: float | None = None) -> int:
        """Delete managed temporary uploads whose TTL has expired."""
        current = time.time() if now is None else now
        removed = 0
        with self._lock:
            expired_ids = [
                uid
                for uid, rec in self._records.items()
                if (current - rec.created_at) > self.config.upload_ttl_seconds
            ]
            for uid in expired_ids:
                rec = self._records.pop(uid)
                self._filename_index.pop(rec.stored_filename, None)
                try:
                    if rec.path.exists():
                        rec.path.unlink()
                    removed += 1
                except OSError as exc:
                    logger.warning(
                        "Failed to clean expired upload '%s': %s", rec.path, exc
                    )
        if removed:
            logger.info("Cleaned up %d expired managed upload(s).", removed)
        return removed

    def cleanup_all_managed(self) -> int:
        """Delete all managed uploads tracked by this manager (e.g., on shutdown)."""
        removed = 0
        with self._lock:
            records = list(self._records.values())
            self._records.clear()
            self._filename_index.clear()
        for rec in records:
            try:
                if rec.path.exists():
                    rec.path.unlink()
                removed += 1
            except OSError as exc:
                logger.warning("Failed to remove managed upload '%s': %s", rec.path, exc)
        return removed


class RateLimiter:
    """Thread-safe in-memory sliding-window rate limiter."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._events: dict[tuple[str, str], deque[float]] = defaultdict(deque)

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
            timestamps = self._events[composite]
            while timestamps and timestamps[0] <= cutoff:
                timestamps.popleft()

            if len(timestamps) >= max_requests:
                retry_after = max(0.0, window_sec - (current - timestamps[0]))
                return False, retry_after

            timestamps.append(current)
            return True, 0.0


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


def get_client_identifier(req: Request) -> str:
    """Derive a stable identifier for rate limiting without trusting spoofed headers."""
    client_id = session.get("client_id")
    remote = req.remote_addr or "unknown"
    if isinstance(client_id, str) and client_id:
        return f"{remote}:{client_id}"
    return remote


def safe_error_payload(message: str, code: str) -> dict[str, Any]:
    """Build a standardized, non-leaking JSON error payload."""
    return {"ok": False, "error": message, "code": code}


def os_safe_unlink(path: Path) -> None:
    """Unlink a path safely if it exists."""
    try:
        if path.exists():
            os.unlink(path)
    except OSError as exc:
        logger.warning("Failed to unlink '%s': %s", path, exc)
