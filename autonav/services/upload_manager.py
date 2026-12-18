"""Upload validation, UUID storage, session authorization, and TTL cleanup service."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

from autonav.config import AppConfig
from autonav.utils.validators import (
    MediaValidationError,
    PathTraversalError,
    UploadSizeError,
    extract_allowed_extension,
    resolve_contained_path,
)

logger = logging.getLogger(__name__)

_MANAGED_UPLOAD_RE = re.compile(r"^[0-9a-f]{32}\.[a-z0-9]+$")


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


def os_safe_unlink(path: Path) -> None:
    """Unlink a path safely if it exists."""
    try:
        if path.exists():
            os.unlink(path)
    except OSError as exc:
        logger.warning("Failed to unlink '%s': %s", path, exc)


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
    """Validate container signature, dimensions, duration, and decodability."""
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

        raw_width = float(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        raw_height = float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        raw_frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        width = int(raw_width) if math.isfinite(raw_width) else 0
        height = int(raw_height) if math.isfinite(raw_height) else 0
        fps = raw_fps if math.isfinite(raw_fps) else 0.0
        frame_count = int(raw_frames) if math.isfinite(raw_frames) else 0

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
        if not math.isfinite(duration_sec) or duration_sec > config.max_video_duration_sec:
            raise MediaValidationError(
                f"Video duration exceeds maximum {config.max_video_duration_sec:.1f}s."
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
        active_paths_provider: Callable[[], set[Path]] | None = None,
    ) -> None:
        self.config = config
        self.upload_dir = config.upload_folder.resolve()
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self._meta_dir = self.upload_dir / ".autonav_meta"
        self._capture_factory = capture_factory
        self._active_paths_provider = active_paths_provider
        self._lock = threading.RLock()
        self._records: dict[str, UploadRecord] = {}
        self._filename_index: dict[str, str] = {}
        self._cleanup_stop = threading.Event()
        self._cleanup_thread: threading.Thread | None = None

    def set_active_paths_provider(self, provider: Callable[[], set[Path]]) -> None:
        """Register callback returning paths of videos currently being streamed."""
        with self._lock:
            self._active_paths_provider = provider

    def start_periodic_cleanup(self) -> None:
        """Start background daemon thread that periodically removes expired uploads."""
        with self._lock:
            if self._cleanup_thread is not None and self._cleanup_thread.is_alive():
                return
            self._cleanup_stop.clear()
            self._cleanup_thread = threading.Thread(
                target=self._cleanup_loop,
                name="autonav-upload-cleanup",
                daemon=True,
            )
            self._cleanup_thread.start()

    def stop_periodic_cleanup(self, timeout: float = 2.0) -> None:
        """Stop the background upload cleanup thread cleanly."""
        self._cleanup_stop.set()
        thread = self._cleanup_thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=timeout)

    def _cleanup_loop(self) -> None:
        while not self._cleanup_stop.wait(timeout=self.config.upload_cleanup_interval_sec):
            try:
                self.cleanup_expired_uploads()
            except Exception as exc:  # pragma: no cover
                logger.warning("Background upload cleanup failed: %s", exc)

    def _get_protected_paths(self) -> set[Path]:
        provider = self._active_paths_provider
        if provider is None:
            return set()
        try:
            return {p.resolve() for p in provider()}
        except Exception:
            return set()

    def _write_sidecar(self, record: UploadRecord) -> None:
        self._meta_dir.mkdir(parents=True, exist_ok=True)
        meta_path = self._meta_dir / f"{record.upload_id}.json"
        payload = {
            "upload_id": record.upload_id,
            "stored_filename": record.stored_filename,
            "created_at": record.created_at,
        }
        try:
            meta_path.write_text(json.dumps(payload), encoding="utf-8")
        except OSError as exc:
            logger.warning("Failed to write upload metadata '%s': %s", meta_path, exc)

    def _remove_sidecar(self, upload_id: str) -> None:
        meta_path = self._meta_dir / f"{upload_id}.json"
        os_safe_unlink(meta_path)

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
            os_safe_unlink(target_path)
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
            self._write_sidecar(record)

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
                self._remove_sidecar(record.upload_id)
            raise FileNotFoundError("Uploaded video is no longer available.")

        return record

    def cleanup_expired_uploads(self, now: float | None = None) -> int:
        """Delete expired managed uploads and orphaned UUID uploads after restarts."""
        current = time.time() if now is None else now
        protected = self._get_protected_paths()
        removed = 0

        with self._lock:
            expired_ids = [
                uid
                for uid, rec in self._records.items()
                if (current - rec.created_at) > self.config.upload_ttl_seconds
                and rec.path.resolve() not in protected
            ]
            for uid in expired_ids:
                rec = self._records.pop(uid)
                self._filename_index.pop(rec.stored_filename, None)
                if rec.path.exists():
                    os_safe_unlink(rec.path)
                    removed += 1
                self._remove_sidecar(uid)

            if self._meta_dir.exists():
                for meta_file in self._meta_dir.glob("*.json"):
                    uid = meta_file.stem
                    if uid in self._records:
                        continue
                    try:
                        meta = json.loads(meta_file.read_text(encoding="utf-8"))
                        created_at = float(meta.get("created_at", meta_file.stat().st_mtime))
                        stored_name = str(meta.get("stored_filename", ""))
                    except Exception:
                        created_at = meta_file.stat().st_mtime
                        stored_name = ""

                    if (current - created_at) <= self.config.upload_ttl_seconds:
                        continue

                    if stored_name:
                        try:
                            orphan_path = resolve_contained_path(
                                self.upload_dir, stored_name
                            )
                            if orphan_path.resolve() in protected:
                                continue
                            if orphan_path.exists():
                                os_safe_unlink(orphan_path)
                                removed += 1
                        except PathTraversalError:
                            pass
                    os_safe_unlink(meta_file)

            for entry in self.upload_dir.iterdir():
                if not entry.is_file():
                    continue
                if not _MANAGED_UPLOAD_RE.match(entry.name):
                    continue
                if entry.name in self._filename_index:
                    continue
                if entry.resolve() in protected:
                    continue
                try:
                    age = current - entry.stat().st_mtime
                except OSError:
                    continue
                if age > self.config.upload_ttl_seconds:
                    os_safe_unlink(entry)
                    removed += 1

        if removed:
            logger.info("Cleaned up %d expired/orphaned managed upload(s).", removed)
        return removed

    def cleanup_all_managed(self) -> int:
        """Delete all managed uploads tracked by this manager."""
        removed = 0
        with self._lock:
            records = list(self._records.values())
            self._records.clear()
            self._filename_index.clear()
        for rec in records:
            if rec.path.exists():
                os_safe_unlink(rec.path)
                removed += 1
            self._remove_sidecar(rec.upload_id)
        return removed
