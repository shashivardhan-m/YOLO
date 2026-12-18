"""Security tests for upload validation, containment, access control, CSRF, and rate limiting."""

from __future__ import annotations

import io
import time
from pathlib import Path

import pytest
from werkzeug.datastructures import FileStorage

from autonav.config import AppConfig
from autonav.security import (
    MediaValidationError,
    PathTraversalError,
    RateLimiter,
    UploadManager,
    UploadSizeError,
    resolve_contained_path,
)
from tests.conftest import FakeCapture, create_valid_mp4_file, make_blank_frame


def test_upload_directory_containment_blocks_traversal(tmp_path: Path) -> None:
    base = tmp_path / "uploads"
    base.mkdir()

    for bad_name in ("../secret.mp4", "..\\secret.mp4", "/etc/passwd", "sub/file.mp4", "", "a\x00b.mp4", "."):
        with pytest.raises(PathTraversalError):
            resolve_contained_path(base, bad_name)

    good = resolve_contained_path(base, "safe_video.mp4")
    assert good.parent == base.resolve()


def test_invalid_and_spoofed_video_uploads_rejected(test_config: AppConfig) -> None:
    manager = UploadManager(test_config)

    # Disallowed extension
    bad_ext = FileStorage(stream=io.BytesIO(b"hello"), filename="script.exe")
    with pytest.raises(MediaValidationError, match="Unsupported file extension"):
        manager.save_upload(bad_ext, "session-a")

    # Spoofed .mp4 containing HTML/text instead of MP4 container
    spoofed = FileStorage(
        stream=io.BytesIO(b"<html><body>not a video</body></html>"),
        filename="malicious.mp4",
    )
    with pytest.raises(MediaValidationError, match="valid .mp4 video container"):
        manager.save_upload(spoofed, "session-a")
    assert list(test_config.upload_folder.iterdir()) == []


def test_oversized_video_upload_rejected_and_cleaned(tmp_path: Path) -> None:
    small_cfg = AppConfig.from_env(
        overrides={
            "testing": True,
            "upload_folder": tmp_path / "uploads",
            "max_upload_bytes": 100,
        }
    )
    manager = UploadManager(small_cfg)
    oversized = FileStorage(
        stream=io.BytesIO(b"\x00\x00\x00\x18ftypmp42" + b"A" * 500),
        filename="big.mp4",
    )
    with pytest.raises(UploadSizeError, match="exceeds maximum allowed size"):
        manager.save_upload(oversized, "session-a")
    assert list(small_cfg.upload_folder.iterdir()) == []


def test_video_duration_and_resolution_limits_enforced(tmp_path: Path) -> None:
    cfg = AppConfig.from_env(
        overrides={
            "testing": True,
            "upload_folder": tmp_path / "uploads",
            "max_video_duration_sec": 10.0,
            "max_video_width": 1280,
            "max_video_height": 720,
        }
    )
    fake_mp4_header = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00"

    # Duration exceeded (600 frames / 30 fps = 20s > 10s)
    long_manager = UploadManager(
        cfg,
        capture_factory=lambda _p: FakeCapture(
            opened=True,
            frames=[make_blank_frame(640, 480)],
            width=640,
            height=480,
            fps=30.0,
            frame_count=600,
        ),
    )
    with pytest.raises(MediaValidationError, match="duration"):
        long_manager.save_upload(
            FileStorage(stream=io.BytesIO(fake_mp4_header), filename="long.mp4"),
            "session-a",
        )

    # Resolution exceeded (3840x2160 > 1280x720)
    hd_manager = UploadManager(
        cfg,
        capture_factory=lambda _p: FakeCapture(
            opened=True,
            frames=[make_blank_frame(640, 480)],
            width=3840,
            height=2160,
            fps=30.0,
            frame_count=60,
        ),
    )
    with pytest.raises(MediaValidationError, match="resolution"):
        hd_manager.save_upload(
            FileStorage(stream=io.BytesIO(fake_mp4_header), filename="4k.mp4"),
            "session-a",
        )


def test_valid_upload_uuid_storage_session_isolation_and_ttl_cleanup(
    tmp_path: Path, test_config: AppConfig
) -> None:
    sample_mp4 = create_valid_mp4_file(tmp_path / "source.mp4", num_frames=3)
    # Create an unrelated pre-existing file in upload_folder to verify cleanup preserves it
    preexisting = test_config.upload_folder / "existing_dataset_clip.mp4"
    preexisting.write_bytes(b"user-data")

    manager = UploadManager(test_config)
    with sample_mp4.open("rb") as fh:
        record = manager.save_upload(
            FileStorage(stream=fh, filename="../../my unsafe video.mp4"),
            owner_session_id="session-owner",
        )

    assert record.stored_filename.endswith(".mp4")
    assert "unsafe" not in record.stored_filename
    assert record.path.exists()

    # Owner can access
    authorized = manager.get_authorized_upload(record.stored_filename, "session-owner")
    assert authorized.upload_id == record.upload_id

    # Another session is denied
    with pytest.raises(PermissionError, match="Unauthorized"):
        manager.get_authorized_upload(record.stored_filename, "session-attacker")

    # TTL cleanup removes expired managed upload, preserves pre-existing file
    removed = manager.cleanup_expired_uploads(
        now=time.time() + test_config.upload_ttl_seconds + 10.0
    )
    assert removed == 1
    assert not record.path.exists()
    assert preexisting.exists()


def test_rate_limiter_enforces_window() -> None:
    limiter = RateLimiter()
    assert limiter.check_and_record("user1", "upload", 2, 60.0, now=100.0)[0] is True
    assert limiter.check_and_record("user1", "upload", 2, 60.0, now=105.0)[0] is True
    allowed, retry = limiter.check_and_record("user1", "upload", 2, 60.0, now=110.0)
    assert allowed is False
    assert retry > 0.0
    # After window expires
    assert limiter.check_and_record("user1", "upload", 2, 60.0, now=161.0)[0] is True
