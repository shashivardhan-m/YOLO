"""Centralized, environment-driven configuration for AutoNav AI."""

from __future__ import annotations

import logging
import os
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

DEFAULT_ALLOWED_CLASSES: tuple[str, ...] = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "train",
    "truck",
    "traffic light",
    "stop sign",
)

DEFAULT_HAZARD_CLASSES: tuple[str, ...] = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "train",
    "truck",
    "stop sign",
)

DEFAULT_ALLOWED_EXTENSIONS: frozenset[str] = frozenset({"mp4", "avi", "mov", "mkv"})


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(value: str | None, default: int, *, min_value: int = 1) -> int:
    if value is None or not value.strip():
        return default
    parsed = int(value)
    if parsed < min_value:
        raise ValueError(f"Expected integer >= {min_value}, got {parsed}")
    return parsed


def _parse_float(
    value: str | None,
    default: float,
    *,
    min_value: float = 0.0,
    max_value: float | None = None,
    exclusive_min: bool = False,
) -> float:
    if value is None or not value.strip():
        return default
    parsed = float(value)
    if exclusive_min and parsed <= min_value:
        raise ValueError(f"Expected float > {min_value}, got {parsed}")
    if not exclusive_min and parsed < min_value:
        raise ValueError(f"Expected float >= {min_value}, got {parsed}")
    if max_value is not None and parsed > max_value:
        raise ValueError(f"Expected float <= {max_value}, got {parsed}")
    return parsed


def _parse_csv(value: str | None, default: tuple[str, ...]) -> tuple[str, ...]:
    if value is None or not value.strip():
        return default
    items = tuple(part.strip() for part in value.split(",") if part.strip())
    if not items:
        raise ValueError("Configured class list cannot be empty.")
    return items


@dataclass(frozen=True)
class AppConfig:
    """Immutable application configuration."""

    secret_key: str
    debug: bool
    testing: bool
    host: str
    port: int
    log_level: str

    model_path: Path
    allowed_classes: tuple[str, ...]
    hazard_classes: tuple[str, ...]
    confidence_threshold: float
    iou_threshold: float
    inference_imgsz: int
    device: str

    upload_folder: Path
    allowed_extensions: frozenset[str]
    max_upload_bytes: int
    max_video_duration_sec: float
    max_video_width: int
    max_video_height: int
    upload_ttl_seconds: float

    allow_live_camera: bool
    camera_index: int
    frame_queue_size: int
    event_queue_size: int
    jpeg_quality: int
    stream_idle_timeout_sec: float
    target_playback_fps: float
    max_concurrent_sessions: int

    csrf_enabled: bool
    rate_limit_window_sec: float
    rate_limit_upload_max: int
    rate_limit_stream_max: int

    @classmethod
    def from_env(cls, overrides: dict[str, Any] | None = None) -> AppConfig:
        """Build configuration from environment variables and optional overrides.

        Args:
            overrides: Optional dictionary of explicit field overrides (useful for tests).

        Returns:
            Validated AppConfig instance.
        """
        load_dotenv(override=False)

        testing = _parse_bool(os.getenv("AUTONAV_TESTING"), False)
        secret_key = os.getenv("AUTONAV_SECRET_KEY") or os.getenv("FLASK_SECRET_KEY")
        if not secret_key:
            secret_key = secrets.token_hex(32)
            if not testing:
                logger.warning(
                    "AUTONAV_SECRET_KEY is not set; generated an ephemeral secret key."
                )

        max_upload_mb = _parse_float(
            os.getenv("AUTONAV_MAX_UPLOAD_MB"),
            100.0,
            min_value=0.0,
            exclusive_min=True,
        )

        config_data: dict[str, Any] = {
            "secret_key": secret_key,
            "debug": _parse_bool(os.getenv("AUTONAV_DEBUG"), False),
            "testing": testing,
            "host": os.getenv("AUTONAV_HOST", "127.0.0.1"),
            "port": _parse_int(os.getenv("AUTONAV_PORT"), 5000, min_value=1),
            "log_level": os.getenv("AUTONAV_LOG_LEVEL", "INFO"),
            "model_path": Path(os.getenv("AUTONAV_MODEL_PATH", "yolov8n.pt")),
            "allowed_classes": _parse_csv(
                os.getenv("AUTONAV_ALLOWED_CLASSES"), DEFAULT_ALLOWED_CLASSES
            ),
            "hazard_classes": _parse_csv(
                os.getenv("AUTONAV_HAZARD_CLASSES"), DEFAULT_HAZARD_CLASSES
            ),
            "confidence_threshold": _parse_float(
                os.getenv("AUTONAV_CONF_THRESHOLD"),
                0.35,
                min_value=0.0,
                max_value=1.0,
                exclusive_min=True,
            ),
            "iou_threshold": _parse_float(
                os.getenv("AUTONAV_IOU_THRESHOLD"),
                0.45,
                min_value=0.0,
                max_value=1.0,
                exclusive_min=True,
            ),
            "inference_imgsz": _parse_int(
                os.getenv("AUTONAV_IMGSZ"), 640, min_value=32
            ),
            "device": os.getenv("AUTONAV_DEVICE", "auto").strip() or "auto",
            "upload_folder": Path(os.getenv("AUTONAV_UPLOAD_FOLDER", "uploads")),
            "allowed_extensions": DEFAULT_ALLOWED_EXTENSIONS,
            "max_upload_bytes": int(max_upload_mb * 1024 * 1024),
            "max_video_duration_sec": _parse_float(
                os.getenv("AUTONAV_MAX_VIDEO_DURATION_SEC"),
                300.0,
                min_value=0.0,
                exclusive_min=True,
            ),
            "max_video_width": _parse_int(
                os.getenv("AUTONAV_MAX_VIDEO_WIDTH"), 3840, min_value=16
            ),
            "max_video_height": _parse_int(
                os.getenv("AUTONAV_MAX_VIDEO_HEIGHT"), 2160, min_value=16
            ),
            "upload_ttl_seconds": _parse_float(
                os.getenv("AUTONAV_UPLOAD_TTL_SEC"), 3600.0, min_value=1.0
            ),
            "allow_live_camera": _parse_bool(
                os.getenv("AUTONAV_ALLOW_LIVE_CAMERA"), True
            ),
            "camera_index": _parse_int(
                os.getenv("AUTONAV_CAMERA_INDEX"), 0, min_value=0
            ),
            "frame_queue_size": _parse_int(
                os.getenv("AUTONAV_FRAME_QUEUE_SIZE"), 4, min_value=1
            ),
            "event_queue_size": _parse_int(
                os.getenv("AUTONAV_EVENT_QUEUE_SIZE"), 32, min_value=1
            ),
            "jpeg_quality": _parse_int(
                os.getenv("AUTONAV_JPEG_QUALITY"), 85, min_value=10
            ),
            "stream_idle_timeout_sec": _parse_float(
                os.getenv("AUTONAV_STREAM_IDLE_TIMEOUT_SEC"), 300.0, min_value=1.0
            ),
            "target_playback_fps": _parse_float(
                os.getenv("AUTONAV_TARGET_FPS"), 30.0, min_value=0.0
            ),
            "max_concurrent_sessions": _parse_int(
                os.getenv("AUTONAV_MAX_CONCURRENT_SESSIONS"), 8, min_value=1
            ),
            "csrf_enabled": _parse_bool(os.getenv("AUTONAV_CSRF_ENABLED"), True),
            "rate_limit_window_sec": _parse_float(
                os.getenv("AUTONAV_RATE_LIMIT_WINDOW_SEC"), 60.0, min_value=1.0
            ),
            "rate_limit_upload_max": _parse_int(
                os.getenv("AUTONAV_RATE_LIMIT_UPLOAD_MAX"), 15, min_value=1
            ),
            "rate_limit_stream_max": _parse_int(
                os.getenv("AUTONAV_RATE_LIMIT_STREAM_MAX"), 30, min_value=1
            ),
        }

        if overrides:
            for key, value in overrides.items():
                if key in {"model_path", "upload_folder"} and not isinstance(
                    value, Path
                ):
                    value = Path(value)
                elif key in {"allowed_classes", "hazard_classes"} and not isinstance(
                    value, tuple
                ):
                    value = tuple(value)
                elif key == "allowed_extensions" and not isinstance(value, frozenset):
                    value = frozenset(value)
                config_data[key] = value

        return cls(**config_data)
