"""Shared test fixtures and fake OpenCV/YOLO helpers for AutoNav AI tests."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from autonav.config import AppConfig

COCO_SAMPLE_NAMES: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    6: "train",
    7: "truck",
    9: "traffic light",
    11: "stop sign",
    24: "backpack",
}


class FakeBoxes:
    """Mock Ultralytics Boxes container."""

    def __init__(
        self,
        xyxy: list[list[float]],
        cls: list[int | float],
        conf: list[float],
    ) -> None:
        self.xyxy = np.array(xyxy, dtype=float)
        self.cls = np.array(cls, dtype=float)
        self.conf = np.array(conf, dtype=float)


@dataclass
class FakeResult:
    """Mock Ultralytics Result object."""

    boxes: FakeBoxes | None


class FakeYOLO:
    """Configurable fake YOLO model matching Ultralytics predict() interface."""

    def __init__(
        self,
        names: Any = None,
        detections_per_call: list[list[tuple[list[float], int, float]]] | None = None,
        raise_on_predict: Exception | None = None,
        raw_result_override: Any = None,
    ) -> None:
        self.names = COCO_SAMPLE_NAMES if names is None else names
        self.detections_per_call = detections_per_call or []
        self.raise_on_predict = raise_on_predict
        self.raw_result_override = raw_result_override
        self.calls: list[dict[str, Any]] = []

    def predict(
        self,
        source: np.ndarray,
        imgsz: int = 640,
        conf: float = 0.25,
        iou: float = 0.45,
        device: str = "cpu",
        verbose: bool = False,
    ) -> Any:
        self.calls.append(
            {
                "shape": source.shape,
                "imgsz": imgsz,
                "conf": conf,
                "iou": iou,
                "device": device,
                "verbose": verbose,
            }
        )
        if self.raise_on_predict is not None:
            raise self.raise_on_predict
        if self.raw_result_override is not None:
            return self.raw_result_override

        idx = min(len(self.calls) - 1, len(self.detections_per_call) - 1)
        items = self.detections_per_call[idx] if self.detections_per_call else []
        if not items:
            return [FakeResult(boxes=None)]

        xyxy = [item[0] for item in items]
        cls = [item[1] for item in items]
        confs = [item[2] for item in items]
        return [FakeResult(boxes=FakeBoxes(xyxy=xyxy, cls=cls, conf=confs))]


class FakeCapture:
    """Thread-safe fake cv2.VideoCapture tracking open/read/release calls."""

    def __init__(
        self,
        *,
        opened: bool = True,
        frames: list[np.ndarray] | None = None,
        width: int = 640,
        height: int = 480,
        fps: float = 30.0,
        frame_count: int | None = None,
    ) -> None:
        self._opened = opened
        self._frames = list(frames) if frames is not None else []
        self._index = 0
        self._width = width
        self._height = height
        self._fps = fps
        self._frame_count = (
            len(self._frames) if frame_count is None else frame_count
        )
        self.release_calls = 0

    def isOpened(self) -> bool:  # noqa: N802 - mirrors OpenCV API
        return self._opened

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self._opened or self._index >= len(self._frames):
            return False, None
        frame = self._frames[self._index]
        self._index += 1
        return True, frame

    def get(self, prop_id: int) -> float:
        if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self._width)
        if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self._height)
        if prop_id == cv2.CAP_PROP_FPS:
            return float(self._fps)
        if prop_id == cv2.CAP_PROP_FRAME_COUNT:
            return float(self._frame_count)
        return 0.0

    def release(self) -> None:
        self.release_calls += 1
        self._opened = False


def make_blank_frame(width: int = 320, height: int = 240, color: int = 64) -> np.ndarray:
    """Create a synthetic BGR test frame."""
    return np.full((height, width, 3), color, dtype=np.uint8)


def create_valid_mp4_file(
    target_path: Path, *, num_frames: int = 5, width: int = 160, height: int = 120, fps: float = 10.0
) -> Path:
    """Write a small valid MP4 file using OpenCV VideoWriter for upload/video tests."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(target_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError("Failed to initialize OpenCV VideoWriter for test MP4.")
    try:
        for i in range(num_frames):
            frame = make_blank_frame(width=width, height=height, color=(i * 40) % 255)
            writer.write(frame)
    finally:
        writer.release()
    return target_path


@pytest.fixture
def test_config(tmp_path: Path) -> AppConfig:
    """Provide an isolated AppConfig rooted in pytest tmp_path."""
    model_file = tmp_path / "dummy.pt"
    model_file.write_bytes(b"dummy-weights")
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    return AppConfig.from_env(
        overrides={
            "secret_key": "test-secret-key-not-for-prod",
            "testing": True,
            "model_path": model_file,
            "upload_folder": upload_dir,
            "device": "cpu",
            "target_playback_fps": 0.0,
            "csrf_enabled": True,
        }
    )
