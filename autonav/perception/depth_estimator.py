"""Monocular relative depth estimation using pretrained Depth Anything V2 / MiDaS."""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from typing import Any, Protocol

import cv2
import numpy as np

from autonav.perception.detector import Detection, resolve_device

logger = logging.getLogger(__name__)


@dataclass
class DepthResult:
    """Structured relative depth estimation result (unit='relative')."""

    available: bool
    relative_depth_map: np.ndarray | None  # float32 [0.0=far, 1.0=close]
    unit: str
    inference_time_ms: float
    model_name: str
    error: str | None = None


class BaseDepthEstimator(Protocol):
    """Model-independent interface for monocular depth estimation."""

    @property
    def is_loaded(self) -> bool:
        ...

    def load(self) -> None:
        ...

    def estimate(self, frame: np.ndarray) -> DepthResult:
        ...


class DepthAnythingEstimator:
    """Pretrained Depth Anything V2 Small monocular relative depth estimator."""

    DEFAULT_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        *,
        device: str = "auto",
        local_files_only: bool = False,
        backend_loader: Any = None,
    ) -> None:
        self.model_id = model_id
        self.device = resolve_device(device)
        self.local_files_only = local_files_only
        self._backend_loader = backend_loader
        self._processor: Any = None
        self._model: Any = None
        self._load_error: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._processor is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def load(self) -> None:
        """Load Depth Anything V2 model and processor."""
        if self._backend_loader is not None:
            try:
                self._processor, self._model = self._backend_loader(
                    self.model_id, self.device
                )
                self._load_error = None
                return
            except Exception as exc:
                self._load_error = str(exc)
                raise RuntimeError(f"Failed to load depth backend: {exc}") from exc

        try:
            from transformers import AutoImageProcessor, DepthAnythingForDepthEstimation

            self._processor = AutoImageProcessor.from_pretrained(
                self.model_id, local_files_only=self.local_files_only
            )
            model_obj: Any = DepthAnythingForDepthEstimation.from_pretrained(
                self.model_id, local_files_only=self.local_files_only
            )
            model_obj.to(self.device)
            model_obj.eval()
            self._model = model_obj
            self._load_error = None
            logger.info(
                "Loaded monocular depth model '%s' on device='%s'.",
                self.model_id,
                self.device,
            )
        except Exception as exc:
            self._load_error = str(exc)
            self._model = None
            self._processor = None
            raise RuntimeError(
                f"Unable to load depth model '{self.model_id}': {exc}"
            ) from exc

    def estimate(self, frame: np.ndarray) -> DepthResult:
        """Estimate normalized relative inverse-depth map (0=far, 1=close)."""
        t0 = time.perf_counter()
        if not self.is_loaded:
            return DepthResult(
                available=False,
                relative_depth_map=None,
                unit="relative",
                inference_time_ms=0.0,
                model_name=self.model_id,
                error=self._load_error or "Depth model is not loaded.",
            )

        if frame is None or frame.size == 0 or frame.ndim != 3:
            return DepthResult(
                available=False,
                relative_depth_map=None,
                unit="relative",
                inference_time_ms=0.0,
                model_name=self.model_id,
                error="Invalid frame for depth estimation.",
            )

        try:
            import torch
            import torch.nn.functional as F

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            inputs = self._processor(images=rgb, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = self._model(**inputs)
                predicted = outputs.predicted_depth
                interpolated = F.interpolate(
                    predicted.unsqueeze(1),
                    size=frame.shape[:2],
                    mode="bicubic",
                    align_corners=False,
                ).squeeze()
                depth_np = interpolated.cpu().numpy().astype(np.float32)

            if not np.all(np.isfinite(depth_np)):
                return DepthResult(
                    available=False,
                    relative_depth_map=None,
                    unit="relative",
                    inference_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    model_name=self.model_id,
                    error="Depth map contained NaN or infinite values.",
                )

            d_min = float(np.min(depth_np))
            d_max = float(np.max(depth_np))
            if d_max - d_min < 1e-6:
                norm_depth = np.zeros_like(depth_np, dtype=np.float32)
            else:
                norm_depth = ((depth_np - d_min) / (d_max - d_min)).astype(np.float32)

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return DepthResult(
                available=True,
                relative_depth_map=norm_depth,
                unit="relative",
                inference_time_ms=round(elapsed_ms, 2),
                model_name=self.model_id,
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            logger.warning("Depth estimation failed: %s", exc)
            return DepthResult(
                available=False,
                relative_depth_map=None,
                unit="relative",
                inference_time_ms=round(elapsed_ms, 2),
                model_name=self.model_id,
                error=f"Depth estimation failed: {exc}",
            )


class MiDaSDepthEstimator:
    """Pretrained MiDaS_small monocular relative depth estimator via torch.hub."""

    def __init__(self, *, device: str = "auto") -> None:
        self.model_id = "intel-isl/MiDaS:MiDaS_small"
        self.device = resolve_device(device)
        self._model: Any = None
        self._transform: Any = None
        self._load_error: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._transform is not None

    def load(self) -> None:
        """Load cached or remote MiDaS_small model and transforms."""
        try:
            import torch

            model_obj: Any = torch.hub.load(
                "intel-isl/MiDaS", "MiDaS_small", trust_repo=True
            )
            model_obj.to(self.device)
            model_obj.eval()
            transforms: Any = torch.hub.load(
                "intel-isl/MiDaS", "transforms", trust_repo=True
            )
            self._model = model_obj
            self._transform = transforms.small_transform
            self._load_error = None
            logger.info("Loaded MiDaS_small depth estimator on device='%s'.", self.device)
        except Exception as exc:
            self._load_error = str(exc)
            self._model = None
            self._transform = None
            raise RuntimeError(f"Unable to load MiDaS_small: {exc}") from exc

    def estimate(self, frame: np.ndarray) -> DepthResult:
        """Estimate normalized relative inverse-depth map (0=far, 1=close)."""
        t0 = time.perf_counter()
        if not self.is_loaded:
            return DepthResult(
                available=False,
                relative_depth_map=None,
                unit="relative",
                inference_time_ms=0.0,
                model_name=self.model_id,
                error=self._load_error or "MiDaS model is not loaded.",
            )
        if frame is None or frame.size == 0 or frame.ndim != 3:
            return DepthResult(
                available=False,
                relative_depth_map=None,
                unit="relative",
                inference_time_ms=0.0,
                model_name=self.model_id,
                error="Invalid frame for MiDaS depth estimation.",
            )
        try:
            import torch
            import torch.nn.functional as F

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            input_batch = self._transform(rgb).to(self.device)
            with torch.no_grad():
                prediction = self._model(input_batch)
                prediction = F.interpolate(
                    prediction.unsqueeze(1),
                    size=frame.shape[:2],
                    mode="bicubic",
                    align_corners=False,
                ).squeeze()
                depth_np = prediction.cpu().numpy().astype(np.float32)

            if not np.all(np.isfinite(depth_np)):
                return DepthResult(
                    available=False,
                    relative_depth_map=None,
                    unit="relative",
                    inference_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    model_name=self.model_id,
                    error="MiDaS depth map contained non-finite values.",
                )

            d_min = float(np.min(depth_np))
            d_max = float(np.max(depth_np))
            norm_depth = (
                np.zeros_like(depth_np, dtype=np.float32)
                if d_max - d_min < 1e-6
                else ((depth_np - d_min) / (d_max - d_min)).astype(np.float32)
            )
            return DepthResult(
                available=True,
                relative_depth_map=norm_depth,
                unit="relative",
                inference_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                model_name=self.model_id,
            )
        except Exception as exc:
            return DepthResult(
                available=False,
                relative_depth_map=None,
                unit="relative",
                inference_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                model_name=self.model_id,
                error=f"MiDaS inference failed: {exc}",
            )


def aggregate_object_depth(
    bbox: tuple[int, int, int, int], depth_map: np.ndarray | None
) -> float | None:
    """Compute robust median relative depth inside the inner 50% core of a bbox."""
    if depth_map is None or depth_map.size == 0:
        return None
    h, w = depth_map.shape[:2]
    x1 = max(0, min(w - 1, bbox[0]))
    y1 = max(0, min(h - 1, bbox[1]))
    x2 = max(0, min(w, bbox[2]))
    y2 = max(0, min(h, bbox[3]))
    if x2 <= x1 or y2 <= y1:
        return None

    bw = x2 - x1
    bh = y2 - y1
    cx1 = x1 + bw // 4
    cy1 = y1 + bh // 4
    cx2 = max(cx1 + 1, x2 - bw // 4)
    cy2 = max(cy1 + 1, y2 - bh // 4)

    patch = depth_map[cy1:cy2, cx1:cx2]
    valid = patch[np.isfinite(patch)]
    if valid.size == 0:
        return None
    val = float(np.median(valid))
    return round(val, 4) if math.isfinite(val) else None


def calibrated_metric_depth(
    relative_value: float, *, scale: float, shift: float
) -> float:
    """Convert relative inverse-depth to metric meters ONLY when explicit calibration exists."""
    if not (math.isfinite(relative_value) and math.isfinite(scale) and math.isfinite(shift)):
        raise ValueError("Depth calibration inputs must be finite.")
    if scale <= 0:
        raise ValueError("Calibration scale must be positive.")
    denom = max(1e-4, scale * relative_value + shift)
    return round(1.0 / denom, 3)


class TemporalDepthSmoother:
    """Per-track exponential moving average filter for relative depth stability."""

    def __init__(self, alpha: float = 0.4) -> None:
        self.alpha = float(alpha)
        self._history: dict[int, float] = {}

    def smooth(self, detections: list[Detection], depth_result: DepthResult) -> list[Detection]:
        """Attach temporally smoothed relative depth values to detections."""
        if not depth_result.available or depth_result.relative_depth_map is None:
            return detections
        enriched: list[Detection] = []
        for det in detections:
            raw_depth = aggregate_object_depth(det.bbox, depth_result.relative_depth_map)
            if raw_depth is None:
                enriched.append(det)
                continue
            if det.track_id is not None:
                prev = self._history.get(det.track_id)
                smoothed = (
                    raw_depth
                    if prev is None
                    else (self.alpha * raw_depth + (1.0 - self.alpha) * prev)
                )
                self._history[det.track_id] = smoothed
                enriched.append(det.with_enrichments(relative_depth=round(smoothed, 4)))
            else:
                enriched.append(det.with_enrichments(relative_depth=raw_depth))
        return enriched

    def reset(self) -> None:
        self._history.clear()


def colorize_depth_map(depth_map: np.ndarray | None, target_shape: tuple[int, int]) -> np.ndarray | None:
    """Render normalized relative depth map as a BGR INFERNO heatmap."""
    if depth_map is None or depth_map.size == 0:
        return None
    clipped = np.clip(depth_map * 255.0, 0, 255).astype(np.uint8)
    colored = cv2.applyColorMap(clipped, cv2.COLORMAP_INFERNO)
    if colored.shape[:2] != target_shape:
        colored = cv2.resize(colored, (target_shape[1], target_shape[0]))
    return colored
