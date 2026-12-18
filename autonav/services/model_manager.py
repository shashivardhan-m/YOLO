"""Service layer managing YOLO detection models and optional Phase 3 perception modules."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

from autonav.config import AppConfig
from autonav.perception.depth_estimator import (
    BaseDepthEstimator,
    MiDaSDepthEstimator,
)
from autonav.perception.detector import (
    BaseObjectDetector,
    ClassConfigurationError,
    ModelLoadError,
    ObjectDetector,
)
from autonav.perception.segmentation import BaseRoadSegmenter, SegFormerRoadSegmenter
from autonav.perception.traffic_signal import TrafficSignalClassifier

logger = logging.getLogger(__name__)


class ModelManager:
    """Thread-safe lifecycle manager for primary detector and optional CV modules."""

    def __init__(
        self,
        config: AppConfig,
        *,
        detector: BaseObjectDetector | None = None,
        segmenter: BaseRoadSegmenter | None = None,
        depth_estimator: BaseDepthEstimator | None = None,
        signal_classifier: TrafficSignalClassifier | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._config = config
        self._detector: BaseObjectDetector = detector or ObjectDetector(
            model_path=config.model_path,
            allowed_classes=config.allowed_classes,
            confidence_threshold=config.confidence_threshold,
            iou_threshold=config.iou_threshold,
            imgsz=config.inference_imgsz,
            device=config.device,
            model_variant=config.model_variant,
            expected_sha256=config.expected_model_sha256,
            use_fp16=config.enable_fp16,
            use_onnx=config.enable_onnx,
        )
        self._detector_cache: dict[tuple[Any, ...], BaseObjectDetector] = {}
        self._segmenter: BaseRoadSegmenter | None = segmenter
        self._depth_estimator: BaseDepthEstimator | None = depth_estimator
        self._signal_classifier: TrafficSignalClassifier = (
            signal_classifier or TrafficSignalClassifier()
        )
        self._model_error_code: str | None = None
        self._seg_error: str | None = None
        self._depth_error: str | None = None

    @property
    def detector(self) -> BaseObjectDetector:
        """Return active primary object detector."""
        with self._lock:
            return self._detector

    @property
    def model_error_code(self) -> str | None:
        """Return sanitized error class name if primary model failed to load."""
        with self._lock:
            return self._model_error_code

    @property
    def signal_classifier(self) -> TrafficSignalClassifier:
        """Return traffic signal classifier."""
        with self._lock:
            return self._signal_classifier

    def initialize(self, *, load_detector: bool = True) -> None:
        """Load primary detector and any enabled optional perception modules."""
        with self._lock:
            if load_detector and not self._detector.is_loaded:
                try:
                    self._detector.load()
                    self._model_error_code = None
                except (ModelLoadError, ClassConfigurationError) as exc:
                    self._model_error_code = type(exc).__name__
                    logger.error("Primary detector initialization failed: %s", exc)

            if self._config.enable_segmentation:
                self._ensure_segmenter_loaded()
            if self._config.enable_depth:
                self._ensure_depth_loaded()

    def _ensure_segmenter_loaded(self) -> BaseRoadSegmenter | None:
        if self._segmenter is None:
            self._segmenter = SegFormerRoadSegmenter(device=self._config.device)
        if not self._segmenter.is_loaded:
            try:
                self._segmenter.load()
                self._seg_error = None
            except Exception as exc:
                self._seg_error = str(exc)
                logger.warning("Segmentation module unavailable: %s", exc)
        return self._segmenter

    def _ensure_depth_loaded(self) -> BaseDepthEstimator | None:
        if self._depth_estimator is None:
            self._depth_estimator = MiDaSDepthEstimator(device=self._config.device)
        if not self._depth_estimator.is_loaded:
            try:
                self._depth_estimator.load()
                self._depth_error = None
            except Exception as exc:
                self._depth_error = str(exc)
                logger.warning("Depth estimation module unavailable: %s", exc)
        return self._depth_estimator

    def get_segmenter(self) -> BaseRoadSegmenter | None:
        """Return loaded road segmenter if enabled, else None."""
        with self._lock:
            if not self._config.enable_segmentation:
                return None
            return self._ensure_segmenter_loaded()

    def get_depth_estimator(self) -> BaseDepthEstimator | None:
        """Return loaded depth estimator if enabled, else None."""
        with self._lock:
            if not self._config.enable_depth:
                return None
            return self._ensure_depth_loaded()

    def discover_local_models(self) -> list[dict[str, Any]]:
        """Discover local .pt and .onnx checkpoints in project root and models/ directory."""
        candidates: list[Path] = []
        for root in (Path("."), Path("models")):
            if root.exists() and root.is_dir():
                for ext in ("*.pt", "*.onnx"):
                    candidates.extend(sorted(root.glob(ext)))

        seen: set[Path] = set()
        models: list[dict[str, Any]] = []
        for path in candidates:
            resolved = path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            models.append(
                {
                    "name": path.name,
                    "path": str(path),
                    "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
                }
            )
        return models

    def update_runtime_settings(
        self,
        *,
        confidence_threshold: float | None = None,
        iou_threshold: float | None = None,
        inference_imgsz: int | None = None,
        enable_tracking: bool | None = None,
        enable_segmentation: bool | None = None,
        enable_depth: bool | None = None,
        enable_traffic_signal: bool | None = None,
        enable_temporal_filter: bool | None = None,
        model_path: str | None = None,
    ) -> AppConfig:
        """Apply validated runtime parameter updates and optional module toggles."""
        with self._lock:
            overrides: dict[str, Any] = {}
            if confidence_threshold is not None:
                overrides["confidence_threshold"] = float(confidence_threshold)
            if iou_threshold is not None:
                overrides["iou_threshold"] = float(iou_threshold)
            if inference_imgsz is not None:
                overrides["inference_imgsz"] = int(inference_imgsz)
            if enable_tracking is not None:
                overrides["enable_tracking"] = bool(enable_tracking)
            if enable_segmentation is not None:
                overrides["enable_segmentation"] = bool(enable_segmentation)
            if enable_depth is not None:
                overrides["enable_depth"] = bool(enable_depth)
            if enable_traffic_signal is not None:
                overrides["enable_traffic_signal"] = bool(enable_traffic_signal)
            if enable_temporal_filter is not None:
                overrides["enable_temporal_filter"] = bool(enable_temporal_filter)

            if model_path is not None and model_path.strip():
                candidate = Path(model_path.strip())
                available_paths = {Path(m["path"]).resolve() for m in self.discover_local_models()}
                if candidate.resolve() not in available_paths:
                    raise ModelLoadError(
                        "Requested model is not among verified local checkpoints."
                    )
                overrides["model_path"] = candidate
                overrides["model_variant"] = candidate.stem

            # Rebuild validated AppConfig using existing fields + overrides
            current_dict = {
                field_name: getattr(self._config, field_name)
                for field_name in self._config.__dataclass_fields__
            }
            current_dict.update(overrides)
            new_cfg = AppConfig(**current_dict)

            # Update active detector parameters or switch model safely
            if isinstance(self._detector, ObjectDetector):
                if (
                    model_path is not None
                    and Path(model_path).resolve() != self._detector.model_path.resolve()
                ):
                    cache_key = (
                        str(new_cfg.model_path.resolve()),
                        new_cfg.device,
                        new_cfg.inference_imgsz,
                    )
                    cached = self._detector_cache.get(cache_key)
                    if cached is None:
                        cached = ObjectDetector(
                            model_path=new_cfg.model_path,
                            allowed_classes=new_cfg.allowed_classes,
                            confidence_threshold=new_cfg.confidence_threshold,
                            iou_threshold=new_cfg.iou_threshold,
                            imgsz=new_cfg.inference_imgsz,
                            device=new_cfg.device,
                            model_variant=new_cfg.model_variant,
                            use_fp16=new_cfg.enable_fp16,
                            use_onnx=new_cfg.enable_onnx,
                        )
                        cached.load()
                        self._detector_cache[cache_key] = cached
                    self._detector = cached
                if isinstance(self._detector, ObjectDetector):
                    self._detector.confidence_threshold = new_cfg.confidence_threshold
                    self._detector.iou_threshold = new_cfg.iou_threshold
                    self._detector.imgsz = new_cfg.inference_imgsz

            self._config = new_cfg
            if new_cfg.enable_segmentation:
                self._ensure_segmenter_loaded()
            if new_cfg.enable_depth:
                self._ensure_depth_loaded()
            return new_cfg

    @property
    def config(self) -> AppConfig:
        with self._lock:
            return self._config

    def status_snapshot(self) -> dict[str, Any]:
        """Return safe status of detection and optional perception modules."""
        with self._lock:
            seg_loaded = bool(self._segmenter and self._segmenter.is_loaded)
            depth_loaded = bool(self._depth_estimator and self._depth_estimator.is_loaded)
            det_meta = (
                self._detector.metadata()
                if isinstance(self._detector, ObjectDetector)
                else {
                    "loaded": self._detector.is_loaded,
                    "device": self._detector.device,
                    "model_variant": self._config.model_variant,
                }
            )
            return {
                "detector": {
                    "loaded": bool(det_meta.get("loaded")),
                    "variant": det_meta.get("model_variant"),
                    "device": det_meta.get("device"),
                    "imgsz": det_meta.get("imgsz", self._config.inference_imgsz),
                    "confidence_threshold": self._config.confidence_threshold,
                    "iou_threshold": self._config.iou_threshold,
                    "error_code": self._model_error_code,
                },
                "modules": {
                    "tracking": {
                        "enabled": self._config.enable_tracking,
                        "available": True,
                        "backend": "ByteTracker (Kalman + IoU Hungarian)",
                    },
                    "segmentation": {
                        "enabled": self._config.enable_segmentation,
                        "available": seg_loaded,
                        "error": self._seg_error,
                    },
                    "depth": {
                        "enabled": self._config.enable_depth,
                        "available": depth_loaded,
                        "error": self._depth_error,
                    },
                    "traffic_signal": {
                        "enabled": self._config.enable_traffic_signal,
                        "available": True,
                    },
                    "temporal_filter": {
                        "enabled": self._config.enable_temporal_filter,
                        "available": True,
                    },
                },
                "available_local_models": self.discover_local_models(),
            }
