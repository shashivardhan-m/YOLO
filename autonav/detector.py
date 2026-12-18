"""Object detection wrapper around Ultralytics YOLOv8n with strict validation."""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class ModelLoadError(RuntimeError):
    """Raised when the YOLO model file is missing, corrupted, or incompatible."""


class ClassConfigurationError(ValueError):
    """Raised when configured target classes do not match model.names."""


class InferenceError(RuntimeError):
    """Raised when model inference fails or produces invalid output."""


@dataclass(frozen=True)
class Detection:
    """Structured representation of a single detected object."""

    class_id: int
    label: str
    confidence: float
    bbox: tuple[int, int, int, int]
    timestamp: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize detection to a JSON-compatible dictionary."""
        return {
            "class_id": self.class_id,
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "bbox": list(self.bbox),
            "timestamp": self.timestamp,
        }


@dataclass
class InferenceFrameResult:
    """Structured output for a single processed video frame."""

    frame_id: int
    timestamp: float
    detections: list[Detection]
    annotated_frame: np.ndarray | None
    inference_time_ms: float
    error: str | None = None


def resolve_device(requested_device: str = "auto") -> str:
    """Resolve execution device supporting CPU and optional GPU acceleration.

    Args:
        requested_device: Desired device ('auto', 'cpu', 'cuda', 'cuda:0', 'mps').

    Returns:
        Validated PyTorch/Ultralytics device string.
    """
    normalized = (requested_device or "auto").strip().lower()

    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        mps_backend = getattr(torch.backends, "mps", None)
        mps_available = bool(mps_backend and mps_backend.is_available())
    except Exception:  # pragma: no cover - defensive fallback if torch unavailable
        cuda_available = False
        mps_available = False

    if normalized == "auto":
        if cuda_available:
            return "cuda"
        if mps_available:
            return "mps"
        return "cpu"

    if normalized.startswith("cuda"):
        if cuda_available:
            return normalized
        logger.warning("Requested device '%s' is unavailable; falling back to cpu.", requested_device)
        return "cpu"

    if normalized == "mps":
        if mps_available:
            return "mps"
        logger.warning("Requested device 'mps' is unavailable; falling back to cpu.")
        return "cpu"

    if normalized == "cpu":
        return "cpu"

    logger.warning("Unknown device '%s'; falling back to cpu.", requested_device)
    return "cpu"


def normalize_model_names(model_names: Any) -> dict[int, str]:
    """Normalize model.names from dict or sequence into a {class_id: label} map."""
    if isinstance(model_names, dict):
        normalized: dict[int, str] = {}
        for key, value in model_names.items():
            try:
                idx = int(key)
            except (TypeError, ValueError) as exc:
                raise ModelLoadError(
                    f"Incompatible model.names key {key!r}; expected integer class ID."
                ) from exc
            if not isinstance(value, str) or not value.strip():
                raise ModelLoadError(
                    f"Incompatible model.names label {value!r} for class ID {idx}."
                )
            normalized[idx] = value.strip()
        if not normalized:
            raise ModelLoadError("Model defines an empty model.names mapping.")
        return normalized

    if isinstance(model_names, (list, tuple)):
        if not model_names:
            raise ModelLoadError("Model defines an empty model.names list.")
        normalized = {}
        for idx, value in enumerate(model_names):
            if not isinstance(value, str) or not value.strip():
                raise ModelLoadError(
                    f"Incompatible model.names label {value!r} at index {idx}."
                )
            normalized[idx] = value.strip()
        return normalized

    raise ModelLoadError(
        f"Incompatible model.names type: {type(model_names).__name__}."
    )


def validate_model_classes(
    model_names: Any, configured_classes: Sequence[str]
) -> dict[int, str]:
    """Validate configured target classes against the loaded model's class names.

    Args:
        model_names: Mapping or sequence of class names from the YOLO model.
        configured_classes: Target road-object class names to filter for.

    Returns:
        Normalized {class_id: class_name} map for the model.

    Raises:
        ClassConfigurationError: If configured_classes is empty or contains unknown labels.
        ModelLoadError: If model_names itself is invalid.
    """
    normalized_names = normalize_model_names(model_names)
    if not configured_classes:
        raise ClassConfigurationError("Configured allowed_classes cannot be empty.")

    available_labels = set(normalized_names.values())
    unknown = [label for label in configured_classes if label not in available_labels]
    if unknown:
        raise ClassConfigurationError(
            f"Configured classes not supported by model.names: {unknown}. "
            f"Example supported classes: {sorted(available_labels)[:15]}"
        )
    return normalized_names


def _to_float_list(value: Any) -> list[float]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    return [float(v) for v in value]


def _to_box_list(value: Any) -> list[list[float]]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    return [[float(coord) for coord in box] for box in value]


class ObjectDetector:
    """Encapsulated YOLOv8n obstacle detector with validated config and outputs."""

    def __init__(
        self,
        model_path: Path | str,
        allowed_classes: Sequence[str],
        *,
        confidence_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        imgsz: int = 640,
        device: str = "auto",
        model_factory: Callable[[str], Any] | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.allowed_classes = tuple(allowed_classes)
        self.confidence_threshold = float(confidence_threshold)
        self.iou_threshold = float(iou_threshold)
        self.imgsz = int(imgsz)
        self.device = resolve_device(device)
        self._model_factory = model_factory
        self._model: Any = None
        self._model_names: dict[int, str] = {}
        self._allowed_set = set(self.allowed_classes)
        self._predict_lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        """Return True if the model has been loaded and validated."""
        return self._model is not None

    @property
    def model_names(self) -> dict[int, str]:
        """Return validated mapping of class IDs to names."""
        return dict(self._model_names)

    def load(self) -> None:
        """Load the YOLO model from disk and validate its metadata and classes.

        Raises:
            ModelLoadError: If the model file is missing, unreadable, corrupted, or incompatible.
            ClassConfigurationError: If configured classes do not exist in model.names.
        """
        if not self.model_path.exists():
            raise ModelLoadError(f"Model file not found: {self.model_path}")
        if not self.model_path.is_file():
            raise ModelLoadError(f"Model path is not a regular file: {self.model_path}")
        if self.model_path.stat().st_size == 0:
            raise ModelLoadError(f"Model file is empty/corrupted: {self.model_path}")

        factory = self._model_factory
        if factory is None:
            try:
                from ultralytics import YOLO

                factory = YOLO
            except ImportError as exc:  # pragma: no cover
                raise ModelLoadError(
                    "ultralytics package is not installed; cannot load YOLO model."
                ) from exc

        try:
            loaded_model = factory(str(self.model_path))
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to load YOLO model from {self.model_path}: {exc}"
            ) from exc

        if loaded_model is None or not hasattr(loaded_model, "names"):
            raise ModelLoadError(
                f"Loaded model from {self.model_path} is incompatible (missing 'names')."
            )

        validated_names = validate_model_classes(
            loaded_model.names, self.allowed_classes
        )
        self._model = loaded_model
        self._model_names = validated_names
        logger.info(
            "Loaded YOLO model '%s' on device='%s' (imgsz=%d, conf=%.2f, iou=%.2f, classes=%d).",
            self.model_path,
            self.device,
            self.imgsz,
            self.confidence_threshold,
            self.iou_threshold,
            len(self._allowed_set),
        )

    def _run_model(self, frame: np.ndarray) -> Any:
        # Ultralytics YOLO instances share internal predictor state across calls;
        # serialize model execution to guarantee thread-safe concurrent inference.
        with self._predict_lock:
            if hasattr(self._model, "predict"):
                return self._model.predict(
                    source=frame,
                    imgsz=self.imgsz,
                    conf=self.confidence_threshold,
                    iou=self.iou_threshold,
                    device=self.device,
                    verbose=False,
                )
            return self._model(
                frame,
                imgsz=self.imgsz,
                conf=self.confidence_threshold,
                iou=self.iou_threshold,
                device=self.device,
                verbose=False,
            )

    def _parse_and_validate_results(
        self, raw_results: Any, frame_shape: tuple[int, ...], timestamp: float
    ) -> list[Detection]:
        if raw_results is None:
            raise InferenceError("Model returned None instead of inference results.")
        if not isinstance(raw_results, Iterable):
            raise InferenceError(
                f"Model returned non-iterable results of type {type(raw_results).__name__}."
            )

        results_list = list(raw_results)
        if not results_list:
            raise InferenceError("Model returned an empty results sequence.")

        first_result = results_list[0]
        if first_result is None or not hasattr(first_result, "boxes"):
            raise InferenceError(
                "Model result object is missing required 'boxes' attribute."
            )

        boxes = first_result.boxes
        if boxes is None:
            return []

        for attr in ("xyxy", "cls", "conf"):
            if not hasattr(boxes, attr):
                raise InferenceError(
                    f"Model result boxes object is missing '{attr}' attribute."
                )

        xyxy_list = _to_box_list(boxes.xyxy)
        cls_list = _to_float_list(boxes.cls)
        conf_list = _to_float_list(boxes.conf)

        if not (len(xyxy_list) == len(cls_list) == len(conf_list)):
            raise InferenceError(
                "Mismatched lengths across model output tensors (xyxy/cls/conf)."
            )

        frame_height, frame_width = int(frame_shape[0]), int(frame_shape[1])
        detections: list[Detection] = []

        for raw_box, raw_cls, raw_conf in zip(
            xyxy_list, cls_list, conf_list, strict=True
        ):
            if len(raw_box) != 4:
                raise InferenceError(
                    f"Invalid bounding box length {len(raw_box)}; expected 4."
                )
            if not all(math.isfinite(coord) for coord in raw_box):
                raise InferenceError("Bounding box contains non-finite coordinates.")
            if not math.isfinite(raw_conf) or raw_conf < 0.0 or raw_conf > 1.0:
                raise InferenceError(f"Invalid confidence score: {raw_conf}.")
            if not math.isfinite(raw_cls):
                raise InferenceError(f"Non-finite class ID: {raw_cls}.")

            class_id = int(raw_cls)
            if class_id not in self._model_names:
                raise InferenceError(
                    f"Model predicted unknown class ID {class_id} not in model.names."
                )

            label = self._model_names[class_id]
            if label not in self._allowed_set:
                continue
            if raw_conf < self.confidence_threshold:
                continue

            x1 = max(0, min(frame_width - 1, int(round(raw_box[0]))))
            y1 = max(0, min(frame_height - 1, int(round(raw_box[1]))))
            x2 = max(0, min(frame_width - 1, int(round(raw_box[2]))))
            y2 = max(0, min(frame_height - 1, int(round(raw_box[3]))))
            if x2 < x1:
                x1, x2 = x2, x1
            if y2 < y1:
                y1, y2 = y2, y1

            detections.append(
                Detection(
                    class_id=class_id,
                    label=label,
                    confidence=raw_conf,
                    bbox=(x1, y1, x2, y2),
                    timestamp=timestamp,
                )
            )

        return detections

    @staticmethod
    def annotate_frame(
        frame: np.ndarray, detections: Sequence[Detection]
    ) -> np.ndarray:
        """Draw detection bounding boxes and labels onto a copy of the frame."""
        annotated = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            color = (0, 220, 120) if det.label == "traffic light" else (0, 255, 0)
            if det.label in {"person", "stop sign"}:
                color = (0, 165, 255)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            text_y = max(20, y1 - 8)
            cv2.putText(
                annotated,
                f"{det.label} {det.confidence:.2f}",
                (x1, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )
        return annotated

    def detect(
        self, frame: np.ndarray, *, frame_id: int = 0, timestamp: float | None = None
    ) -> InferenceFrameResult:
        """Run object detection on a single BGR frame and return structured detections.

        Args:
            frame: OpenCV BGR image array of shape (H, W, 3).
            frame_id: Monotonic frame identifier within the stream session.
            timestamp: Optional UTC epoch timestamp; defaults to current time.

        Returns:
            InferenceFrameResult containing structured detections and annotated frame.

        Raises:
            ModelLoadError: If detect() is called before load().
            InferenceError: If the frame is invalid or inference output fails validation.
        """
        if not self.is_loaded:
            raise ModelLoadError("Detector model is not loaded.")

        if (
            frame is None
            or not isinstance(frame, np.ndarray)
            or frame.size == 0
            or frame.ndim != 3
        ):
            raise InferenceError("Invalid input frame: expected non-empty 3D ndarray.")

        ts = time.time() if timestamp is None else float(timestamp)
        start = time.perf_counter()

        try:
            raw_results = self._run_model(frame)
        except Exception as exc:
            raise InferenceError(f"YOLO inference execution failed: {exc}") from exc

        detections = self._parse_and_validate_results(raw_results, frame.shape, ts)
        annotated = self.annotate_frame(frame, detections)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        return InferenceFrameResult(
            frame_id=frame_id,
            timestamp=ts,
            detections=detections,
            annotated_frame=annotated,
            inference_time_ms=round(elapsed_ms, 2),
        )
