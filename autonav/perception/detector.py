"""Object detection interface and Ultralytics/ONNX YOLOv8 implementation."""

from __future__ import annotations

import hashlib
import logging
import math
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import cv2
import numpy as np

logger = logging.getLogger(__name__)

SUPPORTED_YOLO_VARIANTS: frozenset[str] = frozenset(
    {"yolov8n", "yolov8s", "yolov8m", "yolo11n", "yolo11s", "custom"}
)


class ModelLoadError(RuntimeError):
    """Raised when a model file is missing, untrusted, corrupted, or incompatible."""


class ClassConfigurationError(ValueError):
    """Raised when configured target classes do not match model.names."""


class InferenceError(RuntimeError):
    """Raised when model inference fails or produces invalid output."""


@dataclass(frozen=True)
class Detection:
    """Structured representation of a single detected road object."""

    class_id: int
    label: str
    confidence: float
    bbox: tuple[int, int, int, int]
    timestamp: float
    track_id: int | None = None
    relative_depth: float | None = None
    road_overlap: float | None = None
    signal_state: str | None = None
    signal_confidence: float | None = None

    def with_enrichments(
        self,
        *,
        track_id: int | None = None,
        relative_depth: float | None = None,
        road_overlap: float | None = None,
        signal_state: str | None = None,
        signal_confidence: float | None = None,
    ) -> Detection:
        """Return a copy enriched with tracking, depth, road-overlap, or signal state."""
        return Detection(
            class_id=self.class_id,
            label=self.label,
            confidence=self.confidence,
            bbox=self.bbox,
            timestamp=self.timestamp,
            track_id=self.track_id if track_id is None else track_id,
            relative_depth=(
                self.relative_depth if relative_depth is None else relative_depth
            ),
            road_overlap=(
                self.road_overlap if road_overlap is None else road_overlap
            ),
            signal_state=self.signal_state if signal_state is None else signal_state,
            signal_confidence=(
                self.signal_confidence
                if signal_confidence is None
                else signal_confidence
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize detection to a JSON-compatible dictionary."""
        payload: dict[str, Any] = {
            "class_id": self.class_id,
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "bbox": list(self.bbox),
            "timestamp": self.timestamp,
        }
        if self.track_id is not None:
            payload["track_id"] = self.track_id
        if self.relative_depth is not None:
            payload["relative_depth"] = round(self.relative_depth, 4)
        if self.road_overlap is not None:
            payload["road_overlap"] = round(self.road_overlap, 4)
        if self.signal_state is not None:
            payload["signal_state"] = self.signal_state
        if self.signal_confidence is not None:
            payload["signal_confidence"] = round(self.signal_confidence, 4)
        return payload


@dataclass
class InferenceFrameResult:
    """Structured output for a single processed video frame."""

    frame_id: int
    timestamp: float
    detections: list[Detection]
    annotated_frame: np.ndarray | None
    inference_time_ms: float
    error: str | None = None


@runtime_checkable
class BaseObjectDetector(Protocol):
    """Model-independent detection interface for AutoNav perception."""

    @property
    def is_loaded(self) -> bool:
        """Return True if the detector is initialized."""
        ...

    @property
    def device(self) -> str:
        """Return active execution device."""
        ...

    @property
    def model_names(self) -> dict[int, str]:
        """Return validated {class_id: label} mapping."""
        ...

    def load(self) -> None:
        """Load and validate the underlying detection model."""
        ...

    def detect(
        self, frame: np.ndarray, *, frame_id: int = 0, timestamp: float | None = None
    ) -> InferenceFrameResult:
        """Run object detection on a BGR frame."""
        ...


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a local file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def resolve_device(requested_device: str = "auto") -> str:
    """Resolve execution device supporting CPU and optional GPU acceleration."""
    normalized = (requested_device or "auto").strip().lower()

    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        mps_backend = getattr(torch.backends, "mps", None)
        mps_available = bool(mps_backend and mps_backend.is_available())
    except Exception:  # pragma: no cover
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
        logger.warning(
            "Requested device '%s' is unavailable; falling back to cpu.",
            requested_device,
        )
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
    """Validate configured target classes against the loaded model's class names."""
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
    """Encapsulated YOLO obstacle detector with provenance, warm-up, and ONNX/FP16 support."""

    def __init__(
        self,
        model_path: Path | str,
        allowed_classes: Sequence[str],
        *,
        confidence_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        imgsz: int = 640,
        device: str = "auto",
        model_variant: str = "yolov8n",
        expected_sha256: str | None = None,
        use_fp16: bool = False,
        use_onnx: bool = False,
        model_factory: Callable[[str], Any] | None = None,
    ) -> None:
        raw_path = str(model_path).strip()
        if raw_path.startswith(("http://", "https://", "ftp://")):
            raise ModelLoadError(
                "Remote model URLs are disallowed; provide a verified local checkpoint."
            )
        self.model_path = Path(model_path)
        self.model_variant = model_variant
        self.expected_sha256 = expected_sha256
        self.allowed_classes = tuple(allowed_classes)
        self.confidence_threshold = float(confidence_threshold)
        self.iou_threshold = float(iou_threshold)
        self.imgsz = int(imgsz)
        self._device = resolve_device(device)
        self.use_fp16 = bool(use_fp16 and self._device.startswith("cuda"))
        self.use_onnx = bool(use_onnx)
        self._model_factory = model_factory
        self._model: Any = None
        self._model_names: dict[int, str] = {}
        self._allowed_set = set(self.allowed_classes)
        self._predict_lock = threading.Lock()
        self._sha256: str | None = None
        self._load_time_ms: float | None = None
        self._warmup_time_ms: float | None = None

    @property
    def is_loaded(self) -> bool:
        """Return True if the model has been loaded and validated."""
        return self._model is not None

    @property
    def device(self) -> str:
        """Return resolved execution device."""
        return self._device

    @property
    def model_names(self) -> dict[int, str]:
        """Return validated mapping of class IDs to names."""
        return dict(self._model_names)

    @property
    def sha256(self) -> str | None:
        """Return SHA-256 digest of the loaded model file."""
        return self._sha256

    @property
    def load_time_ms(self) -> float | None:
        """Return model load duration in milliseconds."""
        return self._load_time_ms

    @property
    def warmup_time_ms(self) -> float | None:
        """Return warm-up inference duration in milliseconds."""
        return self._warmup_time_ms

    def metadata(self) -> dict[str, Any]:
        """Return model provenance and configuration metadata."""
        return {
            "model_path": str(self.model_path),
            "model_variant": self.model_variant,
            "loaded": self.is_loaded,
            "device": self._device,
            "imgsz": self.imgsz,
            "confidence_threshold": self.confidence_threshold,
            "iou_threshold": self.iou_threshold,
            "use_fp16": self.use_fp16,
            "use_onnx": self.use_onnx,
            "sha256": self._sha256,
            "load_time_ms": self._load_time_ms,
            "warmup_time_ms": self._warmup_time_ms,
            "num_classes": len(self._model_names),
        }

    def load(self) -> None:
        """Load the YOLO model from disk, verify provenance/checksum, and validate classes."""
        if not self.model_path.exists():
            raise ModelLoadError(f"Model file not found: {self.model_path}")
        if not self.model_path.is_file():
            raise ModelLoadError(f"Model path is not a regular file: {self.model_path}")
        if self.model_path.stat().st_size == 0:
            raise ModelLoadError(f"Model file is empty/corrupted: {self.model_path}")

        self._sha256 = compute_sha256(self.model_path)
        if self.expected_sha256 and self._sha256.lower() != self.expected_sha256.lower():
            raise ModelLoadError(
                f"Model checksum mismatch for {self.model_path}: "
                f"expected {self.expected_sha256}, got {self._sha256}."
            )

        factory = self._model_factory
        if factory is None:
            try:
                from ultralytics import YOLO

                factory = YOLO
            except ImportError as exc:  # pragma: no cover
                raise ModelLoadError(
                    "ultralytics package is not installed; cannot load YOLO model."
                ) from exc

        t0 = time.perf_counter()
        try:
            loaded_model = factory(str(self.model_path))
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to load YOLO model from {self.model_path}: {exc}"
            ) from exc
        self._load_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)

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
            "Loaded model '%s' (variant=%s, device=%s, imgsz=%d, conf=%.2f, iou=%.2f, fp16=%s, onnx=%s).",
            self.model_path,
            self.model_variant,
            self._device,
            self.imgsz,
            self.confidence_threshold,
            self.iou_threshold,
            self.use_fp16,
            self.use_onnx,
        )

    def warmup(self) -> float:
        """Execute a single dummy inference pass to warm up weights/device kernels."""
        if not self.is_loaded:
            raise ModelLoadError("Cannot warm up detector before load().")
        dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        t0 = time.perf_counter()
        self.detect(dummy, frame_id=0)
        self._warmup_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return self._warmup_time_ms

    def _run_model(self, frame: np.ndarray) -> Any:
        with self._predict_lock:
            kwargs: dict[str, Any] = {
                "imgsz": self.imgsz,
                "conf": self.confidence_threshold,
                "iou": self.iou_threshold,
                "device": self._device,
                "verbose": False,
            }
            if self.use_fp16:
                kwargs["half"] = True
            if hasattr(self._model, "predict"):
                try:
                    return self._model.predict(source=frame, **kwargs)
                except TypeError:
                    kwargs.pop("half", None)
                    return self._model.predict(source=frame, **kwargs)
            kwargs.pop("half", None)
            return self._model(frame, **kwargs)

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
        """Draw detection bounding boxes, track IDs, signal state, and labels."""
        annotated = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            color = (0, 220, 120) if det.label == "traffic light" else (0, 255, 0)
            if det.label in {"person", "stop sign"}:
                color = (0, 165, 255)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            parts = [det.label]
            if det.track_id is not None:
                parts.append(f"#{det.track_id}")
            parts.append(f"{det.confidence:.2f}")
            if det.signal_state and det.signal_state != "UNKNOWN":
                parts.append(f"[{det.signal_state}]")
            if det.relative_depth is not None:
                parts.append(f"d={det.relative_depth:.2f}")

            text_y = max(20, y1 - 8)
            cv2.putText(
                annotated,
                " ".join(parts),
                (x1, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
            )
        return annotated

    def detect(
        self, frame: np.ndarray, *, frame_id: int = 0, timestamp: float | None = None
    ) -> InferenceFrameResult:
        """Run object detection on a single BGR frame and return structured detections."""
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


class ONNXObjectDetector:
    """Optional ONNX Runtime detector implementing BaseObjectDetector."""

    def __init__(
        self,
        onnx_path: Path | str,
        model_names: dict[int, str],
        allowed_classes: Sequence[str],
        *,
        confidence_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        imgsz: int = 640,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self._model_names = validate_model_classes(model_names, allowed_classes)
        self._allowed_set = set(allowed_classes)
        self.confidence_threshold = float(confidence_threshold)
        self.iou_threshold = float(iou_threshold)
        self.imgsz = int(imgsz)
        self._session: Any = None
        self._input_name: str = ""
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._session is not None

    @property
    def device(self) -> str:
        return "onnx-cpu"

    @property
    def model_names(self) -> dict[int, str]:
        return dict(self._model_names)

    def load(self) -> None:
        """Load ONNX model via onnxruntime.InferenceSession."""
        if not self.onnx_path.exists():
            raise ModelLoadError(f"ONNX model file not found: {self.onnx_path}")
        try:
            import onnxruntime as ort

            self._session = ort.InferenceSession(
                str(self.onnx_path),
                providers=["CPUExecutionProvider"],
            )
            self._input_name = self._session.get_inputs()[0].name
        except Exception as exc:
            raise ModelLoadError(f"Failed to load ONNX model: {exc}") from exc

    def detect(
        self, frame: np.ndarray, *, frame_id: int = 0, timestamp: float | None = None
    ) -> InferenceFrameResult:
        """Run ONNX YOLO inference with letterbox preprocessing and NMS."""
        if not self.is_loaded:
            raise ModelLoadError("ONNX detector is not loaded.")
        if frame is None or frame.size == 0 or frame.ndim != 3:
            raise InferenceError("Invalid input frame for ONNX inference.")

        ts = time.time() if timestamp is None else float(timestamp)
        t0 = time.perf_counter()

        h, w = frame.shape[:2]
        resized = cv2.resize(frame, (self.imgsz, self.imgsz))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        chw = np.transpose(rgb, (2, 0, 1))[None, ...]

        with self._lock:
            outputs = self._session.run(None, {self._input_name: chw})

        raw = np.asarray(outputs[0])
        # YOLOv8 ONNX output shape: (1, 4 + num_classes, num_anchors)
        if raw.ndim != 3 or raw.shape[0] != 1:
            raise InferenceError(f"Unexpected ONNX output tensor shape {raw.shape}.")

        preds = raw[0].T  # (num_anchors, 4 + num_classes)
        boxes_xywh = preds[:, :4]
        scores_all = preds[:, 4:]
        class_ids = np.argmax(scores_all, axis=1)
        confidences = scores_all[np.arange(len(class_ids)), class_ids]

        mask = confidences >= self.confidence_threshold
        boxes_xywh = boxes_xywh[mask]
        class_ids = class_ids[mask]
        confidences = confidences[mask]

        scale_x = w / float(self.imgsz)
        scale_y = h / float(self.imgsz)

        nms_boxes = []
        nms_scores = []
        filtered_indices = []
        for idx, (box, cid, conf) in enumerate(
            zip(boxes_xywh, class_ids, confidences, strict=True)
        ):
            label = self._model_names.get(int(cid))
            if label is None or label not in self._allowed_set:
                continue
            cx, cy, bw, bh = box
            x1 = max(0, int((cx - bw / 2.0) * scale_x))
            y1 = max(0, int((cy - bh / 2.0) * scale_y))
            bw_px = max(1, int(bw * scale_x))
            bh_px = max(1, int(bh * scale_y))
            nms_boxes.append([x1, y1, bw_px, bh_px])
            nms_scores.append(float(conf))
            filtered_indices.append(idx)

        detections: list[Detection] = []
        if nms_boxes:
            kept = cv2.dnn.NMSBoxes(
                nms_boxes,
                nms_scores,
                self.confidence_threshold,
                self.iou_threshold,
            )
            if len(kept) > 0:
                for k in np.array(kept).flatten().tolist():
                    orig_idx = filtered_indices[int(k)]
                    cid = int(class_ids[orig_idx])
                    label = self._model_names[cid]
                    x1, y1, bw_px, bh_px = nms_boxes[int(k)]
                    detections.append(
                        Detection(
                            class_id=cid,
                            label=label,
                            confidence=float(confidences[orig_idx]),
                            bbox=(x1, y1, min(w - 1, x1 + bw_px), min(h - 1, y1 + bh_px)),
                            timestamp=ts,
                        )
                    )

        annotated = ObjectDetector.annotate_frame(frame, detections)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return InferenceFrameResult(
            frame_id=frame_id,
            timestamp=ts,
            detections=detections,
            annotated_frame=annotated,
            inference_time_ms=round(elapsed_ms, 2),
        )
