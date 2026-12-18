"""Backward-compatibility shim re-exporting autonav.perception.detector."""

from autonav.perception.detector import (
    BaseObjectDetector,
    ClassConfigurationError,
    Detection,
    InferenceError,
    InferenceFrameResult,
    ModelLoadError,
    ObjectDetector,
    ONNXObjectDetector,
    compute_sha256,
    normalize_model_names,
    resolve_device,
    validate_model_classes,
)

__all__ = [
    "BaseObjectDetector",
    "ClassConfigurationError",
    "Detection",
    "InferenceError",
    "InferenceFrameResult",
    "ModelLoadError",
    "ObjectDetector",
    "ONNXObjectDetector",
    "compute_sha256",
    "normalize_model_names",
    "resolve_device",
    "validate_model_classes",
]
