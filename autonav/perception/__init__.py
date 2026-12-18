"""Perception modules: detection, ByteTrack tracking, segmentation, depth, traffic signals."""

from autonav.perception.depth_estimator import (
    BaseDepthEstimator,
    DepthAnythingEstimator,
    DepthResult,
    TemporalDepthSmoother,
    aggregate_object_depth,
    calibrated_metric_depth,
    colorize_depth_map,
)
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
from autonav.perception.segmentation import (
    BaseRoadSegmenter,
    SegFormerRoadSegmenter,
    SegmentationResult,
    blend_road_overlay,
    compute_bbox_road_overlap,
    enrich_detections_with_road_overlap,
)
from autonav.perception.tracker import ByteTracker, TrackState
from autonav.perception.traffic_signal import (
    SignalObservation,
    TrafficSignalClassifier,
    TrafficSignalState,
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
    "ByteTracker",
    "TrackState",
    "BaseRoadSegmenter",
    "SegFormerRoadSegmenter",
    "SegmentationResult",
    "blend_road_overlay",
    "compute_bbox_road_overlap",
    "enrich_detections_with_road_overlap",
    "BaseDepthEstimator",
    "DepthAnythingEstimator",
    "DepthResult",
    "TemporalDepthSmoother",
    "aggregate_object_depth",
    "calibrated_metric_depth",
    "colorize_depth_map",
    "SignalObservation",
    "TrafficSignalClassifier",
    "TrafficSignalState",
]
