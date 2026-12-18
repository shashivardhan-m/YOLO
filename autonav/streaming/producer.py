"""Per-frame perception pipeline executing detection, tracking, segmentation, depth, and advisory."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from autonav.advisory.evaluator import AdvisoryAssessment, evaluate_advisory
from autonav.advisory.temporal_filter import TemporalAdvisoryFilter
from autonav.config import AppConfig
from autonav.perception.depth_estimator import (
    BaseDepthEstimator,
    DepthResult,
    TemporalDepthSmoother,
    colorize_depth_map,
)
from autonav.perception.detector import BaseObjectDetector, Detection, ObjectDetector
from autonav.perception.segmentation import (
    BaseRoadSegmenter,
    SegmentationResult,
    blend_road_overlay,
    enrich_detections_with_road_overlap,
)
from autonav.perception.tracker import ByteTracker
from autonav.perception.traffic_signal import TrafficSignalClassifier
from autonav.utils.performance import LatencyTracker


@dataclass
class ProcessedFrameOutput:
    """Complete output of perception + advisory pipeline for a single video frame."""

    frame_id: int
    timestamp: float
    detections: list[Detection]
    advisory: AdvisoryAssessment
    annotated_frame: np.ndarray
    inference_time_ms: float
    end_to_end_ms: float
    segmentation_available: bool | None = None
    depth_available: bool | None = None
    skipped: bool = False


class FramePerceptionPipeline:
    """Session-scoped perception coordinator honoring feature flags and adaptive frame skipping."""

    def __init__(
        self,
        config: AppConfig,
        detector: BaseObjectDetector,
        *,
        segmenter: BaseRoadSegmenter | None = None,
        depth_estimator: BaseDepthEstimator | None = None,
        signal_classifier: TrafficSignalClassifier | None = None,
        show_segmentation_overlay: bool = True,
        show_depth_inset: bool = False,
    ) -> None:
        self.config = config
        self.detector = detector
        self.segmenter = segmenter
        self.depth_estimator = depth_estimator
        self.signal_classifier = signal_classifier or TrafficSignalClassifier()
        self.show_segmentation_overlay = show_segmentation_overlay
        self.show_depth_inset = show_depth_inset

        self.tracker = (
            ByteTracker(
                high_thresh=config.tracker_high_thresh,
                low_thresh=config.tracker_low_thresh,
                match_thresh=config.tracker_match_thresh,
                max_age=config.tracker_max_age,
                min_hits=config.tracker_min_hits,
            )
            if config.enable_tracking
            else None
        )
        self.depth_smoother = TemporalDepthSmoother()
        self.temporal_filter = (
            TemporalAdvisoryFilter() if config.enable_temporal_filter else None
        )
        self.latency_tracker = LatencyTracker()

        self._last_seg: SegmentationResult | None = None
        self._last_depth: DepthResult | None = None
        self._last_detections: list[Detection] = []
        self._last_advisory: AdvisoryAssessment | None = None

    def process_frame(
        self, frame: np.ndarray, *, frame_id: int, timestamp: float
    ) -> ProcessedFrameOutput:
        """Process one BGR frame through enabled Phase 1–3 CV modules."""
        t0 = time.perf_counter()

        # Optional adaptive frame skipping for CPU-constrained environments
        if (
            self.config.frame_skip > 0
            and frame_id > 1
            and ((frame_id - 1) % (self.config.frame_skip + 1)) != 0
            and self._last_advisory is not None
        ):
            annotated = ObjectDetector.annotate_frame(frame, self._last_detections)
            if self.tracker is not None:
                annotated = self.tracker.draw_trajectories(annotated)
            e2e_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return ProcessedFrameOutput(
                frame_id=frame_id,
                timestamp=timestamp,
                detections=list(self._last_detections),
                advisory=self._last_advisory,
                annotated_frame=annotated,
                inference_time_ms=0.0,
                end_to_end_ms=e2e_ms,
                skipped=True,
            )

        inf_result = self.detector.detect(frame, frame_id=frame_id, timestamp=timestamp)
        detections = list(inf_result.detections)

        if self.tracker is not None:
            detections = self.tracker.update(detections)

        if self.config.enable_traffic_signal:
            detections = self.signal_classifier.classify_detections(frame, detections)

        seg_available: bool | None = None
        if self.config.enable_segmentation:
            if self.segmenter is not None and self.segmenter.is_loaded:
                if (
                    self._last_seg is None
                    or (frame_id - 1) % self.config.segmentation_interval == 0
                ):
                    self._last_seg = self.segmenter.segment(frame)
                seg_available = self._last_seg.available
                detections = enrich_detections_with_road_overlap(
                    detections, self._last_seg
                )
            else:
                seg_available = False

        depth_available: bool | None = None
        if self.config.enable_depth:
            if self.depth_estimator is not None and self.depth_estimator.is_loaded:
                if (
                    self._last_depth is None
                    or (frame_id - 1) % self.config.depth_interval == 0
                ):
                    self._last_depth = self.depth_estimator.estimate(frame)
                depth_available = self._last_depth.available
                detections = self.depth_smoother.smooth(detections, self._last_depth)
            else:
                depth_available = False

        advisory = evaluate_advisory(
            detections,
            frame_id=frame_id,
            timestamp=timestamp,
            hazard_classes=self.config.hazard_classes,
            camera_available=True,
            segmentation_available=seg_available,
            depth_available=depth_available,
        )
        if self.temporal_filter is not None:
            advisory = self.temporal_filter.update(advisory)

        annotated = frame.copy()
        if (
            self.show_segmentation_overlay
            and self._last_seg is not None
            and self._last_seg.available
        ):
            annotated = blend_road_overlay(annotated, self._last_seg.road_mask)

        annotated = ObjectDetector.annotate_frame(annotated, detections)
        if self.tracker is not None:
            annotated = self.tracker.draw_trajectories(annotated)

        if (
            self.show_depth_inset
            and self._last_depth is not None
            and self._last_depth.available
            and self._last_depth.relative_depth_map is not None
        ):
            colored = colorize_depth_map(
                self._last_depth.relative_depth_map,
                (max(60, frame.shape[0] // 4), max(80, frame.shape[1] // 4)),
            )
            if colored is not None:
                ih, iw = colored.shape[:2]
                annotated[8 : 8 + ih, annotated.shape[1] - iw - 8 : annotated.shape[1] - 8] = colored

        e2e_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.latency_tracker.record(
            inference_ms=inf_result.inference_time_ms,
            end_to_end_ms=e2e_ms,
        )
        self._last_detections = detections
        self._last_advisory = advisory

        return ProcessedFrameOutput(
            frame_id=frame_id,
            timestamp=timestamp,
            detections=detections,
            advisory=advisory,
            annotated_frame=annotated,
            inference_time_ms=inf_result.inference_time_ms,
            end_to_end_ms=e2e_ms,
            segmentation_available=seg_available,
            depth_available=depth_available,
        )

    def metrics_summary(self) -> dict[str, Any]:
        """Return live latency and tracker stats."""
        summary: dict[str, Any] = dict(self.latency_tracker.summary())
        if self.tracker is not None:
            summary["tracker"] = self.tracker.stats()
        return summary
