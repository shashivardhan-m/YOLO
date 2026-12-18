"""Unit tests for Phase 3 perception modules: ByteTrack, segmentation, depth, traffic signals, ONNX."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from autonav.config import AppConfig
from autonav.perception.depth_estimator import (
    DepthAnythingEstimator,
    DepthResult,
    TemporalDepthSmoother,
    aggregate_object_depth,
    calibrated_metric_depth,
    colorize_depth_map,
)
from autonav.perception.detector import (
    Detection,
    ModelLoadError,
    ObjectDetector,
    ONNXObjectDetector,
    compute_sha256,
)
from autonav.perception.segmentation import (
    SegFormerRoadSegmenter,
    SegmentationResult,
    blend_road_overlay,
    compute_bbox_road_overlap,
    enrich_detections_with_road_overlap,
)
from autonav.perception.tracker import ByteTracker
from autonav.perception.traffic_signal import (
    TrafficSignalClassifier,
    TrafficSignalState,
)
from tests.conftest import FakeYOLO, make_blank_frame


def test_bytetrack_persistent_ids_occlusion_and_expiration() -> None:
    tracker = ByteTracker(
        high_thresh=0.45, low_thresh=0.15, match_thresh=0.3, max_age=3, min_hits=2
    )

    # Frame 1: high-confidence car
    d1 = Detection(2, "car", 0.85, (100, 100, 180, 160), 1.0)
    out1 = tracker.update([d1])
    assert len(out1) == 1
    tid = out1[0].track_id
    assert tid == 1

    # Frame 2: car moves slightly, confirmed track
    d2 = Detection(2, "car", 0.82, (106, 102, 186, 162), 2.0)
    out2 = tracker.update([d2])
    assert out2[0].track_id == tid
    assert len(tracker.active_tracks) == 1

    # Frame 3: partial occlusion -> low-confidence detection still matched via ByteTrack stage 2!
    d3_low = Detection(2, "car", 0.22, (112, 104, 192, 164), 3.0)
    out3 = tracker.update([d3_low])
    assert len(out3) == 1
    assert out3[0].track_id == tid

    # Frames 4..8: complete disappearance expires track after max_age=3
    for _ in range(5):
        tracker.update([])
    assert tracker.all_tracks == []

    # Trajectory drawing works cleanly
    drawn = tracker.draw_trajectories(make_blank_frame())
    assert drawn.shape == (240, 320, 3)


def test_road_segmentation_overlap_and_failure_degradation() -> None:
    # Unloaded segmenter degrades gracefully without raising
    unloaded = SegFormerRoadSegmenter(local_files_only=True)
    res_unloaded = unloaded.segment(make_blank_frame())
    assert res_unloaded.available is False
    assert res_unloaded.error is not None

    # Mocked processor/model backend returning Cityscapes logits where bottom half is road (class 0)
    import torch

    class FakeSegModel:
        def to(self, _dev):
            return self

        def eval(self):
            return self

        def __call__(self, **kwargs):
            # 2 classes: class 0 = road, class 1 = building
            logits = torch.zeros((1, 2, 16, 16), dtype=torch.float32)
            logits[0, 1, :8, :] = 5.0  # top half non-road
            logits[0, 0, 8:, :] = 5.0  # bottom half road

            class Out:
                pass

            o = Out()
            o.logits = logits
            return o

    class FakeProc:
        def __call__(self, images, return_tensors="pt"):
            return {"pixel_values": torch.zeros((1, 3, 16, 16))}

    seg = SegFormerRoadSegmenter(
        device="cpu",
        backend_loader=lambda _id, _dev: (FakeProc(), FakeSegModel()),
    )
    seg.load()
    frame = make_blank_frame(width=100, height=100)
    seg_res = seg.segment(frame)
    assert seg_res.available is True
    assert seg_res.road_mask is not None
    assert 0.45 <= seg_res.road_coverage <= 0.55

    # Detection on bottom half overlaps road; detection on top half does not
    on_road_det = Detection(0, "person", 0.9, (20, 55, 60, 95), 1.0)
    off_road_det = Detection(9, "traffic light", 0.9, (20, 5, 40, 35), 1.0)
    enriched = enrich_detections_with_road_overlap([on_road_det, off_road_det], seg_res)
    assert enriched[0].road_overlap is not None and enriched[0].road_overlap > 0.8
    assert enriched[1].road_overlap == 0.0

    assert compute_bbox_road_overlap((0, 0, 10, 10), None) is None
    blended = blend_road_overlay(frame, seg_res.road_mask)
    assert blended.shape == frame.shape
    assert isinstance(SegmentationResult, type)


def test_monocular_depth_aggregation_temporal_smoothing_and_calibration() -> None:
    # Unloaded estimator degrades cleanly
    unloaded = DepthAnythingEstimator(local_files_only=True)
    res_unloaded = unloaded.estimate(make_blank_frame())
    assert res_unloaded.available is False

    import torch

    class FakeDepthModel:
        def to(self, _dev):
            return self

        def eval(self):
            return self

        def __call__(self, **kwargs):
            # Gradient: bottom closer (higher inverse depth), top farther
            grid = torch.linspace(0.0, 10.0, 16).view(1, 16, 1).expand(1, 16, 16)

            class Out:
                pass

            o = Out()
            o.predicted_depth = grid
            return o

    class FakeProc:
        def __call__(self, images, return_tensors="pt"):
            return {"pixel_values": torch.zeros((1, 3, 16, 16))}

    est = DepthAnythingEstimator(
        device="cpu",
        backend_loader=lambda _id, _dev: (FakeProc(), FakeDepthModel()),
    )
    est.load()
    depth_res = est.estimate(make_blank_frame(width=100, height=100))
    assert depth_res.available is True
    assert depth_res.unit == "relative"
    assert depth_res.relative_depth_map is not None

    near_det = Detection(2, "car", 0.9, (20, 60, 80, 95), 1.0, track_id=1)
    far_det = Detection(2, "car", 0.9, (20, 5, 80, 30), 1.0, track_id=2)
    near_val = aggregate_object_depth(near_det.bbox, depth_res.relative_depth_map)
    far_val = aggregate_object_depth(far_det.bbox, depth_res.relative_depth_map)
    assert near_val is not None and far_val is not None and near_val > far_val

    smoother = TemporalDepthSmoother(alpha=0.5)
    smoothed = smoother.smooth([near_det, far_det], depth_res)
    assert smoothed[0].relative_depth == pytest.approx(near_val, abs=1e-3)

    # Calibrated metric conversion requires positive finite scale
    meters = calibrated_metric_depth(0.8, scale=0.2, shift=0.05)
    assert meters > 0.0
    with pytest.raises(ValueError):
        calibrated_metric_depth(0.5, scale=-1.0, shift=0.0)

    colored = colorize_depth_map(depth_res.relative_depth_map, (100, 100))
    assert colored is not None and colored.shape == (100, 100, 3)

    # NaN depth map rejected
    bad_depth_res = DepthResult(True, np.full((10, 10), np.nan, dtype=np.float32), "relative", 1.0, "m")
    assert aggregate_object_depth((0, 0, 8, 8), bad_depth_res.relative_depth_map) is None


def test_traffic_signal_state_classification_and_unknown_rejection() -> None:
    clf = TrafficSignalClassifier()

    # Tiny ROI -> UNKNOWN
    tiny = np.zeros((8, 6, 3), dtype=np.uint8)
    assert clf.classify_roi(tiny).state == TrafficSignalState.UNKNOWN

    # Dark ROI -> UNKNOWN
    dark = np.zeros((60, 30, 3), dtype=np.uint8)
    assert clf.classify_roi(dark).state == TrafficSignalState.UNKNOWN

    # Synthetic RED lamp at top third
    red_roi = np.zeros((60, 30, 3), dtype=np.uint8)
    cv2.circle(red_roi, (15, 10), 6, (0, 0, 255), -1)
    assert clf.classify_roi(red_roi).state == TrafficSignalState.RED

    # Synthetic YELLOW lamp at middle third
    yellow_roi = np.zeros((60, 30, 3), dtype=np.uint8)
    cv2.circle(yellow_roi, (15, 30), 6, (0, 235, 255), -1)
    assert clf.classify_roi(yellow_roi).state == TrafficSignalState.YELLOW

    # Synthetic GREEN lamp at bottom third
    green_roi = np.zeros((60, 30, 3), dtype=np.uint8)
    cv2.circle(green_roi, (15, 50), 6, (0, 255, 0), -1)
    assert clf.classify_roi(green_roi).state == TrafficSignalState.GREEN

    # Full-frame detection classification with temporal tracking
    frame = np.zeros((120, 120, 3), dtype=np.uint8)
    frame[10:70, 20:50] = red_roi
    tl_det = Detection(9, "traffic light", 0.9, (20, 10, 50, 70), 1.0, track_id=4)
    classified = clf.classify_detections(frame, [tl_det])
    assert classified[0].signal_state == TrafficSignalState.RED.value


def test_model_checksum_verification_warmup_and_onnx_detector(tmp_path: Path) -> None:
    model_file = tmp_path / "m.pt"
    model_file.write_bytes(b"weights-content")
    digest = compute_sha256(model_file)

    det = ObjectDetector(
        model_path=model_file,
        allowed_classes=("person", "car"),
        expected_sha256=digest,
        model_factory=lambda _p: FakeYOLO(),
    )
    det.load()
    assert det.sha256 == digest
    assert det.warmup() >= 0.0

    # Wrong checksum rejected
    bad_det = ObjectDetector(
        model_path=model_file,
        allowed_classes=("person",),
        expected_sha256="0" * 64,
        model_factory=lambda _p: FakeYOLO(),
    )
    with pytest.raises(ModelLoadError, match="checksum mismatch"):
        bad_det.load()

    # Remote URL disallowed
    with pytest.raises(ModelLoadError, match="Remote model URLs"):
        ObjectDetector(model_path="https://example.com/evil.pt", allowed_classes=("person",))

    # Real ONNX Runtime check using a minimal exported ONNX graph if torch.onnx works,
    # or verifying ONNXObjectDetector missing-file rejection + config YAML load
    onnx_det = ONNXObjectDetector(
        tmp_path / "missing.onnx",
        {0: "person"},
        ("person",),
    )
    with pytest.raises(ModelLoadError, match="not found"):
        onnx_det.load()

    cfg = AppConfig.from_yaml("configs/default.yaml", overrides={"testing": True})
    assert cfg.model_variant == "yolov8n"

    # Verify ONNXObjectDetector decode + NMS pipeline
    dummy_onnx = tmp_path / "m.onnx"
    dummy_onnx.write_bytes(b"onnx")
    onnx_det2 = ONNXObjectDetector(
        dummy_onnx, {0: "person", 2: "car"}, ("person", "car"), imgsz=640
    )

    class FakeOrtInput:
        name = "images"

    class FakeOrtSession:
        def get_inputs(self):
            return [FakeOrtInput()]

        def run(self, _out_names, _feed):
            # shape (1, 4 + 3, 2): 2 candidate anchors
            arr = np.zeros((1, 7, 2), dtype=np.float32)
            # anchor 0: person at center (320, 320), size (100, 120), score 0.9
            arr[0, :4, 0] = [320.0, 320.0, 100.0, 120.0]
            arr[0, 4 + 0, 0] = 0.9
            # anchor 1: car overlapping with lower score 0.2 (below thresh)
            arr[0, :4, 1] = [100.0, 100.0, 50.0, 50.0]
            arr[0, 4 + 2, 1] = 0.2
            return [arr]

    onnx_det2._session = FakeOrtSession()
    onnx_det2._input_name = "images"
    onnx_res = onnx_det2.detect(make_blank_frame(640, 640), frame_id=1)
    assert len(onnx_res.detections) == 1
    assert onnx_res.detections[0].label == "person"
