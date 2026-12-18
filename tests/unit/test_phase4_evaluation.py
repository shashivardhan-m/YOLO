"""Unit tests for Phase 4 evaluation metrics, dataset validation, and visualizations."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from autonav.evaluation.benchmark import (
    apply_synthetic_perturbation,
    execute_full_evaluation,
    run_robustness_suite,
)
from autonav.evaluation.datasets import (
    DatasetSample,
    dataset_statistics,
    detect_duplicate_frames,
    load_bdd100k_labels,
    load_coco_subset,
    load_kitti_labels,
    scene_level_split,
    validate_dataset_integrity,
)
from autonav.evaluation.metrics import (
    BoxAnnotation,
    evaluate_advisory_metrics,
    evaluate_detection_metrics,
    evaluate_tracking_metrics,
)
from autonav.evaluation.visualization import (
    plot_ablation_chart,
    plot_confusion_matrix,
    plot_model_comparison,
    plot_pr_curves,
    plot_robustness_chart,
)
from autonav.perception.detector import ObjectDetector
from tests.conftest import FakeYOLO, create_valid_mp4_file, make_blank_frame


def test_detection_and_tracking_metrics_exact_and_edge_cases() -> None:
    gt = [
        BoxAnnotation(1, "person", (10, 10, 50, 80), track_id=1),
        BoxAnnotation(1, "car", (100, 100, 200, 180), track_id=2),
        BoxAnnotation(2, "person", (14, 12, 54, 82), track_id=1),
        BoxAnnotation(2, "car", (105, 100, 205, 180), track_id=2),
    ]
    preds = [
        BoxAnnotation(1, "person", (10, 10, 50, 80), confidence=0.95, track_id=10),
        BoxAnnotation(1, "car", (100, 100, 200, 180), confidence=0.90, track_id=20),
        BoxAnnotation(2, "person", (14, 12, 54, 82), confidence=0.92, track_id=10),
        # ID switch on car in frame 2 (20 -> 99) + 1 false positive
        BoxAnnotation(2, "car", (105, 100, 205, 180), confidence=0.85, track_id=99),
        BoxAnnotation(2, "bicycle", (300, 300, 340, 350), confidence=0.40, track_id=30),
    ]

    det_m = evaluate_detection_metrics(
        gt, preds, classes=("person", "car", "bicycle")
    )
    assert det_m["true_positives"] == 4
    assert det_m["false_positives"] == 1
    assert det_m["false_negatives"] == 0
    assert det_m["recall"] == pytest.approx(1.0)
    assert det_m["precision"] == pytest.approx(0.8)
    assert det_m["map50"] > 0.9

    trk_m = evaluate_tracking_metrics(gt, preds)
    assert trk_m["available"] is True
    assert trk_m["id_switches"] == 1
    assert 0.0 < trk_m["idf1"] < 1.0
    assert 0.0 < trk_m["hota"] <= 1.0

    no_gt_trk = evaluate_tracking_metrics(
        [BoxAnnotation(1, "person", (0, 0, 10, 10))], preds
    )
    assert no_gt_trk["available"] is False


def test_advisory_metrics_with_and_without_ground_truth() -> None:
    states = [
        "POTENTIAL_HAZARD",
        "NO_RELEVANT_DETECTION",
        "POTENTIAL_HAZARD",
        "POTENTIAL_HAZARD",
    ]
    gt_hazards = [True, False, False, True]
    res = evaluate_advisory_metrics(
        states,
        duration_sec=60.0,
        annotated_hazards=gt_hazards,
        detection_to_alert_latencies_ms=[12.0, 18.0],
    )
    assert res["alert_flicker_count"] == 2
    assert res["false_alerts_per_minute"] == pytest.approx(1.0)
    assert res["missed_annotated_hazard_rate"] == pytest.approx(0.0)
    assert res["detection_to_alert_latency_ms"] == pytest.approx(15.0)

    with pytest.raises(ValueError, match="length"):
        evaluate_advisory_metrics(states, duration_sec=10.0, annotated_hazards=[True])


def test_dataset_loaders_integrity_duplicate_detection_and_scene_split(
    tmp_path: Path,
) -> None:
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    img1 = img_dir / "s1_0.jpg"
    img2 = img_dir / "s1_1.jpg"
    img3 = img_dir / "s2_0.jpg"

    rng = np.random.default_rng(7)
    frame_a = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)
    frame_b = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)
    cv2.imwrite(str(img1), frame_a)
    cv2.imwrite(str(img2), frame_a)  # exact duplicate of img1
    cv2.imwrite(str(img3), frame_b)

    # COCO loader
    coco_json = tmp_path / "coco.json"
    coco_json.write_text(
        json.dumps(
            {
                "categories": [{"id": 1, "name": "person"}, {"id": 4, "name": "motorcycle"}],
                "images": [
                    {"id": 1, "file_name": "s1_0.jpg", "width": 160, "height": 120, "scene_id": "scene_1"},
                    {"id": 2, "file_name": "s1_1.jpg", "width": 160, "height": 120, "scene_id": "scene_1"},
                    {"id": 3, "file_name": "s2_0.jpg", "width": 160, "height": 120, "scene_id": "scene_2"},
                ],
                "annotations": [
                    {"id": 1, "image_id": 1, "category_id": 4, "bbox": [10, 10, 40, 50]},
                    {"id": 2, "image_id": 3, "category_id": 1, "bbox": [20, 20, 30, 60]},
                ],
            }
        ),
        encoding="utf-8",
    )
    samples = load_coco_subset(coco_json, img_dir)
    assert len(samples) == 3

    integrity = validate_dataset_integrity(samples)
    assert integrity["valid"] is True
    assert "2" in integrity["empty_annotation_samples"]

    dups = detect_duplicate_frames(samples)
    assert len(dups) == 1

    # Scene-level split ensures scene_1 never appears in multiple splits
    extra = [
        DatasetSample(f"x{i}", f"scene_{i}", img3, 160, 120, ())
        for i in range(10, 18)
    ]
    splits = scene_level_split([*samples, *extra], val_ratio=0.2, test_ratio=0.2, seed=42)
    train_scenes = {s.scene_id for s in splits["train"]}
    val_scenes = {s.scene_id for s in splits["val"]}
    test_scenes = {s.scene_id for s in splits["test"]}
    assert train_scenes.isdisjoint(val_scenes)
    assert train_scenes.isdisjoint(test_scenes)
    assert val_scenes.isdisjoint(test_scenes)

    stats = dataset_statistics(samples)
    assert stats["num_scenes"] == 2
    assert stats["class_distribution"]["motorcycle"] == 1

    # KITTI and BDD100K parsers
    kitti_txt = tmp_path / "0001_00.txt"
    kitti_txt.write_text("Cyclist 0 0 0 10 20 50 70 0 0 0 0 0 0 0\n", encoding="utf-8")
    ks = load_kitti_labels(kitti_txt, img1)
    assert ks.annotations[0].class_name == "bicycle"

    bdd_json = tmp_path / "bdd.json"
    bdd_json.write_text(
        json.dumps(
            [
                {
                    "name": "s2_0.jpg",
                    "videoName": "vid1",
                    "labels": [
                        {"category": "pedestrian", "id": 5, "box2d": {"x1": 5, "y1": 5, "x2": 30, "y2": 60}}
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    bs = load_bdd100k_labels(bdd_json, img_dir)
    assert bs[0].annotations[0].class_name == "person"
    assert bs[0].annotations[0].track_id == 5


def test_visualizations_and_robustness_suite(tmp_path: Path) -> None:
    model_file = tmp_path / "m.pt"
    model_file.write_bytes(b"w")
    det = ObjectDetector(
        model_path=model_file,
        allowed_classes=("person", "car"),
        model_factory=lambda _p: FakeYOLO(
            detections_per_call=[[([10, 10, 60, 60], 0, 0.9)]]
        ),
    )
    det.load()

    frames = [make_blank_frame() for _ in range(3)]
    rob = run_robustness_suite(det, frames)
    assert len(rob) == 8
    assert apply_synthetic_perturbation(frames[0], "synthetic_night_low_light").shape == frames[0].shape

    p1 = plot_model_comparison(
        [{"experiment": "Exp A", "inference_fps": 25.0, "mean_inference_ms": 40.0}],
        tmp_path / "cmp.png",
    )
    p2 = plot_ablation_chart(
        [{"configuration": "cfg1", "alert_flicker_count": 2, "alert_stability": 0.9}],
        tmp_path / "abl.png",
    )
    p3 = plot_robustness_chart(
        [{"condition": "clean", "detection_retention_ratio": 1.0, "mean_confidence": 0.85}],
        tmp_path / "rob.png",
    )
    p4 = plot_confusion_matrix([[5, 1], [0, 3]], ["person", "bg"], tmp_path / "cm.png")
    p5 = plot_pr_curves({"person": {"recall": [0.5, 1.0], "precision": [1.0, 0.8]}}, tmp_path / "pr.png")
    for p in (p1, p2, p3, p4, p5):
        assert p.exists() and p.stat().st_size > 100


def test_execute_full_evaluation_generates_all_reports_and_figures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = create_valid_mp4_file(tmp_path / "sample.mp4", num_frames=6)
    model_file = tmp_path / "yolov8n.pt"
    model_file.write_bytes(b"weights")
    rep_dir = tmp_path / "reports"

    monkeypatch.setattr(
        "autonav.evaluation.benchmark.ObjectDetector",
        lambda *a, **kw: ObjectDetector(
            model_path=model_file,
            allowed_classes=kw.get("allowed_classes", ("person", "car")),
            confidence_threshold=kw.get("confidence_threshold", 0.35),
            device="cpu",
            model_factory=lambda _p: FakeYOLO(
                detections_per_call=[[([10, 10, 60, 60], 0, 0.9)]]
            ),
        ),
    )

    out = execute_full_evaluation(
        video_path=video,
        model_path=model_file,
        reports_dir=rep_dir,
        max_frames=5,
        device="cpu",
    )
    assert len(out["experiments"]) == 3
    for fname in (
        "baseline_results.json",
        "model_comparison.csv",
        "performance_metrics.csv",
        "ablation_results.csv",
        "robustness_results.csv",
        "blocked_experiments.json",
        "experiment_summary.md",
        "failure_analysis.md",
        "figures/model_comparison.png",
        "figures/ablation_study.png",
        "figures/robustness_evaluation.png",
    ):
        assert (rep_dir / fname).exists(), f"Missing {fname}"
