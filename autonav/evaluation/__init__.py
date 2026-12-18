"""Research evaluation exports: metrics, datasets, benchmarks, and visualizations."""

from autonav.evaluation.benchmark import (
    ExperimentSpec,
    apply_synthetic_perturbation,
    execute_full_evaluation,
    run_robustness_suite,
    run_single_experiment,
)
from autonav.evaluation.datasets import (
    DatasetSample,
    compute_image_dhash,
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
    box_iou,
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

__all__ = [
    "BoxAnnotation",
    "box_iou",
    "evaluate_advisory_metrics",
    "evaluate_detection_metrics",
    "evaluate_tracking_metrics",
    "DatasetSample",
    "compute_image_dhash",
    "dataset_statistics",
    "detect_duplicate_frames",
    "load_bdd100k_labels",
    "load_coco_subset",
    "load_kitti_labels",
    "scene_level_split",
    "validate_dataset_integrity",
    "ExperimentSpec",
    "apply_synthetic_perturbation",
    "execute_full_evaluation",
    "run_robustness_suite",
    "run_single_experiment",
    "plot_ablation_chart",
    "plot_confusion_matrix",
    "plot_model_comparison",
    "plot_pr_curves",
    "plot_robustness_chart",
]
