"""Matplotlib visualization generators for research evaluation charts."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_model_comparison(
    rows: Sequence[dict[str, Any]], output_path: Path
) -> Path:
    """Plot inference FPS and mean latency across benchmarked configurations."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    names = [str(r["experiment"]) for r in rows]
    fps_vals = [float(r["inference_fps"]) for r in rows]
    lat_vals = [float(r["mean_inference_ms"]) for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    x = np.arange(len(names))

    axes[0].bar(x, fps_vals, color="#00b894")
    axes[0].set_title("Inference Throughput (FPS)")
    axes[0].set_ylabel("Frames / sec")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=25, ha="right", fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(x, lat_vals, color="#0984e3")
    axes[1].set_title("Mean Frame Latency (ms)")
    axes[1].set_ylabel("Milliseconds")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=25, ha="right", fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_ablation_chart(
    rows: Sequence[dict[str, Any]], output_path: Path
) -> Path:
    """Plot alert flicker count and stability across ablation configurations."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    names = [str(r["configuration"]) for r in rows]
    flickers = [float(r["alert_flicker_count"]) for r in rows]
    stabilities = [float(r["alert_stability"]) for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    x = np.arange(len(names))

    axes[0].bar(x, flickers, color="#e17055")
    axes[0].set_title("Advisory State Flickers (Lower = More Stable)")
    axes[0].set_ylabel("State Transitions")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(x, stabilities, color="#00cec9")
    axes[1].set_title("Advisory Stability Score")
    axes[1].set_ylabel("Stability (0-1)")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_robustness_chart(
    rows: Sequence[dict[str, Any]], output_path: Path
) -> Path:
    """Plot detection retention and mean confidence across perturbation conditions."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    conditions = [str(r["condition"]) for r in rows]
    retention = [float(r["detection_retention_ratio"]) * 100.0 for r in rows]
    mean_conf = [float(r["mean_confidence"]) for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    x = np.arange(len(conditions))

    axes[0].bar(x, retention, color="#6c5ce7")
    axes[0].set_title("Detection Count vs Clean Baseline (%)")
    axes[0].set_ylabel("Retention (%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(conditions, rotation=25, ha="right", fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(x, mean_conf, color="#fdcb6e")
    axes[1].set_title("Mean Detection Confidence Under Perturbation")
    axes[1].set_ylabel("Confidence")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(conditions, rotation=25, ha="right", fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_confusion_matrix(
    matrix: Sequence[Sequence[int]],
    labels: Sequence[str],
    output_path: Path,
) -> Path:
    """Render confusion matrix heatmap from evaluated predictions."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(matrix, dtype=np.int64)
    fig, ax = plt.subplots(figsize=(7.5, 6.0))
    im = ax.imshow(arr, cmap="Blues")
    fig.colorbar(im, ax=ax)

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground Truth")
    ax.set_title("Detection Confusion Matrix")

    thresh = arr.max() / 2.0 if arr.size else 0.0
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(
                j,
                i,
                str(arr[i, j]),
                ha="center",
                va="center",
                color="white" if arr[i, j] > thresh else "black",
                fontsize=7,
            )

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_pr_curves(
    pr_curves: dict[str, dict[str, list[float]]], output_path: Path
) -> Path:
    """Render Precision-Recall curves for classes with non-empty data."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.0, 5.0))
    plotted = 0
    for cls_name, curve in pr_curves.items():
        rec = curve.get("recall", [])
        prec = curve.get("precision", [])
        if rec and prec:
            ax.plot(rec, prec, label=cls_name)
            plotted += 1
    ax.set_title("Precision-Recall Curves")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0.0, 1.05)
    ax.set_ylim(0.0, 1.05)
    ax.grid(alpha=0.3)
    if plotted > 0:
        ax.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
