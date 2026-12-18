"""Typed request/response parsing schemas for AutoNav API routes."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from flask import Request


@dataclass(frozen=True)
class StartStreamRequest:
    """Parsed payload for POST /start_stream."""

    source: str
    filename: str
    show_segmentation_overlay: bool = True
    show_depth_inset: bool = False

    @classmethod
    def from_request(cls, req: Request) -> StartStreamRequest:
        """Parse JSON or form-encoded start_stream payload."""
        payload = req.get_json(silent=True)
        if isinstance(payload, dict):
            return cls(
                source=str(payload.get("source", "live")),
                filename=str(payload.get("filename", "")),
                show_segmentation_overlay=bool(
                    payload.get("show_segmentation_overlay", True)
                ),
                show_depth_inset=bool(payload.get("show_depth_inset", False)),
            )
        return cls(
            source=req.form.get("source", "live"),
            filename=req.form.get("filename", ""),
            show_segmentation_overlay=req.form.get("show_segmentation_overlay", "true").lower()
            != "false",
            show_depth_inset=req.form.get("show_depth_inset", "false").lower() == "true",
        )


def parse_settings_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate and extract runtime settings updates from JSON payload."""
    parsed: dict[str, Any] = {}
    for float_key in ("confidence_threshold", "iou_threshold"):
        if float_key in payload and payload[float_key] is not None:
            val = float(payload[float_key])
            if not math.isfinite(val):
                raise ValueError(f"{float_key} must be finite.")
            parsed[float_key] = val

    if "inference_imgsz" in payload and payload["inference_imgsz"] is not None:
        parsed["inference_imgsz"] = int(payload["inference_imgsz"])

    for bool_key in (
        "enable_tracking",
        "enable_segmentation",
        "enable_depth",
        "enable_traffic_signal",
        "enable_temporal_filter",
    ):
        if bool_key in payload and payload[bool_key] is not None:
            parsed[bool_key] = bool(payload[bool_key])

    if "model_path" in payload and payload["model_path"]:
        parsed["model_path"] = str(payload["model_path"])

    return parsed


def load_research_reports(reports_dir: Path = Path("reports")) -> dict[str, Any]:
    """Load real generated experimental reports from reports/ without fabricating data."""
    data: dict[str, Any] = {
        "available": False,
        "baseline_results": None,
        "model_comparison": [],
        "performance_metrics": [],
        "ablation_results": [],
        "robustness_results": [],
        "blocked_manifest": None,
        "figures": [],
    }
    if not reports_dir.exists():
        return data

    def _read_csv(path: Path) -> list[dict[str, str]]:
        if not path.exists():
            return []
        with path.open("r", encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh))

    baseline_path = reports_dir / "baseline_results.json"
    if baseline_path.exists():
        try:
            data["baseline_results"] = json.loads(
                baseline_path.read_text(encoding="utf-8")
            )
            data["available"] = True
        except Exception:
            pass

    blocked_path = reports_dir / "blocked_experiments.json"
    if blocked_path.exists():
        try:
            data["blocked_manifest"] = json.loads(
                blocked_path.read_text(encoding="utf-8")
            )
        except Exception:
            pass

    for key, filename in (
        ("model_comparison", "model_comparison.csv"),
        ("performance_metrics", "performance_metrics.csv"),
        ("ablation_results", "ablation_results.csv"),
        ("robustness_results", "robustness_results.csv"),
    ):
        rows = _read_csv(reports_dir / filename)
        if rows:
            data[key] = rows
            data["available"] = True

    fig_dir = reports_dir / "figures"
    if fig_dir.exists():
        data["figures"] = sorted(p.name for p in fig_dir.glob("*.png"))

    return data
