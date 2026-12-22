"""CLI script to execute reproducible Phase 4 benchmark, ablation, and robustness studies."""

from __future__ import annotations

import argparse
from pathlib import Path

from autonav.evaluation.benchmark import execute_full_evaluation
from autonav.perception.depth_estimator import BaseDepthEstimator, MiDaSDepthEstimator
from autonav.utils.logging_config import configure_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AutoNav AI Phase 4 evaluation.")
    parser.add_argument("--video", type=Path, default=Path("data/samples/input.mp4"))
    parser.add_argument("--model", type=Path, default=Path("models/yolov8n.pt"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--frames", type=int, default=45)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--with-midas", action="store_true")
    args = parser.parse_args()

    configure_logging("INFO")
    depth_est: BaseDepthEstimator | None = None
    if args.with_midas:
        est = MiDaSDepthEstimator(device=args.device)
        est.load()
        depth_est = est

    result = execute_full_evaluation(
        video_path=args.video,
        model_path=args.model,
        reports_dir=args.reports_dir,
        max_frames=args.frames,
        device=args.device,
        depth_estimator=depth_est,
    )
    print(f"Completed {len(result['experiments'])} experiments -> {args.reports_dir}")


if __name__ == "__main__":
    main()
