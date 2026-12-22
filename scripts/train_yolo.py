"""Reproducible YOLOv8 transfer-learning training & validation pipeline (Phase 4.9)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune YOLOv8 on a local road-object dataset YAML."
    )
    parser.add_argument("--data", type=Path, required=True, help="Path to dataset data.yaml")
    parser.add_argument("--model", type=str, default="models/yolov8n.pt", help="Base checkpoint")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--project", type=Path, default=Path("runs/autonav_train"))
    parser.add_argument("--name", type=str, default="yolov8n_finetune")
    args = parser.parse_args()

    if not args.data.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {args.data}")

    baseline_model = YOLO(args.model)
    baseline_val = baseline_model.val(
        data=str(args.data), imgsz=args.imgsz, device=args.device, verbose=False
    )

    train_model = YOLO(args.model)
    train_model.train(
        data=str(args.data),
        epochs=args.epochs,
        patience=args.patience,
        imgsz=args.imgsz,
        batch=args.batch,
        seed=args.seed,
        deterministic=True,
        device=args.device,
        project=str(args.project),
        name=args.name,
    )
    tuned_val = train_model.val(
        data=str(args.data), imgsz=args.imgsz, device=args.device, verbose=False
    )

    summary = {
        "base_model": args.model,
        "dataset": str(args.data),
        "seed": args.seed,
        "epochs": args.epochs,
        "baseline_map50": float(baseline_val.box.map50),
        "baseline_map50_95": float(baseline_val.box.map),
        "finetuned_map50": float(tuned_val.box.map50),
        "finetuned_map50_95": float(tuned_val.box.map),
    }
    out_file = args.project / args.name / "comparison.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
