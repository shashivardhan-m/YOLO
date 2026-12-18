# Model Card — AutoNav AI Perception Models

## Primary Baseline Model: Ultralytics YOLOv8n
- **File:** `yolov8n.pt` (6,534,387 bytes)
- **SHA-256:** `31e20dde3def09e2cf938c7be6fe23d9150bbbe503982af13345706515f2ef95`
- **Architecture:** YOLOv8 nano (C2f backbone + SPPF + decoupled anchor-free Detect head), pretrained on MS COCO (80 classes).
- **Configured Road Classes:** `person` (0), `bicycle` (1), `car` (2), `motorcycle` (3), `bus` (5), `train` (6), `truck` (7), `traffic light` (9), `stop sign` (11).
- **Provenance & Safety:** Pickle globals inspected (only standard `torch.nn` and `ultralytics.nn` layers). Remote URL loading is blocked; optional SHA-256 verification supported via `AUTONAV_MODEL_SHA256`.

## Optional Phase 3 Perception Modules
1. **Multi-Object Tracker:** ByteTrack (`autonav/perception/tracker.py`) — Kalman constant-velocity state + two-stage IoU Hungarian matching (no external model weights).
2. **Monocular Depth Estimator:**
   - `MiDaSDepthEstimator` (`intel-isl/MiDaS` `MiDaS_small`, MIT license) — verified locally on `input.mp4` (`relative` inverse depth in `[0, 1]`, **not** metric meters unless calibrated).
   - `DepthAnythingEstimator` (`depth-anything/Depth-Anything-V2-Small-hf`, Apache-2.0) — supported when HuggingFace weights are cached locally.
3. **Road Segmentation:** `SegFormerRoadSegmenter` (`nvidia/segformer-b0-finetuned-cityscapes-512-1024`) — Cityscapes road class (`id=0`) semantic segmentation; degrades safely to `available=False` when weights are absent.
4. **Traffic Signal Classifier:** `TrafficSignalClassifier` — ROI HSV + spatial-thirds heuristic classifier outputting `RED`, `YELLOW`, `GREEN`, or `UNKNOWN` with strict ambiguity rejection.

## Intended Use & Out-of-Scope Uses
- **Intended:** Academic research, computer vision benchmarking, and simulation-only observational advisory demonstrations.
- **Out-of-Scope:** Real-world vehicle control, ADAS safety-critical actuation, braking, or steering decisions.

## Third-Party Attribution & Licenses
- Ultralytics YOLOv8 (`AGPL-3.0`), PyTorch (`BSD-3-Clause`), OpenCV (`Apache-2.0`), Flask/Werkzeug (`BSD-3-Clause`), MiDaS (`MIT`), SegFormer (`NVIDIA Source Code / Apache-2.0`), Colorlib legacy CSS (`static/css/style1.css`, `CC BY 3.0`).
