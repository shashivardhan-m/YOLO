# AutoNav AI — Real-Time Road Perception and Obstacle Hazard Assessment Using YOLO

> **Responsible-Use & Simulation Notice:** AutoNav AI is an academic, simulation-only computer vision perception and observational hazard-assessment platform. It does **not** issue steering, braking, or acceleration commands and must **never** be used for real-world vehicle actuation or safety-critical driving control.

## Project Overview
AutoNav AI transforms a single-file B.Tech YOLOv8n obstacle-detection prototype into a modular, security-hardened, concurrency-safe road perception research system built with **Python**, **Ultralytics YOLOv8**, **OpenCV**, **PyTorch**, **ONNX Runtime**, and **Flask**.

### Problem Statement & Research Motivation
Early academic YOLO demos commonly suffer from critical engineering and safety flaws: class mismatches (`motorbike` vs. COCO `motorcycle`), unsafe movement commands (`"ROAD CLEAR - MOVE FORWARD"` on zero detections), signal-priority bugs (traffic lights masking pedestrians), shared global stream state across users, unbounded queues, and path-traversal/upload vulnerabilities. Beyond fixing those baseline failures, this project investigates:
> *Can multi-object tracking (ByteTrack), road-scene context (semantic road overlap & monocular relative depth), and uncertainty-aware temporal filtering reduce transient obstacle-alert flickering while preserving acceptable processing latency?*

### Key Contributions
- **Hardened Real-Time Inference & Streaming:** Per-session `StreamSessionManager` with atomic capacity reservations, per-owner startup locks, single-owner `VideoCapture` lifecycle, bounded queues, and synchronized MJPEG + SSE (`/events_stream`) delivery.
- **Safety-First Observational Advisory:** Replaces vehicle actuation commands with `AdvisoryState` (`POTENTIAL_HAZARD`, `OBJECT_DETECTED`, `MULTIPLE_OBJECTS_DETECTED`, `NO_RELEVANT_DETECTION`, `INSUFFICIENT_INFORMATION`, `CAMERA_UNAVAILABLE`, `INFERENCE_ERROR`), uncertainty scoring, and temporal hysteresis filtering.
- **Modular Phase 3 Computer Vision Pipeline:** Multi-variant YOLO + ONNX Runtime + FP16 support, SHA-256 checkpoint verification, ByteTrack (Kalman + 2-stage Hungarian IoU), SegFormer Cityscapes road-overlap analysis, `MiDaS_small` / Depth Anything V2 relative depth estimation, and `TrafficSignalClassifier` (`RED`/`YELLOW`/`GREEN`/`UNKNOWN`).
- **7-View Dark Research Dashboard:** Overview, Live Detection (Start/Pause/Resume/Stop + overlays + export), Video Analysis (drag-and-drop + progress bar), Model Comparison, Research Analytics, Settings, and System Health.
- **Reproducible Evaluation & DevOps:** Detection/tracking/advisory/performance metrics, COCO/KITTI/BDD100K parsers with scene-level splitting and dHash duplicate detection, GitHub Actions CI, Docker/Compose, and 67 automated tests at **90%** coverage.

---

## Architecture

```text
Browser Dashboard (HTML/CSS/JS + MJPEG + SSE)
        │
        ▼
Flask App Factory (autonav/app.py + api/routes.py + CSRF/RateLimiter/Headers)
        │
        ├──► UploadManager (UUID storage, magic-byte + OpenCV validation, TTL cleanup)
        ├──► ModelManager (YOLOv8n/s/m, ONNX, SHA-256 provenance, warm-up)
        └──► StreamSessionManager (per-owner lock + atomic capacity reservation)
                  └──► StreamSession Producer Thread (single VideoCapture owner)
                            └──► FramePerceptionPipeline
                                   ├── ObjectDetector (YOLOv8 / ONNX)
                                   ├── ByteTracker (Kalman + 2-stage IoU)
                                   ├── SegFormerRoadSegmenter (optional)
                                   ├── MiDaS / DepthAnythingV2 (optional)
                                   ├── TrafficSignalClassifier (optional)
                                   └── Uncertainty + TemporalAdvisoryFilter
```

---

## Technology Stack
- **Backend & Web:** Python 3.11+, Flask 3.1, Werkzeug 3.1, Jinja2, Server-Sent Events (SSE), MJPEG
- **Computer Vision & ML:** Ultralytics YOLOv8, PyTorch, TorchVision, OpenCV, ONNX Runtime, SciPy, timm, Transformers
- **Evaluation & Visualization:** NumPy, Matplotlib, psutil
- **Quality & DevOps:** Pytest, pytest-cov, Ruff, Mypy, pre-commit, GitHub Actions, Docker

---

## Installation & Setup

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-dev.txt  # optional: testing, linting, type checking
cp .env.example .env
```

### Model & Dataset Setup
- **Baseline weights:** `yolov8n.pt` (SHA-256 `31e20dde3def09e2cf938c7be6fe23d9150bbbe503982af13345706515f2ef95`) is verified in the project root. Additional local `.pt`/`.onnx` models can be placed in `models/`.
- **Sample media:** Local unlabeled `.mp4` clips (`input.mp4`, `inp.mp4`, `input_video.mp4`, `2.mp4`, `drive.mp4`) are preserved in the root; `drive.mp4` and `input.mp4` are identical files.
- **External datasets:** COCO, KITTI, and BDD100K are supported via `autonav/evaluation/datasets.py` (`load_coco_subset`, `load_kitti_labels`, `load_bdd100k_labels`) when downloaded locally by the user. See [docs/DATASET.md](file:///Users/shashivardhanreddymallepally/Downloads/AutoNav%20AI%20Real-Time%20Obstacle%20Detection%20for%20Autonomous%20Vehicles%20Using%20YOLO/docs/DATASET.md).

---

## Execution & Testing Commands

```bash
# Run web application
export AUTONAV_SECRET_KEY="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
python final.py

# Run lightweight CI tests (mocked)
pytest -m "not integration" --cov=autonav --cov-report=term-missing

# Run all tests including real YOLOv8n + MiDaS integration tests
pytest --cov=autonav --cov-report=term-missing

# Lint & type check
ruff check autonav final.py scripts tests
mypy autonav scripts

# Run reproducible Phase 4 experiments
PYTHONPATH=. python scripts/run_experiments.py --video input.mp4 --frames 45 --device cpu --with-midas
```

---

## Experimental Results (Measured on `input.mp4`, 45 frames, CPU)

| Experiment | Detections | Unique Tracks | Inf FPS | E2E FPS | Mean Inf (ms) | Flickers | Stability |
|---|---:|---:|---:|---:|---:|---:|---:|
| Exp A: Legacy Baseline (`conf=0.25`, no `motorcycle`, no filter) | 8 | 0 | 37.41 | 36.95 | 26.73 | 3 | 0.9318 |
| Exp B: Corrected YOLOv8n (`conf=0.35`, `motorcycle` enabled) | 4 | 0 | 36.18 | 35.75 | 27.64 | 1 | 0.9773 |
| Exp C: YOLOv8n + ByteTrack + Signal + Temporal Filter | 4 | 1 | 35.04 | 34.47 | 28.54 | 1 | 0.9773 |
| Exp E: + `MiDaS_small` Monocular Depth & Uncertainty | 4 | 1 | 34.84 | 3.17 | 28.70 | 1 | 0.9773 |

*Ground-truth detection mAP and tracking IDF1/MOTA/HOTA are marked as **Blocked** locally because external annotated datasets (BDD100K/KITTI/COCO val2017) are not bundled in the repository (`reports/blocked_experiments.json`).*

---

## Documentation Index
- [Architecture](file:///Users/shashivardhanreddymallepally/Downloads/AutoNav%20AI%20Real-Time%20Obstacle%20Detection%20for%20Autonomous%20Vehicles%20Using%20YOLO/docs/ARCHITECTURE.md) | [API Reference](file:///Users/shashivardhanreddymallepally/Downloads/AutoNav%20AI%20Real-Time%20Obstacle%20Detection%20for%20Autonomous%20Vehicles%20Using%20YOLO/docs/API_REFERENCE.md) | [Model Card](file:///Users/shashivardhanreddymallepally/Downloads/AutoNav%20AI%20Real-Time%20Obstacle%20Detection%20for%20Autonomous%20Vehicles%20Using%20YOLO/docs/MODEL_CARD.md) | [Dataset Guide](file:///Users/shashivardhanreddymallepally/Downloads/AutoNav%20AI%20Real-Time%20Obstacle%20Detection%20for%20Autonomous%20Vehicles%20Using%20YOLO/docs/DATASET.md)
- [Methodology](file:///Users/shashivardhanreddymallepally/Downloads/AutoNav%20AI%20Real-Time%20Obstacle%20Detection%20for%20Autonomous%20Vehicles%20Using%20YOLO/docs/METHODOLOGY.md) | [Experiments](file:///Users/shashivardhanreddymallepally/Downloads/AutoNav%20AI%20Real-Time%20Obstacle%20Detection%20for%20Autonomous%20Vehicles%20Using%20YOLO/docs/EXPERIMENTS.md) | [Failure Analysis](file:///Users/shashivardhanreddymallepally/Downloads/AutoNav%20AI%20Real-Time%20Obstacle%20Detection%20for%20Autonomous%20Vehicles%20Using%20YOLO/docs/FAILURE_ANALYSIS.md) | [Limitations](file:///Users/shashivardhanreddymallepally/Downloads/AutoNav%20AI%20Real-Time%20Obstacle%20Detection%20for%20Autonomous%20Vehicles%20Using%20YOLO/docs/LIMITATIONS.md)
- [Deployment Guide](file:///Users/shashivardhanreddymallepally/Downloads/AutoNav%20AI%20Real-Time%20Obstacle Detection for Autonomous Vehicles Using YOLO/docs/DEPLOYMENT.md) | [Research Report](file:///Users/shashivardhanreddymallepally/Downloads/AutoNav%20AI%20Real-Time Obstacle Detection for Autonomous Vehicles Using YOLO/RESEARCH_REPORT.md) | [Final Project Report](file:///Users/shashivardhanreddymallepally/Downloads/AutoNav%20AI%20Real-Time%20Obstacle%20Detection%20for%20Autonomous%20Vehicles%20Using%20YOLO/FINAL_PROJECT_REPORT.md)

## References
1. Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016). You Only Look Once: Unified, Real-Time Object Detection. *CVPR*.
2. Zhang, Y., Sun, P., Jiang, Y., et al. (2022). ByteTrack: Multi-Object Tracking by Associating Every Detection Box. *ECCV*.
3. Ranftl, R., Lasinger, K., Hafner, D., Schindler, K., & Koltun, V. (2022). Towards Robust Monocular Depth Estimation: Mixing Datasets for Zero-Shot Cross-Dataset Transfer (MiDaS). *IEEE TPAMI*.
4. Yang, L., Kang, B., Huang, Z., et al. (2024). Depth Anything V2. *NeurIPS*.
5. Xie, E., Wang, W., Yu, Z., et al. (2021). SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers. *NeurIPS*.
