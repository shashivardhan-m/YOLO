# AutoNav AI — Real-Time Road Perception and Obstacle Hazard Assessment Using YOLO

> **Responsible-Use & Simulation Notice:** AutoNav AI is an academic, simulation-only computer vision perception and observational hazard-assessment platform. It does **not** issue steering, braking, or acceleration commands and must **never** be used for real-world vehicle actuation or safety-critical driving control.

## Project Overview
AutoNav AI transforms an early single-file YOLOv8n obstacle-detection prototype into a modular, security-hardened, concurrency-safe road perception research system built with **Python**, **Ultralytics YOLOv8**, **OpenCV**, **PyTorch**, **ONNX Runtime**, and **Flask**.

### Problem Statement & Research Motivation
Early academic YOLO demos commonly suffer from critical engineering and safety flaws: class mismatches (`motorbike` vs. COCO `motorcycle`), unsafe movement commands (`"ROAD CLEAR - MOVE FORWARD"` on zero detections), signal-priority bugs (traffic lights masking pedestrians), shared global stream state across users, unbounded queues, and path-traversal/upload vulnerabilities. Beyond fixing those baseline failures, this project investigates:
> *Can multi-object tracking (ByteTrack), road-scene context (semantic road overlap & monocular relative depth), and uncertainty-aware temporal filtering reduce transient obstacle-alert flickering while preserving acceptable processing latency?*

### Key Contributions
- **Hardened Real-Time Inference & Streaming:** Per-session `StreamSessionManager` with atomic capacity reservations, per-owner startup locks, single-owner `VideoCapture` lifecycle, bounded queues, and synchronized MJPEG + SSE (`/events_stream`) delivery.
- **Safety-First Observational Advisory:** Replaces vehicle actuation commands with `AdvisoryState` (`POTENTIAL_HAZARD`, `OBJECT_DETECTED`, `MULTIPLE_OBJECTS_DETECTED`, `NO_RELEVANT_DETECTION`, `INSUFFICIENT_INFORMATION`, `CAMERA_UNAVAILABLE`, `INFERENCE_ERROR`), uncertainty scoring, and temporal hysteresis filtering.
- **Modular Perception Pipeline:** Multi-variant YOLO + ONNX Runtime + FP16 support, SHA-256 checkpoint verification, ByteTrack (Kalman + 2-stage Hungarian IoU), optional SegFormer Cityscapes road-overlap analysis, optional `MiDaS_small` / Depth Anything V2 relative depth estimation, and `TrafficSignalClassifier` (`RED`/`YELLOW`/`GREEN`/`UNKNOWN`).
- **7-View Dark Research Dashboard:** Overview, Live Detection (Start/Pause/Resume/Stop + overlays + export), Video Analysis (drag-and-drop + progress bar), Model Comparison, Research Analytics, Settings, and System Health.
- **Reproducible Evaluation & DevOps:** Detection/tracking/advisory/performance metrics, COCO/KITTI/BDD100K parsers with scene-level splitting and dHash duplicate detection, GitHub Actions CI, Docker/Compose, and automated `pytest` coverage.

---

## Repository Structure

```text
.
├── final.py                  # Canonical Flask application entry point
├── autonav/                  # Modular application package
│   ├── api/                  # Blueprint routes, schemas, HTTP error handlers
│   ├── perception/           # YOLO/ONNX detector, ByteTrack, segmentation, depth, signals
│   ├── advisory/             # Observational advisory, risk cues, uncertainty, temporal filter
│   ├── streaming/            # Per-session producer/consumer MJPEG & SSE streaming
│   ├── evaluation/           # Metrics, COCO/KITTI/BDD100K dataset tools, benchmarks, plots
│   ├── services/             # ModelManager, UploadManager, session/CSRF/rate limiting
│   └── utils/                # Logging, path/numeric validators, latency & telemetry
├── configs/default.yaml      # Default YAML configuration preset
├── data/samples/input.mp4    # Sample road-scene clip for validation & benchmarking
├── models/yolov8n.pt         # Baseline YOLOv8n weights
├── scripts/                  # CLI benchmark & YOLO fine-tuning runners
├── templates/ & static/      # 7-page dark dashboard templates & CSS
├── reports/                  # Generated CSV/JSON benchmark outputs & figures
├── tests/                    # Unit, regression, security, API, performance, and integration tests
└── docs/                     # Architecture, API, methodology, experiments, and portfolio docs
```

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
- **Computer Vision & ML:** Ultralytics YOLOv8, PyTorch, OpenCV, ONNX Runtime, SciPy, timm (and optional Transformers for SegFormer / Depth Anything V2)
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
- **Baseline weights:** `models/yolov8n.pt` (SHA-256 `31e20dde3def09e2cf938c7be6fe23d9150bbbe503982af13345706515f2ef95`) is stored in `models/`. Additional local `.pt`/`.onnx` models placed in `models/` are discovered automatically.
- **Sample media:** Unlabeled road clip `data/samples/input.mp4` is bundled for runtime validation and local benchmarking.
- **External datasets:** COCO, KITTI, and BDD100K are supported via `autonav/evaluation/datasets.py` (`load_coco_subset`, `load_kitti_labels`, `load_bdd100k_labels`) when downloaded locally. See [Dataset Guide](docs/DATASET.md).

---

## Execution & Testing Commands

```bash
# Run web application
export AUTONAV_SECRET_KEY="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
python final.py

# Run lightweight CI tests (mocked)
python -m pytest -m "not integration" --cov=autonav --cov-report=term-missing

# Run all tests including real YOLOv8n integration tests
python -m pytest --cov=autonav --cov-report=term-missing

# Lint & type check
ruff check autonav final.py scripts tests
mypy autonav scripts

# Run reproducible evaluation benchmarks
PYTHONPATH=. python scripts/run_experiments.py --video data/samples/input.mp4 --frames 45 --device cpu --with-midas
```

---

## Experimental Results (Measured on `input.mp4`, 45 frames, CPU)

| Experiment | Detections | Unique Tracks | Inf FPS | E2E FPS | Mean Inf (ms) | Flickers | Stability |
|---|---:|---:|---:|---:|---:|---:|---:|
| Exp A: Legacy Baseline (`conf=0.25`, no `motorcycle`, no filter) | 8 | 0 | 37.41 | 36.95 | 26.73 | 3 | 0.9318 |
| Exp B: Corrected YOLOv8n (`conf=0.35`, `motorcycle` enabled) | 4 | 0 | 36.18 | 35.75 | 27.64 | 1 | 0.9773 |
| Exp C: YOLOv8n + ByteTrack + Signal + Temporal Filter | 4 | 1 | 35.04 | 34.47 | 28.54 | 1 | 0.9773 |
| Exp E: + `MiDaS_small` Monocular Depth & Uncertainty | 4 | 1 | 34.84 | 3.17 | 28.70 | 1 | 0.9773 |

These timings cover warmed processing of preloaded frames. They exclude decoding,
the network and the browser. The tracking and filtering run had the same flicker
count as the corrected detector on this clip.

## Labeled evaluation

[Subset results and input hashes](reports/labeled_subset.json) use the first 128
[COCO val2017](https://cocodataset.org/) images by ascending image ID and frames
1–120 of the [MOT17](https://motchallenge.net/data/MOT17/) training sequence
`MOT17-05-FRCNN`. Use local copies of those datasets. No external images or
annotations are included.

| Diagnostic | Measured result |
|---|---|
| Nine-class detection | AP50–95 0.535, AP50 0.671, AR100 0.643 |
| Tracking on 979 annotated pedestrian boxes | IDF1 0.527, MOTA 0.330, HOTA 0.421, 12 ID switches |

Truck AP was 0.181. Report the per-class results alongside the mean. These
figures are for the selected images and sequence only.

```bash
python -m pip install -r requirements-eval.txt
PYTHONPATH=. python scripts/evaluate_labeled.py \
  --coco "$COCO/annotations/instances_val2017.json" --val "$COCO/val2017" \
  --mot "$MOT17/train/MOT17-05-FRCNN" --output reports/labeled_subset.json
```

* COCOeval uses the nine configured classes with confidence 0.001 and NMS IoU 0.7.
  AP averages IoU thresholds from 0.50 through 0.95. Categories without positive
  annotations have null AP. Rare classes can dominate this small sample.
* The tracking run uses YOLO person boxes at confidence 0.15 and the local
  ByteTracker defaults. It uses the sequence images, not public detector outputs.
  MOT coordinates are converted to zero-based pixels. One-to-one matches with
  distractors at IoU ≥ 0.5 are ignored. TrackEval scores marked pedestrians.
* Both runs are small diagnostics. They cannot establish general road performance.
  For hazard evaluation, freeze independent clips by scene and have reviewers
  label hazard intervals and visibility before viewing system predictions.
  Report false alerts per minute, missed events and unknown-time fraction separately.


---

## Documentation Index
- [Architecture](docs/ARCHITECTURE.md) | [API Reference](docs/API_REFERENCE.md) | [Model Card](docs/MODEL_CARD.md) | [Dataset Guide](docs/DATASET.md)
- [Methodology](docs/METHODOLOGY.md) | [Experiments](docs/EXPERIMENTS.md) | [Failure Analysis](docs/FAILURE_ANALYSIS.md) | [Limitations](docs/LIMITATIONS.md)
- [Deployment Guide](docs/DEPLOYMENT.md) | [Contributing](docs/CONTRIBUTING.md) | [Research Report](docs/RESEARCH_REPORT.md) | [Project Report](docs/PROJECT_REPORT.md)

## References
1. Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016). You Only Look Once: Unified, Real-Time Object Detection. *CVPR*.
2. Zhang, Y., Sun, P., Jiang, Y., et al. (2022). ByteTrack: Multi-Object Tracking by Associating Every Detection Box. *ECCV*.
3. Ranftl, R., Lasinger, K., Hafner, D., Schindler, K., & Koltun, V. (2022). Towards Robust Monocular Depth Estimation: Mixing Datasets for Zero-Shot Cross-Dataset Transfer (MiDaS). *IEEE TPAMI*.
4. Yang, L., Kang, B., Huang, Z., et al. (2024). Depth Anything V2. *NeurIPS*.
5. Xie, E., Wang, W., Yu, Z., et al. (2021). SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers. *NeurIPS*.
