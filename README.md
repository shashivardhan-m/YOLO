# AutoNav AI — Real-Time Obstacle Detection for Autonomous Vehicles Using YOLO

> **Simulation & Advisory Notice:** AutoNav AI is a strictly observational, simulation-only obstacle detection and scene advisory system. It does **not** perform vehicle actuation, steering, braking, or autonomous driving control.

## Overview

AutoNav AI processes live webcam feeds or uploaded road videos using **Ultralytics YOLOv8n** and **OpenCV**, serving an annotated MJPEG video stream and synchronized **Server-Sent Events (SSE)** observational advisories through a **Flask** web interface.

### Phase 1 Architecture

```text
autonav/
├── __init__.py        # Package export (create_app)
├── app.py             # Flask application factory, routes, CSRF & error handlers
├── config.py          # Environment-driven AppConfig dataclass
├── detector.py        # Encapsulated YOLOv8n ObjectDetector, class validation & structured Detection
├── advisory.py        # Simulation-only observational state evaluator (AdvisoryState)
├── security.py        # Path containment, UUID uploads, media validation, rate limiter, headers
├── streaming.py       # Thread-safe, session-isolated producer-consumer StreamSessionManager
└── logging_config.py  # Structured application logging
```

- **Entry point:** `final.py` (launches `create_app()`).
- **Obsolete prototype preserved for reference:** `final - Copy.py` (not used at runtime).

## Key Phase 1 Improvements

- **Object Detection:** Corrected `motorbike` -> `motorcycle` COCO class mismatch; expanded supported road classes (`person`, `bicycle`, `car`, `motorcycle`, `bus`, `train`, `truck`, `traffic light`, `stop sign`); validated classes against `model.names`; added configurable confidence, IoU, resolution (`imgsz`), and CPU/CUDA/MPS device selection; added structured `Detection` objects and safe handling for missing/corrupted models.
- **Advisory Logic:** Replaced unsafe movement commands (`STOP VEHICLE`, `ROAD CLEAR - MOVE FORWARD`) with observational states (`OBJECT_DETECTED`, `POTENTIAL_HAZARD`, `MULTIPLE_OBJECTS_DETECTED`, `NO_RELEVANT_DETECTION`, `INSUFFICIENT_INFORMATION`, `CAMERA_UNAVAILABLE`, `INFERENCE_ERROR`). Missing detections never assert a clear road, and traffic signals never suppress pedestrian/obstacle hazards.
- **Security Hardening:** Environment-based `AUTONAV_SECRET_KEY`, `secure_filename` + UUID storage, canonical path containment checks, magic-byte + OpenCV decodability/duration/resolution validation, session-scoped upload & stream ownership, CSRF protection, sliding-window rate limiting, HTTP security headers, and automatic TTL upload cleanup.
- **Streaming & Concurrency:** Replaced shared global `stream_control` with isolated `StreamSessionManager` sessions, bounded queues (`drop-oldest`), cancellation `threading.Event`s, synchronized frame IDs/timestamps, single-owner `VideoCapture` lifecycle (no double release), JPEG encode checks, and client-disconnect cleanup.
- **Frontend Fixes:** URL-encoded query/form params, HTTP/JSON error handling, duplicate `EventSource` prevention, single-click start locking, flashed error rendering, EOF/camera failure alerts, `pagehide`/`beforeunload` cleanup, responsive layout, and `aria-live` accessibility.

## Installation

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-dev.txt  # optional, for testing and linting
```

Copy `.env.example` to `.env` and set a strong `AUTONAV_SECRET_KEY`:

```bash
cp .env.example .env
```

## Running the Application

```bash
source .venv/bin/activate
python final.py
```

Then open `http://127.0.0.1:5000` in a browser.

## Testing & Verification

```bash
# Run mocked unit & API integration tests
pytest -m "not integration"

# Run all tests including real YOLOv8n + sample video integration tests
pytest

# Run with coverage
pytest --cov=autonav --cov-report=term-missing

# Lint & compile checks
ruff check .
python -m compileall -q autonav final.py tests
```
