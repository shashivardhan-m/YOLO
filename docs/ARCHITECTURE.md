# System Architecture

AutoNav AI follows a layered, dependency-injected modular Python architecture designed for reproducible computer vision research, thread-safe streaming, and simulation-only hazard observation.

## Package Layout

```text
autonav/
├── __init__.py               # Package export (create_app)
├── app.py                    # Flask application factory, security middleware, blueprint registration
├── config.py                 # Immutable AppConfig with finite-bounds & YAML/env loading
├── api/
│   ├── routes.py             # Web pages, REST JSON APIs, MJPEG, and SSE routes
│   ├── schemas.py            # Request parsers and report loaders
│   └── errors.py             # Safe non-leaking HTTP error handlers
├── perception/
│   ├── detector.py           # BaseObjectDetector, ObjectDetector (Ultralytics), ONNXObjectDetector
│   ├── tracker.py            # Per-session ByteTracker (Kalman filter + 2-stage Hungarian IoU)
│   ├── segmentation.py       # SegFormerRoadSegmenter + object-to-road overlap
│   ├── depth_estimator.py    # DepthAnythingEstimator, MiDaSDepthEstimator, TemporalDepthSmoother
│   └── traffic_signal.py     # TrafficSignalClassifier (RED/YELLOW/GREEN/UNKNOWN)
├── advisory/
│   ├── evaluator.py          # Observational AdvisoryState & evaluate_advisory
│   ├── risk_assessment.py    # Multi-cue observational salience scoring
│   ├── uncertainty.py        # Scene & sensor uncertainty quantification
│   └── temporal_filter.py    # Hysteresis filter reducing transient alert flicker
├── streaming/
│   ├── events.py             # EncodedFramePacket, StreamEvent, SubscriberChannel
│   ├── producer.py           # FramePerceptionPipeline (feature-flagged perception + skip)
│   ├── session.py            # StreamSession (single-owner VideoCapture producer thread)
│   └── manager.py            # StreamSessionManager (per-owner locks + atomic capacity reservations)
├── evaluation/
│   ├── metrics.py            # Detection (P/R/F1/AP/mAP), Tracking (IDF1/MOTA/HOTA), Advisory metrics
│   ├── datasets.py           # COCO/KITTI/BDD100K loaders, dHash duplicate check, scene-level split
│   ├── benchmark.py          # Experiments A–F, ablation, and synthetic robustness runner
│   └── visualization.py      # Matplotlib chart generators
├── services/
│   ├── model_manager.py      # Model caching, local discovery, runtime toggles
│   ├── upload_manager.py     # UUID uploads, magic-byte/OpenCV validation, TTL cleanup
│   └── session_manager.py    # Session IDs, CSRF, bounded RateLimiter, HTTP security headers
└── utils/
    ├── logging_config.py     # Structured timestamped logging
    ├── validators.py         # Path containment & finite numeric validators
    └── performance.py        # Latency percentiles & psutil/PyTorch telemetry
```

## Concurrency & Streaming Data Flow

1. Client posts to `POST /start_stream` with CSRF token and session cookie (`autonav_session`).
2. `StreamSessionManager` serializes per-owner startup via `_owner_locks`, reserves a capacity slot atomically in `_reservations`, stops any prior stream owned by that same session, and starts a dedicated `StreamSession` producer daemon thread.
3. Only the producer thread opens, reads from, and releases `cv2.VideoCapture` (eliminating double-release races).
4. `FramePerceptionPipeline` runs detection, optional ByteTrack tracking, optional road segmentation, optional monocular depth, traffic signal classification, and uncertainty-aware advisory evaluation.
5. Encoded JPEGs are placed in a bounded `_frame_queue` (`drop-oldest`), while synchronized `StreamEvent` objects (`frame_id`, `timestamp`, `detections`, `advisory`, `metrics`) are broadcast to per-subscriber `SubscriberChannel` buffers (`deque(maxlen=...)` + `threading.Condition`) that preserve terminal events even at `maxsize=1`.
6. Legacy shims (`autonav/detector.py`, `autonav/security.py`, `autonav/logging_config.py`) preserve Phase 1 import compatibility; `final.py` remains the canonical entry point.
