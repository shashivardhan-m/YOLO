# Changelog

## [Phase 1] — 2026-12-18

### Added
- Modular `autonav/` package (`config.py`, `detector.py`, `advisory.py`, `security.py`, `streaming.py`, `app.py`, `logging_config.py`).
- Structured `Detection` and `InferenceFrameResult` dataclasses preserving bounding boxes, class IDs, confidence scores, frame IDs, and timestamps.
- Startup validation of configured classes against `model.names` and explicit handling for missing, empty, corrupted, or incompatible `.pt` models.
- Configurable confidence threshold, IoU threshold, inference resolution (`imgsz`), and CPU/CUDA/MPS device selection (`AUTONAV_DEVICE`).
- Observational `AdvisoryState` enum (`OBJECT_DETECTED`, `POTENTIAL_HAZARD`, `MULTIPLE_OBJECTS_DETECTED`, `NO_RELEVANT_DETECTION`, `INSUFFICIENT_INFORMATION`, `CAMERA_UNAVAILABLE`, `INFERENCE_ERROR`) with simulation-only notice.
- Session-isolated UUID upload registry (`UploadManager`), container magic-byte + OpenCV decodability/duration/resolution validation, path containment (`resolve_contained_path`), CSRF token protection, sliding-window `RateLimiter`, and defensive HTTP security headers.
- Thread-safe `StreamSessionManager` and `StreamSession` with bounded frame/event queues, cancellation events, synchronized `/events_stream` SSE channel, and `GET /health` endpoint.
- Comprehensive `pytest` suite (`tests/`) covering mocked unit/concurrency/security/API tests and real YOLOv8n sample-video integration tests.
- Project configuration and documentation: `requirements.txt`, `requirements-dev.txt`, `pyproject.toml`, `.env.example`, `.gitignore`, `README.md`, `AUDIT_REPORT.md`, `IMPLEMENTATION_PROGRESS.md`, `PHASE_1_REPORT.md`.

### Changed
- Corrected `"motorbike"` class mismatch to COCO `"motorcycle"` and expanded supported road-object classes (`person`, `bicycle`, `car`, `motorcycle`, `bus`, `train`, `truck`, `traffic light`, `stop sign`).
- Replaced global shared `stream_control` dictionary in `final.py` with isolated per-session streaming workers.
- Refactored `final.py` to act as a clean entry point launching `create_app()`.
- Updated `templates/index.html`, `templates/navigation_menu.html`, `templates/upload_navigation.html`, and `templates/live_navigation.html` for CSRF support, URL encoding, error feedback, `EventSource` lifecycle management, `pagehide` cleanup, mobile responsiveness, and accessibility while preserving the existing UI design.

### Fixed
- Traffic signal detection no longer suppresses pedestrian or obstacle hazard observations.
- Empty detections no longer emit `"ROAD CLEAR - MOVE FORWARD"`.
- Eliminated path traversal in `/start_stream`, unauthorized file disclosure via `/uploads/<filename>`, double `cv2.VideoCapture.release()`, unhandled `cv2.imencode` failures, unbounded queue memory growth, duplicate `EventSource` leaks, and invisible `flash()` upload errors.

### Deprecated / Preserved
- `final - Copy.py` identified as an obsolete duplicate prototype with missing templates and preserved untouched for historical reference.
- Existing `uploads/` and root `.mp4` sample videos and `yolov8n.pt` weights preserved untouched.
