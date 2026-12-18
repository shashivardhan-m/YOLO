# API Reference

All state-changing `POST` routes enforce per-session CSRF tokens (`X-CSRF-Token` header or `csrf_token` form field) when `AUTONAV_CSRF_ENABLED=true`.

## Web Dashboard Pages
- `GET /` and `GET /overview`: System Overview Dashboard.
- `GET /navigation`: Input Mode Selection Menu.
- `GET /live_navigation`: Live Detection & Observational Advisory Console (`?source=live` or `?source=uploaded&filename=<uuid.ext>`).
- `GET /upload_navigation`: Video Analysis Upload & Validation View.
- `GET /model-comparison`: Model & Benchmark Comparison View.
- `GET /research-analytics`: Ablation & Robustness Analytics View.
- `GET /settings`: Runtime Perception Configuration View.
- `GET /system-health`: Worker, Queue, and Resource Telemetry View.

## Health, Status & Configuration Endpoints

### `GET /health`
Returns sanitized model availability without exposing filesystem paths.
- **200 OK / 503 Service Unavailable:** `{"ok": true, "model_loaded": true, "model_status": "loaded", "device": "cpu", "active_sessions": 0, "simulation_only": true}`

### `GET /api/status`
Returns live CPU/RAM/GPU telemetry, perception module availability, and active/recent stream summaries.

### `GET /api/settings` & `POST /api/settings`
- `GET`: Returns current detector configuration, feature flags, and discovered local checkpoints.
- `POST`: JSON body accepting `model_path`, `confidence_threshold`, `iou_threshold`, `inference_imgsz`, `enable_tracking`, `enable_segmentation`, `enable_depth`, `enable_traffic_signal`, `enable_temporal_filter`.

### `GET /api/reports`
Returns loaded JSON/CSV benchmark results and figure filenames from `reports/`.

## Upload & Streaming Endpoints

### `POST /upload_navigation`
Multipart upload (`video_file`). Enforces extension allowlist, container magic-byte signature, size limit, OpenCV decodability, max resolution, and max duration. Returns redirect (browser form) or JSON metadata when `X-Requested-With: XMLHttpRequest` is set.

### `POST /start_stream`
Starts an isolated stream session owned by the caller's `client_id`.
- Payload: `{"source": "live"|"uploaded", "filename": "<uuid.ext>", "show_segmentation_overlay": true, "show_depth_inset": false}`
- **200 OK:** `{"ok": true, "stream_id": "<hex>", "source": "..."}`
- Errors: `400 INVALID_PATH`/`INVALID_SOURCE`, `403 CSRF_ERROR`/`FORBIDDEN`/`CAMERA_DISABLED`/`REMOTE_CAMERA_FORBIDDEN`, `404 NOT_FOUND`, `429 RATE_LIMITED`, `503 CAMERA_UNAVAILABLE`/`VIDEO_OPEN_FAILED`/`INFERENCE_ERROR`.

### `POST /stop_stream`, `POST /pause_stream`, `POST /resume_stream`
Lifecycle controls scoped strictly to the caller's `stream_id`.

### `GET /video_feed?stream_id=<id>`
Multipart MJPEG stream (`multipart/x-mixed-replace; boundary=frame`) with `X-Frame-ID` part headers.

### `GET /events_stream?stream_id=<id>`
Unified Server-Sent Events stream emitting `observation`, `status`, `error`, and `end` JSON events synchronized by `stream_id`, `frame_id`, and `timestamp`. Legacy `/labels_stream` and `/navigation_stream` endpoints remain supported.

### `GET /api/session/<stream_id>/export`
Downloads recorded frame-by-frame detection and advisory history JSON for the authorized session.
