# AutoNav AI — Repository Audit Report (Phase 1)

**Project:** AutoNav AI — Real-Time Obstacle Detection for Autonomous Vehicles Using YOLO  
**Audit Date:** 2026-12-18  
**Scope:** Full repository inspection prior to Phase 1 remediation (`final.py`, `final - Copy.py`, `templates/`, `static/`, `yolov8n.pt`, runtime dependencies, and project configuration).

---

## 1. Existing Architecture Summary

### 1.1 Entry Point & File Inventory
- **Primary Application Entry Point:** `final.py` (224 lines) — single-file Flask application combining configuration, model loading, OpenCV capture, YOLOv8n inference, unsafe navigation rule mapping, MJPEG video streaming, Server-Sent Events (SSE), and file upload handling.
- **Duplicate / Obsolete Implementation:** `final - Copy.py` (272 lines) — earlier prototype targeting indoor/generic objects (`person`, `backpack`, `handbag`, `suitcase`, `bottle`) and referencing missing templates/routes.
- **Active HTML Templates (`templates/`):**
  - `index.html` — landing page linking to `/navigation`.
  - `navigation_menu.html` — menu linking to `/live_navigation` and `/upload_navigation`.
  - `upload_navigation.html` — file upload form posting to `/upload_navigation` and redirecting to `/live_navigation?source=uploaded&filename=...`.
  - `live_navigation.html` — stream view with `<img id="videoFeed">`, Start/Stop/Return-to-Home buttons, and two `EventSource` listeners (`/labels_stream` and `/navigation_stream`).
- **Static Assets (`static/`):** `style.css`, `css/style1.css` (Colorlib template CSS), `about.gif`, `detect.jpg`, `home.gif`, `inp1.gif`, `inp3.jpg`, `live.jpg`, `store.png`, `uploaded.jpg`. None of these are referenced by the active templates.
- **Model Weights:** `yolov8n.pt` (6,534,387 bytes, SHA-256 `31e20dde3def09e2cf938c7be6fe23d9150bbbe503982af13345706515f2ef95`). Pickle inspection confirmed only standard PyTorch and Ultralytics `DetectionModel` layers.
- **Sample Media & Uploads:** Root-level sample `.mp4` files (`2.mp4`, `drive.mp4`, `inp.mp4`, `input.mp4`, `input_video.mp4`) and 17 previously uploaded `.mp4` files in `uploads/` (~448 MB).
- **Missing Project Metadata:** No `requirements.txt`, `requirements-dev.txt`, `.gitignore`, `.env.example`, `README.md`, `tests/`, or structured configuration module existed.

### 1.2 Original Request & Data Flow (`final.py`)
1. Module import immediately executes `model = YOLO("yolov8n.pt")` and initializes a global singleton `stream_control` dictionary.
2. User navigates `/` -> `/navigation` -> either `/live_navigation` or `/upload_navigation` (saves `{timestamp}_{raw_filename}` into `uploads/`).
3. Frontend `start()` sends `POST /start_stream`, sets `<img src="/video_feed">`, and opens two `EventSource` connections (`/labels_stream`, `/navigation_stream`).
4. `/video_feed` runs `gen_frames()` inside the HTTP response generator, reading frames synchronously, running `model(frame, imgsz=640)`, pushing labels and decisions onto two global unbounded `Queue` instances, and yielding MJPEG frames.

---

## 2. Detailed Findings

### 2.1 Critical & High-Severity Findings

| ID | Severity | Category | Affected Files | Root Cause | Proposed Fix |
|---|---|---|---|---|---|
| AUD-01 | **Critical** | Object Detection / Class Mismatch | `final.py:20-23` | `ALLOWED_LABELS` specifies `"motorbike"`, while COCO/YOLOv8n `model.names` defines class `3` as `"motorcycle"`. Motorcycles are silently ignored. | Replace `"motorbike"` with `"motorcycle"`, expand to relevant COCO road classes (`person`, `bicycle`, `car`, `motorcycle`, `bus`, `train`, `truck`, `traffic light`, `stop sign`), and validate all configured classes against `model.names` at startup. |
| AUD-02 | **Critical** | Safety / Advisory Logic | `final.py:48-55` | `decide_navigation()` returns imperative vehicle commands (`STOP VEHICLE`, `ROAD CLEAR - MOVE FORWARD`) and treats empty detections as `"ROAD CLEAR - MOVE FORWARD"`. | Replace with simulation-only observational states (`OBJECT_DETECTED`, `POTENTIAL_HAZARD`, `MULTIPLE_OBJECTS_DETECTED`, `NO_RELEVANT_DETECTION`, `INSUFFICIENT_INFORMATION`, `CAMERA_UNAVAILABLE`, `INFERENCE_ERROR`). Never infer road safety from absent detections. |
| AUD-03 | **Critical** | Safety / Priority Suppression | `final.py:49-54` | `if "traffic light" in labels` returns before checking `person`, `car`, `truck`, `bicycle`, or `motorbike`, suppressing pedestrian/vehicle hazards whenever a traffic light is visible. | Evaluate all detected objects simultaneously without suppressing pedestrians or obstacles behind traffic light observations; classify multi-hazard / pedestrian conflicts as `POTENTIAL_HAZARD` or `MULTIPLE_OBJECTS_DETECTED`. |
| AUD-04 | **Critical** | Security / Path Traversal | `final.py:135-137, 162, 217-219` | `upload_navigation()` uses raw `file.filename`; `/start_stream` joins unvalidated `filename` into `uploads/`; `/uploads/<path:filename>` exposes all uploads publicly. | Use `secure_filename` + UUID-based storage keys, validate canonical `Path.resolve()` containment inside `UPLOAD_FOLDER`, isolate access via Flask session ownership, and remove unrestricted `/uploads/` public route. |
| AUD-05 | **Critical** | Security / Unrestricted Upload & Hardcoded Secret | `final.py:18, 28, 128-145`; `final - Copy.py:32` | Hardcoded `app.secret_key = "secure-key"`; no file size limit (`MAX_CONTENT_LENGTH`); extension-only validation without inspecting media container/decodability; no duration/resolution bounds. | Load `SECRET_KEY` from environment (secure ephemeral fallback for dev/test only), enforce size/duration/resolution limits, validate actual video decodability via OpenCV, and auto-clean temporary/expired uploads. |
| AUD-06 | **Critical** | Concurrency / Global Shared State | `final.py:34-41, 59-111, 155-214` | Single global `stream_control` dict shared by all clients; unprotected reads of `running`; stopping one tab kills all users' streams; multiple `/video_feed` or SSE requests collide and steal queue items. | Replace global `stream_control` with a thread-safe `StreamSessionManager` keyed by unique session IDs, using per-session locks, bounded queues, cancellation `threading.Event`s, and a dedicated producer-consumer worker. |
| AUD-07 | **Critical** | Concurrency / Double Release & Unhandled Errors | `final.py:62-64, 104, 109-111, 178-180` | `stop_stream` calls `capture.release()` concurrently with `gen_frames` `cap.read()` and `finally: cap.release()`. If `cap.isOpened()` is false, `gen_frames` returns early leaving `running=True`. `cv2.imencode` return bool is unchecked. | Encapsulate `cv2.VideoCapture` lifecycle exclusively inside the producer worker thread; handle cancellation via `threading.Event`; validate `cv2.imencode` output; emit structured error/EOF status events to SSE subscribers. |

### 2.2 Medium-Severity Findings

| ID | Severity | Category | Affected Files | Root Cause | Proposed Fix |
|---|---|---|---|---|---|
| AUD-08 | **High** | Security / CSRF & Rate Limiting & Headers | `final.py:115-220` | No CSRF validation on POST routes, no rate limiting on uploads/stream starts, no security HTTP headers (`X-Content-Type-Options`, `X-Frame-Options`, `CSP`, `Referrer-Policy`). | Add session-scoped CSRF token protection, thread-safe in-memory rate limiting, safe JSON/HTML error handlers, and security headers via `@app.after_request`. |
| AUD-09 | **High** | Model Integration & Robustness | `final.py:31, 75-98` | `YOLO(MODEL_PATH)` runs at import time with no error handling for missing/corrupted models; `conf`, `iou`, `imgsz`, and `device` (CPU/GPU) are hardcoded; raw boxes/confidences/timestamps discarded. | Create an encapsulated `ObjectDetector` service with lazy/explicit safe loading, structured `Detection` & `FrameInferenceResult` dataclasses, configurable thresholds/device, and strict output validation. |
| AUD-10 | **High** | Memory / Unbounded Queues & Stale Data | `final.py:38-39, 99-102, 195-214` | `Queue()` is unbounded (`maxsize=0`), growing without limit when SSE clients disconnect; stale labels/decisions persist across restarts; separate uncoordinated queues lack frame IDs/timestamps. | Use bounded queues (`maxsize` configurable) with drop-oldest policy, attach monotonic `frame_id` and UTC `timestamp` to synchronized frame events, and clear/close session state cleanly. |
| AUD-11 | **Medium** | Frontend / Bugs & UX | `templates/live_navigation.html:92-138`, `templates/upload_navigation.html:41-44` | `start()` omits `encodeURIComponent(filename)`, ignores HTTP errors, permits duplicate clicks and duplicate `EventSource` instances, has no `beforeunload` cleanup, and ignores EOF/error SSE events. `upload_navigation.html` never renders `flash()` messages. | Fix URL encoding, disable/lock Start during startup, check HTTP/JSON errors, reuse/close `EventSource` cleanly, render flashed messages and inline error banners, handle EOF/camera errors, and clean up on `pagehide`/`beforeunload`. |
| AUD-12 | **Medium** | Frontend / Responsiveness & Accessibility | `templates/*.html` | Missing `viewport` meta in `navigation_menu.html` and `upload_navigation.html`; fixed pixel widths; missing `aria-live` status regions, `<label>` tags, and explicit `type="button"` attributes. | Add responsive viewport and flexible widths, semantic landmarks, `aria-live="polite"` status regions, `<label>` associations, and keyboard-focusable controls without redesigning the UI. |
| AUD-13 | **Medium** | Dependencies & Environment | Repository root | No `requirements.txt` or `requirements-dev.txt`; `ultralytics` and `cv2` missing from base environment. | Add pinned, compatible `requirements.txt` and `requirements-dev.txt`, `.gitignore`, and `.env.example`. |

### 2.3 Low-Severity / Code Quality Findings

| ID | Severity | Category | Affected Files | Root Cause | Proposed Fix |
|---|---|---|---|---|---|
| AUD-14 | **Low** | Obsolete / Broken Code | `final - Copy.py` | Duplicate older app referencing missing templates (`theory.html`, `detection_menu.html`, `upload_detect.html`, `live_detect.html`). | Document as obsolete/deprecated in `AUDIT_REPORT.md` and `PHASE_1_REPORT.md`; preserve untouched or archive cleanly while making `autonav/` + `final.py` the canonical application. |
| AUD-15 | **Low** | Dead Assets & Code Quality | `static/*`, `final.py` | Unused Colorlib CSS (`static/css/style1.css`), unused `static/style.css` and images; `print()` instead of structured logging; missing type hints, docstrings, and centralized config. | Modularize into `autonav/` package with typed configs, structured logging, docstrings, and PEP 8 compliance. Preserve original `static/` and `uploads/` data untouched. |
| AUD-16 | **Low** | Camera & Video Lifecycle | `final.py:70-73` | No check for `cv2.VideoCapture` open/read failures with structured diagnostics; no rate/frame pacing when reading video files rapidly in producer loop. | Validate camera/video opening before returning success from `/start_stream`, pace file playback cleanly, and emit explicit `CAMERA_UNAVAILABLE` / `INFERENCE_ERROR` / end-of-video events. |

---

## 3. Target Phase 1 Refactoring Plan
1. **Modular Package (`autonav/`):**
   - `autonav/config.py`: Centralized environment-driven dataclass configuration.
   - `autonav/detector.py`: Safe YOLOv8n loader, `model.names` class validation, CPU/GPU selection, configurable `conf`/`iou`/`imgsz`, structured `Detection` and `InferenceFrameResult`.
   - `autonav/advisory.py`: Simulation-only observational state evaluator (`AdvisoryState` enum, non-suppressing multi-object hazard rules).
   - `autonav/security.py`: Path containment, UUID upload registry, media container/duration/resolution validation, session ownership isolation, CSRF protection, rate limiter, security headers, temp cleanup.
   - `autonav/streaming.py`: Thread-safe `StreamSessionManager` and `StreamSession` with bounded queues, cancellation events, synchronized frame/detection/advisory payloads, safe `VideoCapture` lifecycle, and cleanup.
   - `autonav/app.py`: Flask app factory (`create_app`), routes, error handlers, dependency wiring.
2. **Entry Point Compatibility:** Update `final.py` to launch the refactored `create_app()` application cleanly so existing run commands (`python final.py`) continue to work.
3. **Frontend Fixes:** Update existing `templates/*.html` for security (CSRF token), URL encoding, error handling, `EventSource` lifecycle, `pagehide` cleanup, accessibility, and mobile responsiveness while preserving the existing visual design.
4. **Testing & Validation:** Build a 25+ scenario `pytest` unit/integration suite plus real YOLOv8n inference tests on the sample videos, and run `py_compile`, `ruff`, `pytest --cov`, and startup/cleanup verification.
