# AutoNav AI — Consolidated Project, Audit & Phase History Report

**Project:** AutoNav AI — Real-Time Road Perception and Obstacle Hazard Assessment Using YOLO  
**Repository:** [YOLO](https://github.com/shashivardhan-m/YOLO.git)  
**Note:** This document consolidates the repository's original Phase 1 Audit (`AUDIT_REPORT.md`), Phase 1 & 1.5 Completion Reports (`PHASE_1_REPORT.md`, `PHASE_1_5_REPORT.md`), Implementation Progress Checklist (`IMPLEMENTATION_PROGRESS.md`), and Final Project Report (`FINAL_PROJECT_REPORT.md`) into a single reference.

---

## 1. Original Baseline Assessment & Audit Findings

Prior to refactoring, the repository consisted of a single-file Flask prototype (`final.py`, 224 lines), an obsolete duplicate (`final - Copy.py`, 272 lines referencing missing templates), four HTML templates, unused Colorlib/legacy static assets, `yolov8n.pt`, and five root-level `.mp4` files.

Key audit findings remediated across Phases 1–7:
- **AUD-01 (Critical — Class Mismatch):** `ALLOWED_LABELS` filtered for `"motorbike"`, whereas COCO `yolov8n.pt` defines class `3` as `"motorcycle"`, silently ignoring motorcycles. Fixed by correcting to `"motorcycle"`, expanding road classes (`person`, `bicycle`, `car`, `motorcycle`, `bus`, `train`, `truck`, `traffic light`, `stop sign`), and validating all configured classes against `model.names` at startup.
- **AUD-02 / AUD-03 (Critical — Safety & Suppression):** `decide_navigation()` emitted imperative control strings (`"ROAD CLEAR - MOVE FORWARD"` on zero detections; `"STOP VEHICLE"`), and `"traffic light"` checks suppressed pedestrian/vehicle checks. Replaced with strictly simulation-only observational states (`AdvisoryState`) evaluated simultaneously across all detected hazards.
- **AUD-04 / AUD-05 / AUD-08 (Critical/High — Security):** Hardcoded `secret_key`, path traversal in `/start_stream` and uploads, public `/uploads/<path>` route, unvalidated uploads without size/duration/resolution/magic-byte checks, missing CSRF tokens, unbounded rate state, and missing security headers. Replaced with `AUTONAV_SECRET_KEY`, `resolve_contained_path()`, UUID4 upload storage, container magic-byte + OpenCV verification, session ownership isolation, CSRF protection, bounded `RateLimiter`, and defensive HTTP headers.
- **AUD-06 / AUD-07 / AUD-10 (Critical/High — Concurrency & Streaming):** Global `stream_control` singleton, double `VideoCapture.release()` races, unchecked `cv2.imencode()`, unbounded `Queue()`, and uncoordinated dual SSE streams. Replaced with `StreamSessionManager` (per-owner locks + atomic `_reservations`), single-thread `VideoCapture` ownership inside `StreamSession`, bounded drop-oldest queues, and `SubscriberChannel` preserving terminal events even at `maxsize=1`.
- **AUD-11 / AUD-12 (Medium — Frontend):** Added CSRF tokens, `encodeURIComponent`, `AbortController` + `streamGeneration` startup race guards, unified `/events_stream`, `pagehide`/`beforeunload` cleanup, flashed upload errors, and accessible responsive dark dashboard layout.
- **AUD-14 / AUD-15 (Low — Cleanup):** Removed obsolete `final - Copy.py`, unused Colorlib/legacy `static/` assets, unused `autonav/logging_config.py` shim, unused `configs/experiments.yaml`, duplicate video `drive.mp4` (SHA-256 identical to `input.mp4`), and unreferenced extra clips (`2.mp4`, `inp.mp4`, `input_video.mp4`), organizing canonical assets under `models/yolov8n.pt` and `data/samples/input.mp4`.

---

## 2. Phase Milestones Summary

| Phase | Scope | Key Deliverables |
|---|---|---|
| **Phase 1** | Core stabilization, class validation, observational advisory, security, isolated streaming | `autonav/` baseline modules, CSRF/rate-limit/upload validation, 35 initial tests |
| **Phase 1.5** | Concurrency race fixes, frontend cancellation, decode errors, size-1 SSE delivery, security hardening | `_owner_locks` + `_reservations`, `SubscriberChannel`, `.autonav_meta` cleanup, `AbortController` |
| **Phase 2** | Modular package refactor & YAML config | Layered `autonav/{api,perception,advisory,streaming,evaluation,services,utils}`, `configs/default.yaml` |
| **Phase 3** | Advanced CV pipeline | `ByteTracker`, `SegFormerRoadSegmenter`, `MiDaSDepthEstimator` / `DepthAnythingEstimator`, `TrafficSignalClassifier`, `ONNXObjectDetector`, `UncertaintyReport`, `TemporalAdvisoryFilter` |
| **Phase 4** | Research evaluation framework | `autonav/evaluation/{metrics,datasets,benchmark,visualization}.py`, `scripts/{run_experiments,train_yolo}.py`, `reports/*` |
| **Phase 5** | 7-view dark research dashboard | `templates/_base.html`, 7 dashboard views, `static/css/dashboard.css`, `/api/*` endpoints |
| **Phase 6** | CI/CD, Docker, and expanded testing | `.github/workflows/{ci,model-integration}.yml`, `Dockerfile`, `docker-compose.yml`, `.pre-commit-config.yaml` |
| **Phase 7 & Cleanup** | Documentation, research portfolio, repository hygiene | Consolidated docs (`docs/`), deduplicated sample video (`data/samples/input.mp4`), `models/yolov8n.pt`, simplified code helpers |

---

## 3. Recorded Benchmark & Verification Snapshot

Recorded on `input.mp4` (`1280x720 @ 30.0 fps`, first 45 frames, CPU, `macOS-27.2.1-arm64`, Python `3.13.5` in `reports/baseline_results.json`):
- **Exp A (Legacy `conf=0.25`, no `motorcycle`, no filter):** `8` detections, `37.41` inf FPS (`26.73` ms mean), `36.95` E2E FPS, `3` flickers, `0.9318` stability.
- **Exp B (Corrected YOLOv8n `conf=0.35`):** `4` detections, `36.18` inf FPS (`27.64` ms mean), `35.75` E2E FPS, `1` flicker, `0.9773` stability.
- **Exp C (YOLOv8n + ByteTrack + Signal + Filter):** `4` detections, `1` unique track ID, `35.04` inf FPS (`28.54` ms mean), `34.47` E2E FPS, `1` flicker, `0.9773` stability.
- **Exp E (Exp C + per-frame `MiDaS_small`):** `4` detections, `1` unique track ID, `34.84` YOLO inf FPS (`28.70` ms mean), `3.17` E2E FPS (showing CPU bottleneck of per-frame dense depth).

See [EXPERIMENTS](EXPERIMENTS.md), [RESEARCH_REPORT](RESEARCH_REPORT.md), and [LIMITATIONS](LIMITATIONS.md) for full details and blocked external dataset notes.
