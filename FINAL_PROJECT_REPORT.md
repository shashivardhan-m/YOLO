# AutoNav AI — Final Project Report (Phases 1 through 7)

**Project:** AutoNav AI — Real-Time Road Perception and Obstacle Hazard Assessment Using YOLO  
**Branch:** `feat/phase-1.5-to-7`  
**Date:** 2026-12-18

---

## 1. Original Project Assessment
The initial B.Tech repository consisted of `final.py` (224 lines), an obsolete duplicate prototype `final - Copy.py` (272 lines referencing missing templates), four inline-styled HTML templates, unreferenced `static/` assets, `yolov8n.pt`, and sample `.mp4` videos. Critical defects included a `"motorbike"` vs. COCO `"motorcycle"` mismatch, unsafe driving commands (`"ROAD CLEAR - MOVE FORWARD"` on empty detections and `"traffic light"` masking `"person"`), hardcoded Flask secrets, path traversal, unvalidated uploads, a shared global `stream_control` singleton, double `VideoCapture.release()` races, and zero automated tests.

## 2. Updated Architecture
Refactored into a modular, dependency-injected package (`autonav/`) preserving `python final.py`:
- `autonav/api/`: Flask Blueprint routes (`routes.py`), request/report schemas (`schemas.py`), safe error handlers (`errors.py`).
- `autonav/perception/`: `BaseObjectDetector`, `ObjectDetector`, `ONNXObjectDetector` (`detector.py`), `ByteTracker` (`tracker.py`), `SegFormerRoadSegmenter` (`segmentation.py`), `MiDaSDepthEstimator` & `DepthAnythingEstimator` (`depth_estimator.py`), `TrafficSignalClassifier` (`traffic_signal.py`).
- `autonav/advisory/`: `evaluate_advisory` (`evaluator.py`), `assess_object_cues` (`risk_assessment.py`), `compute_scene_uncertainty` (`uncertainty.py`), `TemporalAdvisoryFilter` (`temporal_filter.py`).
- `autonav/streaming/`: `StreamSessionManager` (`manager.py`), `StreamSession` (`session.py`), `FramePerceptionPipeline` (`producer.py`), `SubscriberChannel` & `StreamEvent` (`events.py`).
- `autonav/evaluation/`: `metrics.py`, `datasets.py`, `benchmark.py`, `visualization.py`.
- `autonav/services/` & `autonav/utils/`: `ModelManager`, `UploadManager`, `RateLimiter`, session/CSRF/security headers, logging, validators, `LatencyTracker` & `capture_system_telemetry`.

## 3. Features Implemented
- Configurable YOLOv8n/s/m & ONNX Runtime object detection with SHA-256 verification and warm-up.
- Per-session Kalman-filter ByteTrack multi-object tracking with two-stage association and trajectory visualization.
- Optional semantic road-region segmentation (`SegFormerRoadSegmenter`) with ground-contact overlap analysis.
- Optional monocular relative depth estimation (`MiDaSDepthEstimator`, `DepthAnythingEstimator`) with temporal EMA smoothing and explicit calibration guard.
- ROI traffic signal state recognition (`RED`, `YELLOW`, `GREEN`, `UNKNOWN`).
- Uncertainty-aware observational advisory engine with temporal hysteresis filtering.
- Reproducible research evaluation suite (`scripts/run_experiments.py`, `scripts/train_yolo.py`) and dataset utilities (COCO/KITTI/BDD100K, `dHash` duplicate check, scene-level split).
- 7-page dark research dashboard (`templates/_base.html`, `static/css/dashboard.css`), GitHub Actions CI/CD, and Docker/Compose packaging.

## 4. Bugs Resolved
- Fixed `"motorbike"` -> `"motorcycle"` class mismatch and startup `model.names` validation.
- Eliminated unsafe `"ROAD CLEAR - MOVE FORWARD"` and traffic-light hazard suppression.
- Fixed concurrent `start_session` capacity race via per-owner locks and atomic `_reservations`.
- Fixed frontend Start/Stop race using `AbortController`, `streamGeneration`, and compensating `/stop_stream`.
- Fixed zero-frame and truncated video decoding misreporting as valid EOF.
- Fixed `event_queue_size=1` terminal SSE event loss via `SubscriberChannel`.
- Fixed concurrent YOLO predictor state races via `_predict_lock`.

## 5. Security Improvements
- Environment-based `AUTONAV_SECRET_KEY`, strengthened `autonav_session` cookies (`HttpOnly`, `SameSite=Lax`, configurable `Secure`), and sanitized `/health` responses (no internal paths).
- UUID4 upload storage, `resolve_contained_path()` traversal blocking, magic-byte + OpenCV decodability/resolution/duration limits, `.autonav_meta` orphaned cleanup preserving active streams and user datasets.
- Per-session CSRF validation, bounded sliding-window `RateLimiter`, loopback restriction on live camera (`AUTONAV_ALLOW_REMOTE_CAMERA=false`), removal of public `/uploads/`, and defensive HTTP headers.

## 6. Advanced AI Modules Implemented
- `ByteTracker` (NumPy 8-state Kalman filter + SciPy Hungarian assignment).
- `MiDaSDepthEstimator` (`intel-isl/MiDaS:MiDaS_small`) and `DepthAnythingEstimator` (`depth-anything/Depth-Anything-V2-Small-hf`).
- `SegFormerRoadSegmenter` (`nvidia/segformer-b0-finetuned-cityscapes-512-1024`).
- `TrafficSignalClassifier` (HSV + vertical-thirds spatial weighting + ambiguity rejection).
- `ONNXObjectDetector` (`onnxruntime.InferenceSession` + `cv2.dnn.NMSBoxes`).
- `UncertaintyReport`, `ObjectRiskCue`, and `TemporalAdvisoryFilter`.

## 7. Research Experiments Executed
Executed `scripts/run_experiments.py --video input.mp4 --frames 45 --device cpu --with-midas` on `input.mp4` (`1280x720 @ 30.0 fps`, Python `3.13.5`, `macOS-27.2.1-arm64`, CPU):
- **Exp A:** Legacy baseline (`conf=0.25`, no `motorcycle`, no temporal filter).
- **Exp B:** Corrected YOLOv8n (`conf=0.35`, `motorcycle` enabled).
- **Exp C:** YOLOv8n + ByteTrack + Signal Classifier + Temporal Filter.
- **Exp E:** Exp C + `MiDaS_small` monocular depth & uncertainty.
- **Ablation Study:** 5 threshold/tracking/filter configurations.
- **Robustness Stress Suite:** Clean frames vs. 5 deterministic synthetic perturbations + fault injection.

## 8. Actual Evaluation Metrics
From `reports/model_comparison.csv` & `reports/performance_metrics.csv`:
- **Exp A:** `8` detections, `37.41` inf FPS (`26.73` ms mean, `28.02` ms P95), `36.95` E2E FPS, `3` flickers, `0.9318` stability, `801.36` MB RAM.
- **Exp B:** `4` detections, `36.18` inf FPS (`27.64` ms mean, `32.87` ms P95), `35.75` E2E FPS, `1` flicker, `0.9773` stability, `758.06` MB RAM.
- **Exp C:** `4` detections, `1` unique track ID, `35.04` inf FPS (`28.54` ms mean, `31.37` ms P95), `34.47` E2E FPS, `1` flicker, `0.9773` stability, `799.08` MB RAM.
- **Exp E:** `4` detections, `1` unique track ID, `34.84` YOLO inf FPS (`28.70` ms mean, `33.25` ms P95), `3.17` E2E FPS (reflecting per-frame `MiDaS_small` CPU cost), `1` flicker, `0.9773` stability, `768.83` MB RAM.
- **Robustness Retention (15 frames):** Clean `1.00` (`0.4599` conf), Motion blur `1.00` (`0.3717` conf), Rain streaks `0.75` (`0.4643` conf), Synthetic night/fog/occlusion `0.00`.

## 9. Test Results and Coverage
- **Compile check:** `python -m compileall -q autonav final.py scripts tests` -> Exit `0`.
- **Ruff lint:** `ruff check autonav final.py scripts tests` -> `All checks passed!`.
- **Mypy type check:** `mypy autonav scripts` -> `Success: no issues found in 41 source files`.
- **Pytest + Coverage:** `.venv/bin/python -m pytest --cov=autonav --cov-report=term-missing` -> **67 passed, 0 failed, 0 skipped** in `8.56s`, **90% total coverage** across `3757` statements (`378` missed).

## 10. Performance Measurements
- YOLOv8n CPU baseline mean inference latency: `26.7–28.7 ms` (~`35–37 FPS`); P95 latency `28.0–33.3 ms`.
- End-to-end throughput with ByteTrack + Signal + Filter: `34.47 FPS` on CPU.
- Per-frame `MiDaS_small` CPU overhead drops E2E throughput to `3.17 FPS`, demonstrating why `depth_interval > 1` or GPU execution is recommended for live use.

## 11. Files Created and Modified
See `git log --stat main..feat/phase-1.5-to-7` for exact per-commit file lists across Phases 1.5–7 (`autonav/*`, `configs/*`, `scripts/*`, `reports/*`, `docs/*`, `templates/*`, `static/css/dashboard.css`, `tests/*`, `.github/workflows/*`, `Dockerfile`, `docker-compose.yml`, `.dockerignore`, `.pre-commit-config.yaml`, `README.md`, `RESEARCH_REPORT.md`, `RESUME_PROJECT_DESCRIPTION.md`, `SOP_PROJECT_DESCRIPTION.md`, `TECHNICAL_INTERVIEW_QUESTIONS.md`, `VIVA_PREPARATION.md`, `PROJECT_CONTRIBUTIONS.md`, `PHASE_1_5_REPORT.md`, `IMPLEMENTATION_PROGRESS.md`, `FINAL_PROJECT_REPORT.md`).

## 12. Installation Instructions
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-dev.txt
cp .env.example .env
```

## 13. Execution Commands
```bash
export AUTONAV_SECRET_KEY="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
python final.py
```

## 14. Remaining Limitations
- No local ground-truth annotated driving dataset (mAP/MOTA/IDF1/HOTA unmeasured locally).
- Uncalibrated monocular relative depth (`[0, 1]`).
- Heuristic HSV traffic-light classifier returns `UNKNOWN` on small/glare crops.
- In-memory single-process session state.
- Docker daemon was stopped locally, so container build was not executed on this machine.

## 15. Blocked Features and Reasons
- **External BDD100K/KITTI/COCO val2017 benchmark runs:** Blocked locally due to absence of multi-GB external datasets in workspace (`reports/blocked_experiments.json`).
- **Pretrained Cityscapes SegFormer real-weight execution:** Blocked locally by an `httpx2` Brotli decompression `TypeError` during HuggingFace download; verified via mocked backend tests.
- **Local `docker build` execution:** Blocked locally because Docker Desktop daemon is not running (`DOCKER_STOPPED`); validated syntax and added CI Docker build job.

## 16. Future Improvements
- Run `scripts/run_experiments.py` against downloaded BDD100K/KITTI validation sets.
- Replace HSV signal classification with a lightweight CNN trained on LISA/Bosch signal datasets.
- Add Redis-backed session/rate-limit persistence for multi-worker Gunicorn scaling.
- Export TensorRT/CoreML quantized models for accelerated edge inference.

## 17. Academic Portfolio Readiness
The repository now meets MS CS/AI portfolio and B.Tech capstone defense standards with clean modular Python architecture, strict safety/honesty boundaries, real empirical benchmark artifacts, comprehensive documentation (`docs/`, `RESEARCH_REPORT.md`), and MS application/viva materials.

---

## Final Completion Matrix

| Feature | Status | Evidence | Tests | Limitations |
|---|---|---|---|---|
| Phase 1.5 Concurrency, Decoding, SSE & Security Hardening | IMPLEMENTED AND VERIFIED | `autonav/streaming/manager.py`, `autonav/streaming/events.py`, `autonav/config.py`, `PHASE_1_5_REPORT.md` | `tests/test_phase1_5_regressions.py`, `tests/test_phase1_5_edge_cases.py` (all pass) | In-memory session/rate-limit store |
| Phase 2 Modular Architecture & Config | IMPLEMENTED AND VERIFIED | `autonav/{api,perception,advisory,streaming,evaluation,services,utils}`, `configs/*.yaml` | All 67 tests + `mypy` (0 errors) | Backward-compat shims kept for Phase 1 imports |
| Object Detection (YOLOv8n, Multi-Model, ONNX, Checksum, Warmup) | IMPLEMENTED AND VERIFIED | `autonav/perception/detector.py`, `autonav/services/model_manager.py` | `tests/test_detector.py`, `tests/test_integration_real_yolo.py`, `tests/unit/test_phase3_perception.py` | Only `yolov8n.pt` present locally; `yolov8s/m` & ONNX run via config/models/ |
| ByteTrack Multi-Object Tracking | IMPLEMENTED AND VERIFIED | `autonav/perception/tracker.py` | `tests/unit/test_phase3_perception.py`, `scripts/run_experiments.py` | Ground-truth MOTA/IDF1/HOTA unmeasured without external dataset |
| Road-Region Segmentation (SegFormer) | PARTIALLY IMPLEMENTED | `autonav/perception/segmentation.py` | Mocked backend tests in `test_phase3_perception.py`, `test_phase5_6_regressions.py` | Real HuggingFace download blocked locally by `httpx2` Brotli issue |
| Monocular Depth Estimation (`MiDaS_small` / Depth Anything V2) | IMPLEMENTED AND VERIFIED | `autonav/perception/depth_estimator.py` | `test_phase3_perception.py`, `test_real_midas_depth_estimator_on_sample_frame`, Exp E | Uncalibrated relative inverse-depth `[0, 1]`; ~3.17 E2E FPS per-frame on CPU |
| Traffic Signal State Recognition | IMPLEMENTED AND VERIFIED | `autonav/perception/traffic_signal.py` | `test_traffic_signal_state_classification_and_unknown_rejection` | HSV + spatial-thirds heuristic; yields `UNKNOWN` on small/ambiguous crops |
| Uncertainty-Aware Advisory & Temporal Filter | IMPLEMENTED AND VERIFIED | `autonav/advisory/{evaluator,uncertainty,risk_assessment,temporal_filter}.py` | `tests/test_advisory.py`, `tests/unit/test_phase3_advisory_and_pipeline.py` | Simulation-only observational states; no vehicle actuation |
| Research Evaluation Framework & Experiments | IMPLEMENTED AND VERIFIED | `autonav/evaluation/*.py`, `scripts/run_experiments.py`, `reports/*` | `tests/unit/test_phase4_evaluation.py` + real `input.mp4` runs | External ground-truth datasets (COCO/KITTI/BDD100K) blocked/absent locally |
| 7-Page Dark Research Dashboard | IMPLEMENTED AND VERIFIED | `templates/*.html`, `static/css/dashboard.css`, `autonav/api/routes.py` | `tests/integration/test_dashboard_pages.py`, `tests/test_api_and_frontend.py` | Live camera hardware unavailable in headless tests |
| CI/CD Workflows & Pre-commit | IMPLEMENTED BUT UNVERIFIED | `.github/workflows/{ci,model-integration}.yml`, `.pre-commit-config.yaml` | Local `ruff`, `mypy`, `pytest` match CI commands | GitHub Actions not triggered remotely (local branch only) |
| Docker & Compose Packaging | IMPLEMENTED BUT UNVERIFIED | `Dockerfile`, `docker-compose.yml`, `.dockerignore`, `docs/DEPLOYMENT.md` | Not built locally (`DOCKER_STOPPED`) | Requires running Docker daemon; container webcams disabled by default |
| Documentation & Academic Portfolio | IMPLEMENTED AND VERIFIED | `README.md`, `docs/*`, `RESEARCH_REPORT.md`, `*_DESCRIPTION.md`, `VIVA_PREPARATION.md` | Audited against real repo files and test/experiment outputs | Personal contributions require student confirmation in `PROJECT_CONTRIBUTIONS.md` |
