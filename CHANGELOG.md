# Changelog

## [Cleanup & Consolidation] — 2026-12-22

### Changed
- Organized model weights to `models/yolov8n.pt` and sample road clip to `data/samples/input.mp4`, updating `AppConfig`, `configs/default.yaml`, `.env.example`, `Dockerfile`, `.dockerignore`, `scripts/`, `benchmark.py`, and integration tests.
- Consolidated Phase 1, Phase 1.5, audit, progress, and final reports into [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md), and moved academic/portfolio docs under `docs/`.
- Fixed relative documentation links in `README.md` and column formatting in `docs/EXPERIMENTS.md`.
- Simplified duplicated depth post-processing in `autonav/perception/depth_estimator.py` and repeated route helpers in `autonav/api/routes.py` without changing behavior.

### Removed
- Removed obsolete prototype `final - Copy.py` and excluded reference in `pyproject.toml`.
- Removed duplicate `drive.mp4` (SHA-256 identical to `input.mp4`) and unreferenced extra clips (`2.mp4`, `inp.mp4`, `input_video.mp4`).
- Removed unused Colorlib/legacy `static/` assets, unused `configs/experiments.yaml`, unused `autonav/logging_config.py` shim, redundant `torchvision` direct pin in `requirements.txt`, and dead symbols (`SUPPORTED_YOLO_VARIANTS`, `_VULNERABLE_CLASSES`, `_recent_states`).

---

## [Phases 1–7] — 2026-12-18

### Added
- Modular `autonav/` package (`api/`, `perception/`, `advisory/`, `streaming/`, `evaluation/`, `services/`, `utils/`).
- ByteTrack tracking, SegFormer road-overlap interface, MiDaS / Depth Anything V2 depth estimation, HSV traffic-signal classification, uncertainty scoring, and temporal hysteresis filtering.
- Session-isolated streaming (`StreamSessionManager`, `SubscriberChannel`), UUID upload validation, CSRF protection, rate limiting, and defensive security headers.
- 7-page dark research dashboard, reproducible evaluation suite (`scripts/run_experiments.py`, `scripts/train_yolo.py`), Docker/Compose, and GitHub Actions CI.

### Fixed
- Corrected `"motorbike"` class mismatch to COCO `"motorcycle"`, eliminated unsafe `"ROAD CLEAR - MOVE FORWARD"` and traffic-light hazard suppression, and resolved streaming concurrency, path traversal, and upload validation bugs.
