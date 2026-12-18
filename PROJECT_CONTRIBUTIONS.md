# Project Contributions & Attribution Record

## Verified Repository Functionality (Implemented & Tested)
The following capabilities are verified directly in the repository source code, tests, and generated reports:
- Modular package refactoring (`autonav/{api,perception,advisory,streaming,evaluation,services,utils}`) preserving `python final.py`.
- Correction of `motorbike` -> `motorcycle` class mapping, `model.names` validation, configurable thresholds/device, and SHA-256 checkpoint verification.
- Observational `AdvisoryState` engine, uncertainty quantification, object risk cues, and `TemporalAdvisoryFilter`.
- Thread-safe `StreamSessionManager` with atomic capacity reservations, single-owner `VideoCapture`, bounded queues, and synchronized `/events_stream` SSE delivery.
- Security hardening: env-driven secrets, UUID upload storage, path containment, container signature + OpenCV validation, session isolation, CSRF, bounded rate limiting, and security headers.
- Advanced Phase 3 modules: ByteTrack Kalman+Hungarian tracker, SegFormer road-overlap interface, `MiDaS_small` / Depth Anything V2 relative depth estimators, ROI traffic signal classifier, ONNX Runtime detector, and adaptive frame skipping.
- Reproducible Phase 4 evaluation suite (`autonav/evaluation/`) and real `input.mp4` benchmark/ablation/robustness outputs (`reports/`).
- 7-page dark automotive research dashboard (`templates/`), CI/CD workflows (`.github/workflows/`), Docker/Compose, and 67 passing tests (90% coverage).

## Individual Contributions Requiring Confirmation (For Academic Submission)
> *Note for the student author:* Before submitting your B.Tech thesis or MS applications, verify and record your exact personal contributions below:
- [ ] **Problem Framing & Dataset Collection:** Confirm which sample videos (`input.mp4`, `inp.mp4`, `input_video.mp4`, `2.mp4`) were captured or curated by you vs. public clips.
- [ ] **Original Prototype Authorship:** Confirm the initial design and implementation of `final.py` and `final - Copy.py` as your baseline capstone work.
- [ ] **Engineering Review & Architectural Decisions:** Confirm your participation in specifying, reviewing, testing, and validating Phases 1–7 improvements, including threshold selection, safety invariants, and research evaluation criteria.
- [ ] **External Dataset Runs (Optional):** If you later download BDD100K/KITTI/COCO locally and execute `scripts/run_experiments.py` or `scripts/train_yolo.py`, record the exact hardware and measured metrics separately.
