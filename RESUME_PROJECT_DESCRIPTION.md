# Resume Project Description — AutoNav AI

> **Verification Note:** All technical capabilities and metrics below correspond directly to implemented code and measured tests in this repository. Never claim custom-trained weights or external mAP scores unless separately evaluated on an annotated dataset.

## Concise Resume Entry (3–4 Bullets)
**AutoNav AI — Real-Time Road Perception & Hazard Assessment System** | *Python, PyTorch, Ultralytics YOLOv8n, OpenCV, ONNX Runtime, Flask*
- Architected a modular, thread-safe real-time computer vision platform (`autonav/`) combining YOLOv8n detection, Kalman-filter **ByteTrack** multi-object tracking, optional **MiDaS** monocular relative depth estimation, **SegFormer** road-region overlap, and HSV ROI traffic-signal classification.
- Replaced unsafe single-frame driving heuristics with an uncertainty-aware observational advisory engine and temporal hysteresis filter, reducing alert flickering from 3 to 1 (`0.9318 -> 0.9773` stability) on 720p road footage at ~34.5 FPS CPU end-to-end throughput.
- Hardened concurrency and web security via per-session stream isolation, atomic capacity reservations, single-owner `VideoCapture` lifecycles, UUID upload validation, path-traversal protection, CSRF, rate limiting, and a 7-page dark research dashboard.
- Built a reproducible evaluation suite (detection/tracking/advisory/perturbation metrics) and 67 automated `pytest` tests achieving **90%** code coverage with Ruff, Mypy, GitHub Actions CI, and Docker support.
