# Experiments & Reproducibility Guide

## Executed Local Experiments
Run via:
```bash
PYTHONPATH=. python scripts/run_experiments.py --video data/samples/input.mp4 --frames 45 --device cpu --with-midas
```

- **Evaluation Clip:** `data/samples/input.mp4` (`1280x720` @ `30.0 fps`, first 45 frames)
- **Hardware:** `macOS-27.2.1-arm64-arm-64bit-Mach-O`, `device=cpu`, Python `3.13.5`

| Experiment | Total Detections | Motorcycles | Unique Tracks | Inf FPS | E2E FPS | Mean Inf (ms) | Flickers | Stability |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Exp A: Legacy Baseline (`conf=0.25`, no `motorcycle`, no filter) | 8 | 0 | 0 | 37.41 | 36.95 | 26.73 | 3 | 0.9318 |
| Exp B: Corrected YOLOv8n (`conf=0.35`, `motorcycle` enabled) | 4 | 0 | 0 | 36.18 | 35.75 | 27.64 | 1 | 0.9773 |
| Exp C: YOLOv8n + ByteTrack + Signal + Temporal Filter | 4 | 0 | 1 | 35.04 | 34.47 | 28.54 | 1 | 0.9773 |
| Exp E: + `MiDaS_small` Monocular Depth & Uncertainty | 4 | 0 | 1 | 34.84 | 3.17 | 28.70 | 1 | 0.9773 |

### Key Empirical Observation
- Raising confidence threshold from `0.25` to `0.35` cut advisory state flickers from **3** to **1** (`0.9318 -> 0.9773` stability).
- Running `MiDaS_small` monocular depth on **every** frame on CPU reduced end-to-end throughput from `34.47 FPS` to `3.17 FPS`, motivating `AUTONAV_DEPTH_INTERVAL` (periodic depth refresh) and feature-flag gating.

## Blocked Experiments
Documented in `reports/blocked_experiments.json`:
- **mAP50 / mAP50-95 / MOTA / IDF1 / HOTA on BDD100K / KITTI / COCO val2017:** Blocked because external ground-truth datasets are not stored in the workspace.
- **Experiment D (SegFormer Cityscapes):** Blocked locally because HuggingFace download encountered an environment `httpx2` Brotli decompression `TypeError`; verified via mocked backend unit tests.
