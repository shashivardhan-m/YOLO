# Failure & Robustness Analysis

Detailed measured CSV output is stored in `reports/robustness_results.csv` and `reports/failure_analysis.md`.

## Summary of Measured Robustness Findings (15 frames of `data/samples/input.mp4`)
- **Clean Original Frames (`real_video_frame`):** `4` detections, retention `1.00`, mean confidence `0.4599`.
- **Synthetic Night / Low-Light (`0.32x` brightness):** `0` detections (`0.00` retention) — highlights single-frame visual detector vulnerability to severe under-exposure.
- **Synthetic Fog / Haze (`alpha=0.55` white veil):** `0` detections (`0.00` retention) — low-contrast haze suppresses YOLOv8n confidence below `0.35`.
- **Synthetic Rain Streaks:** `3` detections (`0.75` retention), mean confidence `0.4643`.
- **Synthetic Motion Blur (`11px` horizontal kernel):** `4` detections (`1.00` retention), mean confidence dropped to `0.3717`.
- **Synthetic Partial Occlusion (center patch):** `0` detections (`0.00` retention) — verifies why `NO_RELEVANT_DETECTION` must **never** claim a clear/safe road.
- **Camera Interruption & Corrupted Input Fault Injection:** Correctly transitioned to `CAMERA_UNAVAILABLE` and `INFERENCE_ERROR`.
