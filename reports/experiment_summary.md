# Experimental Evaluation Summary

- **Evaluation Video:** `input.mp4` (1280x720 @ 30.0 fps, 45 frames)
- **Hardware / Device:** `macOS-27.2.1-arm64-arm-64bit-Mach-O`, device=`cpu`, Python `3.13.5`

## Experiment Results (Measured)

| Experiment | Detections | Motorcycles | Unique Tracks | Inf FPS | E2E FPS | Mean Lat (ms) | Flickers | Stability |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Exp A: Legacy Baseline (no motorcycle, no filter) | 8 | 0 | 0 | 37.41 | 36.95 | 26.73 | 3 | 0.9318 |
| Exp B: Corrected YOLOv8n (conf=0.35) | 4 | 0 | 0 | 36.18 | 35.75 | 27.64 | 1 | 0.9773 |
| Exp C: YOLOv8n + ByteTrack + Signal + Filter | 4 | 0 | 1 | 35.04 | 34.47 | 28.54 | 1 | 0.9773 |
| Exp E: + Monocular Depth & Uncertainty | 4 | 0 | 1 | 34.84 | 3.17 | 28.7 | 1 | 0.9773 |

## Ablation Findings

| Configuration | Conf | Tracking | Temporal Filter | Detections | Flickers | Stability | Mean Lat (ms) |
|---|---:|:---:|:---:|---:|---:|---:|---:|
| yolov8n_conf_0.25_no_filter | 0.25 | False | False | 8 | 3 | 0.9318 | 31.22 |
| yolov8n_conf_0.35_no_filter | 0.35 | False | False | 4 | 1 | 0.9773 | 29.16 |
| yolov8n_conf_0.45_no_filter | 0.45 | False | False | 3 | 1 | 0.9773 | 27.34 |
| yolov8n_conf_0.35_bytetrack_only | 0.35 | True | False | 4 | 1 | 0.9773 | 28.08 |
| yolov8n_conf_0.35_bytetrack_temporal | 0.35 | True | True | 4 | 1 | 0.9773 | 30.89 |
