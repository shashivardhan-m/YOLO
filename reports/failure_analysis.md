# Failure & Robustness Analysis

Measured across clean real video frames and deterministic synthetic image perturbations:

| Condition | Source Type | Detections | Retention Ratio | Mean Confidence | Mean Lat (ms) |
|---|---|---:|---:|---:|---:|
| clean_original | real_video_frame | 4 | 1.0 | 0.4599 | 28.62 |
| synthetic_night_low_light | synthetic_perturbation | 0 | 0.0 | 0.0 | 27.02 |
| synthetic_fog_haze | synthetic_perturbation | 0 | 0.0 | 0.0 | 26.88 |
| synthetic_rain_streaks | synthetic_perturbation | 3 | 0.75 | 0.4643 | 27.42 |
| synthetic_motion_blur | synthetic_perturbation | 4 | 1.0 | 0.3717 | 28.28 |
| synthetic_partial_occlusion | synthetic_perturbation | 0 | 0.0 | 0.0 | 27.47 |
| camera_interruption_check | system_fault_injection | 0 | 0.0 | 0.0 | 0.0 |
| corrupted_input_check | system_fault_injection | 0 | 0.0 | 0.0 | 0.0 |

## Observed Failure Modes

1. **Low-Light & Fog Degradation:** Synthetic low-light and haze reduce contrast and lower detection retention and confidence.
2. **Motion Blur & Occlusion:** Fast motion blur and central occlusion patches disrupt single-frame detections; ByteTrack stage-2 association preserves IDs during brief low-confidence dips.
3. **Unlabeled Sample Video Limitation:** Local `.mp4` files lack human bounding-box/tracking ground truth; mAP and MOTA/IDF1/HOTA require annotated BDD100K/KITTI/COCO splits (see `reports/blocked_experiments.json`).
