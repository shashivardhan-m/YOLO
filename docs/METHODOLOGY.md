# Methodology

## Primary Research Question
*Can multi-object tracking, road-scene context, and uncertainty-aware assessment reduce false or flickering obstacle alerts while maintaining detection performance and acceptable processing latency?*

## Pipeline Design
1. **Detection (`ObjectDetector`):** Runs YOLOv8n/s/m or ONNX Runtime on BGR frames, validates tensors and `model.names`, and outputs `Detection` dataclasses (`class_id`, `label`, `confidence`, `bbox`, `timestamp`).
2. **Association (`ByteTracker`):** Predicts track positions with an 8-state Kalman filter, matches high-confidence detections (`>= 0.45`) in stage 1 via Hungarian IoU assignment, and recovers occluded objects via low-confidence detections (`[0.15, 0.45)`) in stage 2.
3. **Contextual Cues:**
   - **Road Overlap:** Computes intersection of the lower 40% ground-contact bounding box region with learned semantic road masks.
   - **Relative Depth:** Aggregates median inverse-depth inside the inner 50% core of each bounding box with per-track EMA smoothing (`alpha=0.4`).
   - **Traffic Signal State:** Separates bounding-box detection from lamp-state classification (`RED`, `YELLOW`, `GREEN`, `UNKNOWN`).
4. **Uncertainty-Aware Advisory & Hysteresis:**
   - Computes scene uncertainty `[0, 1]` from detection confidence, track availability, signal ambiguity, and optional module availability.
   - Evaluates observational `AdvisoryState` without ever letting traffic signals suppress pedestrian/vehicle hazards and without inferring safe roads from empty detections.
   - Applies `TemporalAdvisoryFilter` hysteresis (`clear_hold_frames=2`) to reduce transient state flickers during brief detection dropouts while passing hazards immediately.
