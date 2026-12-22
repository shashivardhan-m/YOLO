# Technical Limitations

1. **Limited labeled evaluation.** The bundled clip has no annotations. [External subset diagnostics](../reports/labeled_subset.json) cover object boxes and tracks. Hazard decisions, distance, false alerts and missed hazards remain unvalidated.
2. **Relative Monocular Depth:** `MiDaS_small` and Depth Anything V2 produce normalized inverse-depth (`[0, 1]`), not metric distance in meters, unless camera-specific scale/shift calibration is provided.
3. **CPU Cost of Dense Depth/Segmentation:** Running monocular depth per frame on CPU reduces throughput to ~3.2 FPS; production real-time use requires GPU acceleration or multi-frame `depth_interval` scheduling.
4. **Heuristic Traffic Signal Classifier:** `TrafficSignalClassifier` relies on HSV + vertical-thirds rules in cropped ROIs and returns `UNKNOWN` for small, backlit, or horizontally mounted signals.
5. **In-Memory Session State:** `StreamSessionManager`, `UploadManager`, and `RateLimiter` store state in a single process; horizontal multi-worker deployment requires Redis-backed state or sticky sessions.
6. **Simulation-Only Boundary:** Outputs are strictly observational and cannot actuate vehicle hardware.
