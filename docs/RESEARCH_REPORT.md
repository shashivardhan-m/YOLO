# AutoNav AI: Uncertainty-Aware Road Perception, Multi-Object Tracking, and Observational Hazard Assessment Using YOLO

## 1. Abstract
Real-time road perception prototypes built on single-frame object detectors frequently suffer from detection flickering, class configuration errors, and unsafe decision heuristics that equate absent detections with clear roadways. This report presents **AutoNav AI**, an enhanced modular computer vision architecture combining Ultralytics YOLOv8n object detection, Kalman-filter ByteTrack multi-object tracking, optional semantic road segmentation (SegFormer Cityscapes), optional monocular relative depth estimation (`MiDaS_small` / Depth Anything V2), ROI traffic signal state recognition, and uncertainty-aware temporal hysteresis filtering. Evaluated locally on real road-scene video (`input.mp4`, 1280x720, 45 frames, CPU), correcting the baseline class mapping (`motorbike` -> `motorcycle`) and confidence threshold (`0.25 -> 0.35`) reduced advisory state flickers from 3 to 1 (stability `0.9318 -> 0.9773`) at ~35 FPS inference throughput, while per-frame `MiDaS_small` depth reduced end-to-end throughput to `3.17 FPS`, demonstrating the practical necessity of configurable multi-frame scheduling.

## 2. Introduction
Visual perception for intelligent transportation systems requires accurate detection of vulnerable road users and vehicles alongside temporal continuity and failure awareness. While single-stage detectors such as YOLO achieve real-time frame rates on consumer hardware, deploying them as interactive web services introduces concurrency, resource-lifecycle, security, and safety-semantics challenges that are often overlooked in undergraduate prototypes.

## 3. Problem Statement
Inspection of the initial B.Tech prototype (`final.py`) identified five structural problems: (1) a silent label mismatch (`"motorbike"` instead of COCO `"motorcycle"`), (2) imperative vehicle actuation commands (`"ROAD CLEAR - MOVE FORWARD"`) emitted on empty frames and traffic-light checks masking pedestrians, (3) shared global streaming state vulnerable to cross-session interference and double `VideoCapture.release()` races, (4) path traversal and unvalidated uploads, and (5) absence of tracking, depth/road context, uncertainty quantification, and reproducible evaluation metrics.

## 4. Research Objectives
1. Establish a thread-safe, session-isolated, security-hardened perception backend.
2. Integrate persistent multi-object tracking (ByteTrack), optional road-region overlap, monocular relative depth, and traffic-signal state recognition.
3. Replace imperative control strings with strictly observational, uncertainty-aware advisory states.
4. Implement a reproducible evaluation harness measuring throughput, latency percentiles, alert stability, and synthetic perturbation robustness without fabricating unavailable ground-truth scores.

## 5. Related Work
Single-stage object detection evolved from Redmon et al. (2016) through anchor-free decoupled architectures such as YOLOv8. Multi-object tracking by detection was advanced by SORT (Bewley et al., 2016) and ByteTrack (Zhang et al., 2022), which recovers occluded objects by associating low-confidence boxes in a second matching stage. Dense monocular depth estimation (MiDaS by Ranftl et al., 2022; Depth Anything V2 by Yang et al., 2024) and transformer semantic segmentation (SegFormer by Xie et al., 2021) provide scene geometry and drivable-area context, while MOTA/IDF1 (Bernardin & Stiefelhagen, 2008) and HOTA (Luiten et al., 2021) standardize tracking evaluation.

## 6. Proposed Methodology
Frame perception proceeds through `FramePerceptionPipeline`:
1. **Validated Detection:** `ObjectDetector` validates inputs, `model.names`, and bounding-box/confidence finiteness.
2. **Two-Stage ByteTrack:** An 8-state constant-velocity Kalman filter predicts object boxes; Hungarian assignment (`scipy.optimize.linear_sum_assignment`) matches high-confidence boxes (`>= 0.45`) first and low-confidence boxes (`[0.15, 0.45)`) second.
3. **Contextual Enrichment:** Optional road-mask contact overlap (bottom 40% of bbox), median inner-50% relative inverse-depth with per-track EMA smoothing (`alpha=0.4`), and ROI traffic-light lamp state classification (`RED`, `YELLOW`, `GREEN`, `UNKNOWN`).
4. **Uncertainty & Hysteresis:** `compute_scene_uncertainty()` aggregates confidence, tracking presence, signal ambiguity, and sensor availability; `TemporalAdvisoryFilter` holds prior hazard observations briefly during 1–2 frame dropouts without delaying immediate vulnerable-user hazards.

## 7. System Architecture
The system is organized into `autonav/{api,perception,advisory,streaming,evaluation,services,utils}` with a Flask app factory (`create_app`), YAML/environment `AppConfig`, isolated `StreamSessionManager` producer threads, bounded queues, and a 7-page dark research dashboard.

## 8. Dataset Description
Ingestion and validation parsers in `autonav/evaluation/datasets.py` support COCO, KITTI, and BDD100K annotations with unified class mapping, perceptual `dHash` duplicate frame detection, and strict `scene_id`-level splitting to prevent train/validation leakage. Local evaluation used unlabeled sample `.mp4` footage (`data/samples/input.mp4`, 1280x720 @ 30 fps) because external ground-truth datasets were not stored in the workspace.

## 9. Experimental Setup
- **Hardware & Software:** Apple Silicon `macOS-27.2.1-arm64`, Python `3.13.5`, PyTorch `2.9.1`, Ultralytics `8.4.247`, OpenCV `4.11.0`, CPU execution for controlled cross-experiment comparison.
- **Configuration:** `imgsz=640`, `iou=0.45`, fixed seed `42`, first `45` frames of `input.mp4` (`15` frames for perturbation robustness).

## 10. Evaluation Metrics
Implemented in `autonav/evaluation/metrics.py` and verified by unit tests: Precision, Recall, F1, per-class AP, mAP50, mAP50-95, confusion matrix, MOTA, IDF1, HOTA, ID switches, track fragmentations, tracking persistence, alert flicker count, alert stability, inference/end-to-end FPS, and P50/P95/P99 latency.

## 11. Experimental Results
Measured results (`reports/model_comparison.csv`, `reports/performance_metrics.csv`):
- **Exp A (Legacy `conf=0.25`, no `motorcycle`, no filter):** 8 detections, 37.41 inf FPS, 26.73 ms mean latency, 3 flickers, stability `0.9318`.
- **Exp B (Corrected `conf=0.35`):** 4 detections, 36.18 inf FPS, 27.64 ms mean latency, 1 flicker, stability `0.9773`.
- **Exp C (+ ByteTrack + Signal + Temporal Filter):** 4 detections, 1 unique track ID, 35.04 inf FPS, 34.47 E2E FPS, 28.54 ms mean latency, 1 flicker, stability `0.9773`.
- **Exp E (+ `MiDaS_small` Depth & Uncertainty every frame):** 4 detections, 1 unique track ID, 34.84 YOLO inf FPS, **3.17 E2E FPS**, 28.70 ms YOLO latency, 1 flicker, stability `0.9773`.

## 12. Ablation Study
Measured across 5 configurations (`reports/ablation_results.csv`): raising `conf` from `0.25` to `0.35` reduced transient detections from 8 to 4 and state flickers from 3 to 1; enabling ByteTrack added ~0.9 ms per frame on CPU while establishing persistent track IDs.

## 13. Discussion
The experiments confirm two practical findings: (1) threshold calibration and temporal consistency immediately stabilize advisory output without sacrificing real-time speed (~34.5 E2E FPS on CPU), and (2) dense monocular depth estimation is the dominant CPU bottleneck (dropping E2E throughput by ~11x when invoked on every frame), validating configurable `depth_interval` scheduling and optional GPU acceleration.

## 14. Failure Analysis
Synthetic perturbations on `input.mp4` (`reports/robustness_results.csv`) showed `100%` detection retention under mild motion blur (with mean confidence dropping `0.4599 -> 0.3717`), `75%` retention under rain streaks, and `0%` retention under severe synthetic low-light (`0.32x`), heavy fog haze, and central occlusion — directly underscoring why `NO_RELEVANT_DETECTION` must never assert road safety.

## 15. Limitations
External ground-truth datasets (BDD100K/KITTI/COCO val2017) and HuggingFace SegFormer weights (`httpx2` Brotli issue) were not executed locally, leaving mAP/MOTA/IDF1/HOTA on real driving benchmarks unmeasured. Relative depth maps are uncalibrated (`[0, 1]`), and traffic signal state uses heuristic HSV spatial rules.

## 16. Future Work
Evaluate the pipeline on locally downloaded BDD100K/KITTI validation splits, export TensorRT/CoreML quantized weights for higher edge throughput, replace HSV signal classification with a small CNN trained on Bosch/LISA signal crops, and add Redis-backed multi-worker session state.

## 17. Conclusion
AutoNav AI successfully bridges an academic YOLOv8n prototype and a rigorous, reproducible computer vision engineering platform with strict safety invariants, isolated concurrent streaming, modular Phase 3 perception, and verified automated testing (`67` tests, `90%` coverage).

## 18. References
1. Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016). You Only Look Once: Unified, Real-Time Object Detection. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*.
2. Bewley, A., Ge, Z., Ott, L., Ramos, F., & Upcroft, B. (2016). Simple Online and Realtime Tracking. *IEEE International Conference on Image Processing (ICIP)*.
3. Zhang, Y., Sun, P., Jiang, Y., Yu, D., Weng, F., Yuan, Z., Luo, P., Liu, W., & Wang, X. (2022). ByteTrack: Multi-Object Tracking by Associating Every Detection Box. *European Conference on Computer Vision (ECCV)*.
4. Bernardin, K., & Stiefelhagen, R. (2008). Evaluating Multiple Object Tracking Performance: The CLEAR MOT Metrics. *EURASIP Journal on Image and Video Processing*.
5. Luiten, J., Osep, A., Dendorfer, P., Torr, P., Geiger, A., Leal-Taixé, L., & Leibe, B. (2021). HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking. *International Journal of Computer Vision*.
6. Ranftl, R., Lasinger, K., Hafner, D., Schindler, K., & Koltun, V. (2022). Towards Robust Monocular Depth Estimation: Mixing Datasets for Zero-Shot Cross-Dataset Transfer. *IEEE Transactions on Pattern Analysis and Machine Intelligence*.
7. Yang, L., Kang, B., Huang, Z., Zhao, Z., Xu, X., Feng, J., & Zhao, H. (2024). Depth Anything V2. *Advances in Neural Information Processing Systems (NeurIPS)*.
8. Xie, E., Wang, W., Yu, Z., Anandkumar, A., Alvarez, J. M., & Luo, P. (2021). SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers. *Advances in Neural Information Processing Systems (NeurIPS)*.
9. Lin, T.-Y., Maire, M., Belongie, S., et al. (2014). Microsoft COCO: Common Objects in Context. *ECCV*.
10. Geiger, A., Lenz, P., & Urtasun, R. (2012). Are we ready for Autonomous Driving? The KITTI Vision Benchmark Suite. *CVPR*.
11. Yu, F., Chen, H., Wang, X., et al. (2020). BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning. *CVPR*.
