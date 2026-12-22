# Comprehensive Viva Preparation Guide (52 Questions & Answers)

Covers all 16 core domains for AutoNav AI B.Tech defense and MS technical interviews.

---

## A. YOLO Architecture & Object Detection (Q1–Q10)
1. **What does "You Only Look Once" (YOLO) mean compared to two-stage detectors?**  
   YOLO treats object detection as a single unified regression problem predicting bounding boxes and class probabilities in one forward pass, avoiding separate Region Proposal Networks (as in Faster R-CNN) for real-time speed.
2. **What is the architecture of YOLOv8n?**  
   YOLOv8n ("nano") uses a CSPDarknet-inspired backbone with C2f (cross-stage partial bottleneck with two convolutions) blocks, an SPPF (Spatial Pyramid Pooling - Fast) layer, a PAN-FPN neck for multi-scale feature fusion, and a decoupled anchor-free detection head separating classification and box regression.
3. **What does "anchor-free" detection mean in YOLOv8?**  
   Instead of predicting offsets relative to predefined anchor box templates, YOLOv8 directly predicts bounding box distances (left, top, right, bottom via Distribution Focal Loss) from each feature-map grid cell center.
4. **Why did `yolov8n.pt` ignore motorcycles in the original code?**  
   MS COCO class index `3` is labeled `"motorcycle"`, whereas `final.py` filtered for `"motorbike"`. Validating configured labels against `model.names` at startup caught and prevented silent class mismatches.
5. **What is `imgsz=640` and how does it affect speed vs. accuracy?**  
   Input images are letterbox-resized so the longest side is 640 px (multiple of stride 32). Larger `imgsz` improves small-object recall at quadratic compute cost; smaller `imgsz` (e.g., 320/416) increases FPS.
6. **What does the confidence threshold (`conf`) control?**  
   The minimum predicted class-presence probability required to retain a candidate detection before downstream tracking or advisory evaluation.
7. **What are bounding box coordinates `xyxy` vs `xywh`?**  
   `xyxy` represents `(x_min, y_min, x_max, y_max)` corners; `xywh` represents `(center_x, center_y, width, height)`.
8. **Why does YOLOv8n struggle on tiny distant objects or heavy fog?**  
   Nano-scale feature maps have limited capacity and stride-32 downsampling loses fine spatial detail; low contrast in fog reduces feature activation magnitudes below `conf`.
9. **How does ONNX Runtime improve deployment portability?**  
   Exporting to ONNX decouples inference from PyTorch training frameworks, enabling lightweight CPU/CoreML/TensorRT execution via `ONNXObjectDetector`.
10. **Why perform model warm-up (`warmup()`)?**  
    Running an initial dummy tensor initializes lazy memory allocators, JIT/MPS/CUDA kernels, and caches so the first real video frame does not suffer cold-start latency spikes.

## B. CNN Fundamentals (Q11–Q15)
11. **What role do convolutional layers play in vision backbones?**  
    Learned spatial filters extract hierarchical local features—edges and textures in early layers, object parts and semantic shapes in deeper layers—with translation equivariance and weight sharing.
12. **Why use SiLU (Swish) activations and Batch Normalization in YOLO?**  
    BatchNorm stabilizes internal covariate shift and accelerates convergence; SiLU ($x \cdot \sigma(x)$) provides smooth non-zero gradients for negative inputs, improving deep gradient flow over ReLU.
13. **What is Spatial Pyramid Pooling - Fast (SPPF)?**  
    Sequential max-pooling layers (`5x5`) concatenated together to capture multi-scale receptive-field context at low computational overhead.
14. **What is a Feature Pyramid / PANet neck?**  
    Top-down and bottom-up pathways combine high-resolution spatial features (for small objects) with semantically rich deep features (for large objects).
15. **What is FP16 half-precision inference and when is it safe?**  
    Using 16-bit floats on supported GPUs (`CUDA` Tensor Cores) halves memory bandwidth and speeds up compute, while falling back to FP32 on CPU where FP16 can be unsupported or slower.

## C. IoU & Non-Maximum Suppression (Q16–Q20)
16. **How is Intersection over Union (IoU) defined?**  
    $\text{IoU} = \frac{\text{Area}(A \cap B)}{\text{Area}(A \cup B)} \in [0, 1]$.
17. **What is Non-Maximum Suppression (NMS)?**  
    NMS greedily keeps the highest-confidence bounding box for a class and suppresses overlapping candidate boxes whose IoU with it exceeds `iou_threshold`, eliminating duplicate detections of the same object.
18. **What happens if `iou_threshold` in NMS is too low vs. too high?**  
    Too low suppresses nearby valid objects in crowded traffic (false negatives); too high leaves duplicate boxes on a single object (false positives).
19. **How is IoU used during evaluation vs. NMS?**  
    In NMS, IoU compares predicted boxes against each other; in evaluation (`mAP`), IoU matches predicted boxes against ground-truth boxes (e.g., $\ge 0.50$).
20. **Why clamp predicted coordinates to frame dimensions?**  
    Sub-pixel regressions near image edges can produce negative or out-of-bounds coordinates; clamping prevents OpenCV drawing/ROI slicing errors.

## D. Precision, Recall & mAP (Q21–Q25)
21. **Define Precision, Recall, and F1 Score.**  
    $\text{Precision} = \frac{TP}{TP + FP}$, $\text{Recall} = \frac{TP}{TP + FN}$, $F_1 = \frac{2PR}{P + R}$.
22. **In obstacle detection, why is Recall especially critical?**  
    A false negative (missing a pedestrian or stopped vehicle) poses a much higher safety risk than a false positive, though excessive false positives cause alert fatigue.
23. **How is Average Precision (AP) calculated?**  
    Predictions are sorted by confidence descending; precision and recall are accumulated across rank thresholds, and AP is the area under the monotonically interpolated Precision-Recall curve.
24. **What is the difference between mAP@50 and mAP@50:95?**  
    mAP@50 averages per-class AP at $\text{IoU} = 0.50$; mAP@50:95 averages mAP across 10 IoU thresholds from `0.50` to `0.95` in `0.05` steps, rewarding tighter localization.
25. **Why didn't you report mAP on `input.mp4`?**  
    Because `input.mp4` has no human-annotated ground-truth bounding boxes; reporting mAP without ground truth would fabricate metrics. Our `evaluate_detection_metrics()` is verified on annotated test fixtures and ready for COCO/KITTI/BDD100K.

## E. Multi-Object Tracking (Q26–Q30)
26. **What problem does ByteTrack solve over basic single-frame detection?**  
    It maintains persistent object IDs across time, smooths jitter via a Kalman filter, and preserves tracks during brief occlusion or confidence dips.
27. **What is ByteTrack's two-stage association?**  
    Stage 1 matches high-confidence detections (`>= 0.45`) with existing tracks; Stage 2 matches remaining active tracks against low-confidence detections (`[0.15, 0.45)`), recovering occluded objects that standard trackers discard.
28. **How does the Hungarian algorithm (`linear_sum_assignment`) work here?**  
    It solves minimum-cost bipartite assignment over the `1 - IoU` cost matrix in polynomial time so each track matches at most one detection per frame.
29. **Define MOTA, IDF1, and HOTA.**  
    MOTA measures frame-level detection + ID-switch errors ($1 - \frac{FN + FP + IDSW}{GT}$); IDF1 measures global trajectory ID preservation; HOTA balances detection accuracy ($\text{DetA}$) and association accuracy ($\text{AssA}$) over IoU thresholds.
30. **Why must tracker state be isolated per stream session?**  
    Sharing one tracker across users would mix track IDs and trajectories between unrelated videos; AutoNav instantiates a fresh `ByteTracker` inside each `StreamSession`.

## F. Image Segmentation (Q31–Q34)
31. **How does semantic segmentation differ from object detection?**  
    Object detection outputs box-level instances; semantic segmentation assigns a class label (e.g., `road`, `sidewalk`, `building`) to every pixel.
32. **Why use SegFormer Cityscapes instead of a fixed trapezoid ROI?**  
    A fixed geometric trapezoid assumes flat straight roads and misclassifies curves, hills, or camera tilt; learned semantic segmentation adapts to actual road pixels.
33. **How does AutoNav combine segmentation with bounding boxes?**  
    `compute_bbox_road_overlap()` measures the fraction of the bottom 40% ground-contact zone of each detected box intersecting the predicted road mask.
34. **What happens if segmentation weights are unavailable?**  
    `SegFormerRoadSegmenter` returns `available=False` with a diagnostic reason and increases scene uncertainty instead of crashing the stream.

## G. Monocular Depth Estimation (Q35–Q38)
35. **What is the difference between relative inverse depth and metric depth?**  
    Single-camera models (`MiDaS_small`, Depth Anything V2) predict affine-invariant relative inverse depth (scale and shift unknown), not absolute distance in meters unless calibrated against known camera intrinsics/ground-truth range.
36. **Why aggregate depth over the inner 50% core using the median?**  
    Bounding boxes contain background pixels near edges; taking the median of the inner core rejects background sky/road outliers.
37. **Why add `TemporalDepthSmoother`?**  
    Single-frame monocular depth fluctuates across frames; per-track EMA smoothing (`alpha=0.4`) stabilizes object proximity cues.
38. **Why did running `MiDaS_small` every frame reduce E2E FPS to 3.17 on CPU?**  
    Dense encoder-decoder depth estimation takes ~285 ms/frame on CPU vs ~28 ms for YOLOv8n—highlighting why `depth_interval` and GPU acceleration matter.

## H. Uncertainty & Advisory Safety (Q39–Q42)
39. **Why is `NO_RELEVANT_DETECTION` safer than `"ROAD CLEAR"`?**  
    Detectors can fail in darkness, fog, or occlusion; observational wording avoids false assurance while keeping the system strictly advisory.
40. **How did you fix traffic-light suppression of pedestrians?**  
    `evaluate_advisory()` evaluates all hazard classes (`person`, `bicycle`, `motorcycle`, etc.) independently of `traffic light` presence and explicitly reports both when co-occurring.
41. **What factors contribute to `UncertaintyReport`?**  
    Mean detection confidence, missing track IDs, `UNKNOWN` traffic signal states, unavailable optional modules, empty detections, and camera/inference errors.
42. **How does `TemporalAdvisoryFilter` reduce flicker safely?**  
    It holds a prior hazard observation for up to 2 transient empty frames (`clear_hold_frames=2`) while passing new `POTENTIAL_HAZARD` or system errors immediately with zero delay.

## I. System Architecture, Concurrency, Security & Testing (Q43–Q52)
43. **How do you prevent double `VideoCapture.release()` races?**  
    Only the `StreamSession` producer thread opens, reads, and releases `cap` inside its `finally` block; external stop requests merely set `cancel_event`.
44. **How do you enforce max concurrent sessions under simultaneous HTTP requests?**  
    `StreamSessionManager` serializes same-owner requests with `_owner_locks` and atomically reserves capacity in `_reservations` under `self._lock` before starting the worker.
45. **How did you solve terminal SSE event loss when `event_queue_size=1`?**  
    `SubscriberChannel` uses a bounded `deque(maxlen=1)` plus a separate `_terminal_event` slot and `threading.Condition` close flag, so closing never evicts the terminal `end`/`error` event.
46. **How are uploaded videos secured against path traversal and unauthorized access?**  
    `resolve_contained_path()`, UUID filenames, magic-byte + OpenCV verification, removal of public `/uploads/`, and session `client_id` ownership checks.
47. **How does CSRF protection work for both HTML forms and `fetch()` calls?**  
    A per-session `secrets.token_urlsafe(32)` token is rendered in hidden form fields and `<meta name="csrf-token">`, validated via `secrets.compare_digest` in `before_request`.
48. **What tests distinguish mocked verification from real inference?**  
    Unit/API/concurrency tests use `FakeYOLO` and `FakeCapture` for deterministic fast CI; `@pytest.mark.integration` tests run real `yolov8n.pt` and `MiDaS_small` on `input.mp4`.
49. **How do you prevent train/validation leakage in driving datasets?**  
    `scene_level_split()` groups by video/scene ID, and `detect_duplicate_frames()` flags identical/near-identical frames via `dHash`.
50. **What are the container webcam limitations in Docker?**  
    macOS/Windows Docker Desktop VMs do not expose host webcams; `docker-compose.yml` disables live camera (`AUTONAV_ALLOW_LIVE_CAMERA=false`) and focuses on uploaded video analysis unless `/dev/video0` is passed on Linux.
51. **What was your measured test coverage and test count?**  
    67 automated tests passing with 90% coverage across 3,757 statements in `autonav/` (`ruff` and `mypy` passing with zero errors).
52. **What are the biggest remaining technical limitations?**  
    Lack of local ground-truth driving datasets (mAP/MOTA unmeasured locally), uncalibrated relative depth, heuristic HSV signal classification, and in-memory single-process session storage.
