# Technical Interview Questions & Answers — AutoNav AI

### 1. System Design & Architecture
1. **Why did you refactor `final.py` into `autonav/`?**  
   The single-file prototype coupled Flask routing, model loading at import time, OpenCV capture, inference, and SSE queues, making unit testing impossible and leaking global state across users. Separating into `api/`, `perception/`, `advisory/`, `streaming/`, `evaluation/`, `services/`, and `utils/` enabled dependency injection, 90% test coverage, and safe graceful degradation.
2. **How did you fix the concurrency bugs in MJPEG/SSE streaming?**  
   Replaced the shared `stream_control` dict with `StreamSessionManager` using per-owner locks, atomic capacity reservations (`_reservations`), single-thread ownership of `cv2.VideoCapture`, bounded frame queues (`drop-oldest`), and per-subscriber `SubscriberChannel` condition buffers that preserve terminal events even at queue size 1.
3. **Why did you remove `"ROAD CLEAR - MOVE FORWARD"`?**  
   Absence of detection is not proof of an empty road—darkness, fog, occlusion, or out-of-distribution obstacles cause false negatives. Replacing it with `NO_RELEVANT_DETECTION` and an explicit simulation-only disclaimer eliminates hazardous false confidence.
4. **How do you prevent path traversal and spoofed video uploads?**  
   `resolve_contained_path()` rejects separators/null bytes and verifies `Path.resolve().is_relative_to(base)`, while `UploadManager` renames files to UUIDs, checks container magic bytes (`ftyp`/`RIFF`/`EBML`), decodes a frame via OpenCV, enforces resolution/duration/byte caps, and isolates access per browser `client_id` session.
5. **What happened when you benchmarked `MiDaS_small` on every frame vs. YOLOv8n alone on CPU?**  
   YOLOv8n + ByteTrack ran at `34.47` E2E FPS (`28.54` ms mean YOLO inference), whereas adding per-frame `MiDaS_small` on CPU dropped E2E throughput to `3.17` FPS—justifying `depth_interval` scheduling and feature flags.
6. **How did you handle frontend Start/Stop race conditions?**  
   Added a monotonic `streamGeneration` counter and `AbortController` in `live_navigation.html`. Stopping while `POST /start_stream` is in flight aborts the fetch, ignores stale responses, and fires a compensating `POST /stop_stream` if the server already created a session.
7. **How does your dataset splitter prevent data leakage?**  
   `scene_level_split()` groups frames by `scene_id` / `videoName` before shuffling, ensuring consecutive frames from the same driving clip never span `train` and `val`/`test`, complemented by 64-bit `dHash` duplicate frame detection.
8. **Why does your traffic signal classifier return `UNKNOWN` instead of guessing?**  
   Detecting a `"traffic light"` box does not guarantee readable lamp state (e.g., distant 8px crops or glare). Returning `UNKNOWN` when ROI dimensions or color-band margins fall below thresholds prevents misleading signal claims and feeds directly into `compute_scene_uncertainty()`.
