# Dataset Documentation

## Supported Formats & Class Mapping
`autonav/evaluation/datasets.py` supports ingestion and validation for:
1. **COCO Road-Object Subset** (`load_coco_subset`): Maps COCO categories `person`, `bicycle`, `car`, `motorcycle`, `bus`, `train`, `truck`, `traffic light`, `stop sign`.
2. **KITTI Object Detection** (`load_kitti_labels`): Maps `Pedestrian`/`Person_sitting` -> `person`, `Cyclist` -> `bicycle`, `Car`/`Van` -> `car`, `Truck` -> `truck`, `Tram` -> `train`.
3. **BDD100K Detection & Tracking** (`load_bdd100k_labels`): Maps `pedestrian`/`rider` -> `person`, `bike`/`bicycle` -> `bicycle`, `motor`/`motorcycle` -> `motorcycle`, `car`, `bus`, `train`, `truck`, `traffic light`, `traffic sign` -> `stop sign`.

## Integrity & Anti-Leakage Controls
- **Integrity Validation (`validate_dataset_integrity`):** Verifies image file existence, positive bounding box dimensions within image boundaries, and allowed class membership.
- **Duplicate Frame Detection (`detect_duplicate_frames`):** Computes 64-bit perceptual difference hashes (`dHash`) to flag duplicate or near-duplicate frames.
- **Scene-Level Splitting (`scene_level_split`):** Splits strictly on `scene_id` / `videoName` so frames from the same driving sequence never appear across `train`, `val`, and `test` partitions.

## Local Workspace Media Inventory
- Root sample clips (`2.mp4`, `drive.mp4`, `inp.mp4`, `input.mp4`, `input_video.mp4`): Unlabeled `.mp4` road videos used for runtime validation and latency/stability benchmarking. Note: `drive.mp4` and `input.mp4` are identical 7,394,245-byte files (preserved untouched).
- External ground-truth datasets (COCO val2017, KITTI, BDD100K) are **not** bundled in this repository due to size and dataset license restrictions.
