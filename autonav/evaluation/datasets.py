"""Dataset preparation, conversion, integrity validation, duplicate detection, and scene splitting."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from autonav.config import DEFAULT_ALLOWED_CLASSES
from autonav.evaluation.metrics import BoxAnnotation

COCO_TO_AUTONAV: dict[str, str] = {
    "person": "person",
    "bicycle": "bicycle",
    "car": "car",
    "motorcycle": "motorcycle",
    "bus": "bus",
    "train": "train",
    "truck": "truck",
    "traffic light": "traffic light",
    "stop sign": "stop sign",
}

KITTI_TO_AUTONAV: dict[str, str] = {
    "Pedestrian": "person",
    "Person_sitting": "person",
    "Cyclist": "bicycle",
    "Car": "car",
    "Van": "car",
    "Truck": "truck",
    "Tram": "train",
}

BDD100K_TO_AUTONAV: dict[str, str] = {
    "pedestrian": "person",
    "person": "person",
    "rider": "person",
    "bicycle": "bicycle",
    "bike": "bicycle",
    "car": "car",
    "motorcycle": "motorcycle",
    "motor": "motorcycle",
    "bus": "bus",
    "train": "train",
    "truck": "truck",
    "traffic light": "traffic light",
    "traffic sign": "stop sign",
}


@dataclass(frozen=True)
class DatasetSample:
    """Single validated evaluation sample linked to a scene for leakage-free splitting."""

    sample_id: str
    scene_id: str
    image_path: Path
    width: int
    height: int
    annotations: tuple[BoxAnnotation, ...]


def compute_image_dhash(image: np.ndarray, hash_size: int = 8) -> str:
    """Compute perceptual difference hash (dHash) to detect duplicate/near-duplicate frames."""
    gray = (
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if image.ndim == 3
        else image
    )
    resized = cv2.resize(gray, (hash_size + 1, hash_size))
    diff = resized[:, 1:] > resized[:, :-1]
    bits = "".join("1" if val else "0" for val in diff.flatten())
    return f"{int(bits, 2):0{hash_size * hash_size // 4}x}"


def detect_duplicate_frames(
    samples: Sequence[DatasetSample],
) -> list[tuple[str, str, str]]:
    """Detect exact or perceptually duplicate frames across dataset samples."""
    seen: dict[str, str] = {}
    duplicates: list[tuple[str, str, str]] = []
    for sample in samples:
        if not sample.image_path.exists():
            continue
        img = cv2.imread(str(sample.image_path))
        if img is None:
            continue
        dhash = compute_image_dhash(img)
        if dhash in seen:
            duplicates.append((sample.sample_id, seen[dhash], dhash))
        else:
            seen[dhash] = sample.sample_id
    return duplicates


def scene_level_split(
    samples: Sequence[DatasetSample],
    *,
    val_ratio: float = 0.2,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, list[DatasetSample]]:
    """Split samples strictly by scene_id so no video/scene leaks across splits."""
    if val_ratio < 0 or test_ratio < 0 or (val_ratio + test_ratio) >= 1.0:
        raise ValueError("Invalid split ratios: val_ratio + test_ratio must be < 1.0.")

    by_scene: dict[str, list[DatasetSample]] = defaultdict(list)
    for sample in samples:
        by_scene[sample.scene_id].append(sample)

    scenes = sorted(by_scene.keys())
    rng = random.Random(seed)
    rng.shuffle(scenes)

    n_total = len(scenes)
    n_test = int(round(n_total * test_ratio))
    n_val = int(round(n_total * val_ratio))

    test_scenes = set(scenes[:n_test])
    val_scenes = set(scenes[n_test : n_test + n_val])
    train_scenes = set(scenes[n_test + n_val :])

    return {
        "train": [s for sc in sorted(train_scenes) for s in by_scene[sc]],
        "val": [s for sc in sorted(val_scenes) for s in by_scene[sc]],
        "test": [s for sc in sorted(test_scenes) for s in by_scene[sc]],
    }


def validate_dataset_integrity(
    samples: Sequence[DatasetSample],
    *,
    allowed_classes: Sequence[str] = DEFAULT_ALLOWED_CLASSES,
) -> dict[str, Any]:
    """Validate sample file existence, bounding box bounds, class labels, and empty annotations."""
    allowed_set = set(allowed_classes)
    missing_files: list[str] = []
    invalid_boxes: list[str] = []
    unknown_classes: list[str] = []
    empty_annotation_samples: list[str] = []

    for sample in samples:
        if not sample.image_path.exists():
            missing_files.append(sample.sample_id)
        if not sample.annotations:
            empty_annotation_samples.append(sample.sample_id)
        for ann in sample.annotations:
            if ann.class_name not in allowed_set:
                unknown_classes.append(f"{sample.sample_id}:{ann.class_name}")
            x1, y1, x2, y2 = ann.bbox
            if x2 <= x1 or y2 <= y1 or x1 < 0 or y1 < 0:
                invalid_boxes.append(f"{sample.sample_id}:{ann.bbox}")
            if sample.width > 0 and x2 > sample.width + 1:
                invalid_boxes.append(f"{sample.sample_id}:x2={x2}>{sample.width}")
            if sample.height > 0 and y2 > sample.height + 1:
                invalid_boxes.append(f"{sample.sample_id}:y2={y2}>{sample.height}")

    valid = not missing_files and not invalid_boxes and not unknown_classes
    return {
        "valid": valid,
        "total_samples": len(samples),
        "missing_files": missing_files,
        "invalid_boxes": invalid_boxes,
        "unknown_classes": unknown_classes,
        "empty_annotation_samples": empty_annotation_samples,
    }


def dataset_statistics(samples: Sequence[DatasetSample]) -> dict[str, Any]:
    """Compute class counts, scene counts, and annotation density."""
    class_counts: Counter[str] = Counter()
    scenes: set[str] = set()
    total_boxes = 0
    for sample in samples:
        scenes.add(sample.scene_id)
        for ann in sample.annotations:
            class_counts[ann.class_name] += 1
            total_boxes += 1

    manifest_hash = hashlib.sha256(
        json.dumps(
            [(s.sample_id, s.scene_id, len(s.annotations)) for s in samples],
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:16]

    return {
        "dataset_version": manifest_hash,
        "num_samples": len(samples),
        "num_scenes": len(scenes),
        "total_annotations": total_boxes,
        "mean_boxes_per_frame": round(total_boxes / len(samples), 3) if samples else 0.0,
        "class_distribution": dict(sorted(class_counts.items())),
    }


def load_coco_subset(
    annotation_json: Path, images_dir: Path
) -> list[DatasetSample]:
    """Parse COCO detection JSON into AutoNav DatasetSample records."""
    raw = json.loads(annotation_json.read_text(encoding="utf-8"))
    cat_map = {
        int(c["id"]): COCO_TO_AUTONAV[c["name"]]
        for c in raw.get("categories", [])
        if c.get("name") in COCO_TO_AUTONAV
    }
    anns_by_image: dict[int, list[BoxAnnotation]] = defaultdict(list)
    for ann in raw.get("annotations", []):
        cls_name = cat_map.get(int(ann.get("category_id", -1)))
        if cls_name is None:
            continue
        x, y, w, h = [float(v) for v in ann["bbox"]]
        if w <= 0 or h <= 0:
            continue
        img_id = int(ann["image_id"])
        anns_by_image[img_id].append(
            BoxAnnotation(
                frame_id=img_id,
                class_name=cls_name,
                bbox=(x, y, x + w, y + h),
                confidence=1.0,
            )
        )

    samples: list[DatasetSample] = []
    for img in raw.get("images", []):
        img_id = int(img["id"])
        file_name = str(img["file_name"])
        scene_id = str(img.get("scene_id") or Path(file_name).parent.name or f"coco_{img_id}")
        samples.append(
            DatasetSample(
                sample_id=str(img_id),
                scene_id=scene_id,
                image_path=images_dir / file_name,
                width=int(img.get("width", 0)),
                height=int(img.get("height", 0)),
                annotations=tuple(anns_by_image.get(img_id, [])),
            )
        )
    return samples


def load_kitti_labels(
    label_file: Path, image_path: Path, *, frame_id: int = 0
) -> DatasetSample:
    """Parse a single KITTI label_2 .txt annotation file into a DatasetSample."""
    w, h = 0, 0
    if image_path.exists():
        img = cv2.imread(str(image_path))
        if img is not None:
            h, w = img.shape[:2]

    anns: list[BoxAnnotation] = []
    for line in label_file.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 8:
            continue
        raw_type = parts[0]
        mapped = KITTI_TO_AUTONAV.get(raw_type)
        if mapped is None:
            continue
        x1, y1, x2, y2 = float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])
        if x2 <= x1 or y2 <= y1:
            continue
        anns.append(
            BoxAnnotation(
                frame_id=frame_id,
                class_name=mapped,
                bbox=(x1, y1, x2, y2),
            )
        )
    return DatasetSample(
        sample_id=label_file.stem,
        scene_id=label_file.stem.split("_")[0],
        image_path=image_path,
        width=w,
        height=h,
        annotations=tuple(anns),
    )


def load_bdd100k_labels(
    annotation_json: Path, images_dir: Path
) -> list[DatasetSample]:
    """Parse BDD100K frame annotation JSON list into DatasetSample records."""
    raw = json.loads(annotation_json.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        raw = [raw]

    samples: list[DatasetSample] = []
    for idx, item in enumerate(raw):
        name = str(item.get("name", f"frame_{idx}.jpg"))
        scene_id = str(item.get("videoName") or Path(name).stem.split("-")[0])
        anns: list[BoxAnnotation] = []
        for lbl in item.get("labels", []):
            cat = str(lbl.get("category", "")).lower()
            mapped = BDD100K_TO_AUTONAV.get(cat)
            box2d = lbl.get("box2d")
            if mapped is None or not isinstance(box2d, dict):
                continue
            x1, y1 = float(box2d["x1"]), float(box2d["y1"])
            x2, y2 = float(box2d["x2"]), float(box2d["y2"])
            if x2 <= x1 or y2 <= y1:
                continue
            tid = lbl.get("id")
            anns.append(
                BoxAnnotation(
                    frame_id=idx,
                    class_name=mapped,
                    bbox=(x1, y1, x2, y2),
                    track_id=int(tid) if isinstance(tid, int) else None,
                )
            )
        samples.append(
            DatasetSample(
                sample_id=Path(name).stem,
                scene_id=scene_id,
                image_path=images_dir / name,
                width=int(item.get("width", 1280)),
                height=int(item.get("height", 720)),
                annotations=tuple(anns),
            )
        )
    return samples
