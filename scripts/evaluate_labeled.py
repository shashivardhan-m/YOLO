"""Run small, reproducible detection and pedestrian tracking diagnostics."""

import argparse
import configparser
import csv
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from autonav.config import DEFAULT_ALLOWED_CLASSES
from autonav.perception.detector import ObjectDetector, compute_sha256
from autonav.perception.tracker import ByteTracker, _bbox_iou_matrix


def frame(path, digest):
    raw = path.read_bytes()
    digest.update(hashlib.sha256(raw).digest())
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Invalid image {path}")
    return image


def detection(args):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt = COCO(str(args.coco))
    images = sorted(gt.imgs)[: args.images]
    cats = {c["name"]: i for i, c in gt.cats.items() if c["name"] in DEFAULT_ALLOWED_CLASSES}
    if len(images) != args.images or set(cats) != set(DEFAULT_ALLOWED_CLASSES):
        raise ValueError("Missing COCO images or categories")
    detector = ObjectDetector(
        args.model,
        DEFAULT_ALLOWED_CLASSES,
        confidence_threshold=0.001,
        iou_threshold=0.7,
        device="cpu",
    )
    detector.load()
    digest = hashlib.sha256()
    predictions = []
    for pos, i in enumerate(images):
        if pos % 32 == 0:
            print(f"COCO {pos} of {len(images)}")
        im = frame(args.val / gt.imgs[i]["file_name"], digest)
        result = detector.detect(im, frame_id=i)
        if result.error:
            raise RuntimeError(result.error)
        for d in result.detections:
            x, y, r, b = d.bbox
            predictions.append(
                dict(
                    image_id=i,
                    category_id=cats[d.label],
                    bbox=[x, y, r - x, b - y],
                    score=d.confidence,
                )
            )
    if not predictions:
        raise ValueError("No detection output")
    ev = COCOeval(gt, gt.loadRes(predictions), "bbox")
    ev.params.imgIds = images
    ev.params.catIds = sorted(cats.values())
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    ap = {}
    for j, cat in enumerate(ev.params.catIds):
        scores = ev.eval["precision"][:, :, j, 0, -1]
        valid = scores[scores >= 0]
        ap[gt.cats[cat]["name"]] = float(valid.mean()) if valid.size else None
    return dict(
        dataset="COCO val2017, ascending image ID",
        images=len(images),
        labels_sha256=compute_sha256(args.coco),
        input_digest=digest.hexdigest(),
        confidence=0.001,
        nms_iou=0.7,
        AP=float(ev.stats[0]),
        AP50=float(ev.stats[1]),
        AR100=float(ev.stats[8]),
        class_AP=ap,
    )


def mot_frame(rows, tracks):
    boxes = [(x - 1, y - 1, x + w - 1, y + h - 1) for _, x, y, w, h, _, _ in rows]
    iou = _bbox_iou_matrix(boxes, [t.bbox for t in tracks])
    eligible = np.where(iou >= 0.5, iou, 0)
    matches = zip(*linear_sum_assignment(-eligible), strict=True)
    ignored = {j for i, j in matches if eligible[i, j] and rows[i][-1] in (2, 7, 8, 12)}
    gt = [i for i, row in enumerate(rows) if row[-2:] == (1, 1)]
    pred = [j for j in range(len(tracks)) if j not in ignored]
    return [rows[i][0] for i in gt], [tracks[j].track_id for j in pred], iou[np.ix_(gt, pred)]


def tracking(args):
    from trackeval.metrics import CLEAR, HOTA, Identity

    info = configparser.ConfigParser()
    info.read(args.mot / "seqinfo.ini")
    seq = info["Sequence"]
    if args.frames > int(seq["seqLength"]):
        raise ValueError("Requested more frames than available")
    labels = args.mot / "gt/gt.txt"
    rows: dict[int, list] = {}
    with labels.open() as f:
        for row in csv.reader(f):
            idx, *rest = map(int, row[:8])
            rows.setdefault(idx, []).append(tuple(rest))
    detector = ObjectDetector(args.model, ["person"], confidence_threshold=0.15, device="cpu")
    detector.load()
    tracker = ByteTracker()
    data: dict = {
        "num_timesteps": args.frames,
        "gt_ids": [],
        "tracker_ids": [],
        "similarity_scores": [],
    }
    ids: dict[str, dict] = {"gt": {}, "tracker": {}}
    digest = hashlib.sha256()
    for i in range(1, args.frames + 1):
        if i % 30 == 1:
            print(f"MOT {i} of {args.frames}")
        im = frame(args.mot / "img1" / f"{i:06d}.jpg", digest)
        result = detector.detect(im, frame_id=i)
        if result.error:
            raise RuntimeError(result.error)
        gt, pred, iou = mot_frame(rows.get(i, []), tracker.update(result.detections))
        for kind, values in (("gt", gt), ("tracker", pred)):
            lookup = ids[kind]
            data[kind + "_ids"].append(
                np.array([lookup.setdefault(v, len(lookup)) for v in values], dtype=int)
            )
        data["similarity_scores"].append(iou)
    for kind, lookup in ids.items():
        data[f"num_{kind}_ids"] = len(lookup)
        data[f"num_{kind}_dets"] = sum(map(len, data[kind + "_ids"]))
    if not data["num_gt_dets"]:
        raise ValueError("No pedestrian labels")
    cfg = {"PRINT_CONFIG": False}
    clear = CLEAR(cfg).eval_sequence(data)
    return dict(
        sequence=seq["name"],
        first_frame=1,
        frames=args.frames,
        labels_sha256=compute_sha256(labels),
        input_digest=digest.hexdigest(),
        confidence=0.15,
        pedestrian_boxes=data["num_gt_dets"],
        MOTA=float(clear["MOTA"]),
        ID_switches=int(clear["IDSW"]),
        IDF1=float(Identity(cfg).eval_sequence(data)["IDF1"]),
        HOTA=float(HOTA().eval_sequence(data)["HOTA"].mean()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("coco", "val", "mot", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--model", type=Path, default=Path("models/yolov8n.pt"))
    p.add_argument("--images", type=int, default=128)
    p.add_argument("--frames", type=int, default=120)
    args = p.parse_args()
    if min(args.images, args.frames) < 1:
        p.error("counts must be positive")
    report = dict(
        scope="Subset diagnostics only. Hazard decisions and road safety are untested.",
        model_sha256=compute_sha256(args.model),
        device="cpu",
        imgsz=640,
        versions={k: version(k) for k in ("pycocotools", "trackeval", "ultralytics", "torch")},
        detection=detection(args),
        tracking=tracking(args),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
