"""Detection, multi-object tracking, advisory, and performance evaluation metrics."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class BoxAnnotation:
    """Ground-truth or predicted bounding box annotation for evaluation."""

    frame_id: int
    class_name: str
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2
    confidence: float = 1.0
    track_id: int | None = None


def box_iou(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
    """Compute Intersection-over-Union between two xyxy boxes."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def _compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Compute area under precision-recall curve using monotonic envelope interpolation."""
    if recalls.size == 0 or precisions.size == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(mpre.size - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_detection_metrics(
    ground_truth: Sequence[BoxAnnotation],
    predictions: Sequence[BoxAnnotation],
    *,
    classes: Sequence[str],
    iou_threshold: float = 0.50,
) -> dict[str, Any]:
    """Compute Precision, Recall, F1, per-class AP, mAP50, mAP50-95, and confusion matrix."""
    if not classes:
        raise ValueError("classes list cannot be empty.")

    gt_by_frame_cls: dict[tuple[int, str], list[BoxAnnotation]] = defaultdict(list)
    for g in ground_truth:
        gt_by_frame_cls[(g.frame_id, g.class_name)].append(g)

    preds_by_cls: dict[str, list[BoxAnnotation]] = defaultdict(list)
    for p in predictions:
        preds_by_cls[p.class_name].append(p)

    def _eval_at_iou(iou_thr: float) -> tuple[dict[str, float], int, int, int, dict[str, dict[str, list[float]]]]:
        ap_per_class: dict[str, float] = {}
        pr_curves: dict[str, dict[str, list[float]]] = {}
        total_tp = 0
        total_fp = 0
        total_fn = 0

        for cls_name in classes:
            cls_preds = sorted(
                preds_by_cls.get(cls_name, []),
                key=lambda item: item.confidence,
                reverse=True,
            )
            cls_gt_count = sum(
                len(v) for ( _fid, cname ), v in gt_by_frame_cls.items() if cname == cls_name
            )
            matched_gt: dict[int, set[int]] = defaultdict(set)
            tp_flags = np.zeros(len(cls_preds), dtype=np.float64)
            fp_flags = np.zeros(len(cls_preds), dtype=np.float64)

            for i, pred in enumerate(cls_preds):
                candidates = gt_by_frame_cls.get((pred.frame_id, cls_name), [])
                best_iou = 0.0
                best_idx = -1
                for gi, gt in enumerate(candidates):
                    if gi in matched_gt[pred.frame_id]:
                        continue
                    score = box_iou(pred.bbox, gt.bbox)
                    if score > best_iou:
                        best_iou = score
                        best_idx = gi
                if best_idx >= 0 and best_iou >= iou_thr:
                    matched_gt[pred.frame_id].add(best_idx)
                    tp_flags[i] = 1.0
                else:
                    fp_flags[i] = 1.0

            cum_tp = np.cumsum(tp_flags)
            cum_fp = np.cumsum(fp_flags)
            if cls_gt_count > 0 and len(cls_preds) > 0:
                recalls = cum_tp / float(cls_gt_count)
                precisions = cum_tp / np.maximum(1.0, cum_tp + cum_fp)
                ap_per_class[cls_name] = round(_compute_ap(recalls, precisions), 4)
                pr_curves[cls_name] = {
                    "recall": [round(float(x), 4) for x in recalls],
                    "precision": [round(float(x), 4) for x in precisions],
                }
            else:
                ap_per_class[cls_name] = 0.0
                pr_curves[cls_name] = {"recall": [], "precision": []}

            cls_tp = int(np.sum(tp_flags))
            cls_fp = int(np.sum(fp_flags))
            cls_fn = max(0, cls_gt_count - cls_tp)
            total_tp += cls_tp
            total_fp += cls_fp
            total_fn += cls_fn

        return ap_per_class, total_tp, total_fp, total_fn, pr_curves

    ap50, tp, fp, fn, pr_curves = _eval_at_iou(iou_threshold)
    active_classes = [
        c
        for c in classes
        if any(g.class_name == c for g in ground_truth)
    ]
    map50 = (
        sum(ap50[c] for c in active_classes) / len(active_classes)
        if active_classes
        else 0.0
    )

    iou_thresholds = [round(0.50 + 0.05 * k, 2) for k in range(10)]
    maps_across_iou = []
    for thr in iou_thresholds:
        ap_thr, _, _, _, _ = _eval_at_iou(thr)
        m = (
            sum(ap_thr[c] for c in active_classes) / len(active_classes)
            if active_classes
            else 0.0
        )
        maps_across_iou.append(m)
    map50_95 = sum(maps_across_iou) / len(maps_across_iou)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        (2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )

    # Build (N+1)x(N+1) confusion matrix (classes + background)
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    bg_idx = len(classes)
    cm = np.zeros((bg_idx + 1, bg_idx + 1), dtype=int)

    gt_by_frame: dict[int, list[BoxAnnotation]] = defaultdict(list)
    preds_by_frame: dict[int, list[BoxAnnotation]] = defaultdict(list)
    for g in ground_truth:
        gt_by_frame[g.frame_id].append(g)
    for p in predictions:
        preds_by_frame[p.frame_id].append(p)

    for fid in sorted(set(gt_by_frame.keys()) | set(preds_by_frame.keys())):
        gts = gt_by_frame.get(fid, [])
        preds = sorted(preds_by_frame.get(fid, []), key=lambda x: x.confidence, reverse=True)
        used_gt: set[int] = set()
        for pred in preds:
            p_idx = cls_to_idx.get(pred.class_name, bg_idx)
            best_score = 0.0
            best_gi = -1
            for gi, gt in enumerate(gts):
                if gi in used_gt:
                    continue
                score = box_iou(pred.bbox, gt.bbox)
                if score > best_score:
                    best_score = score
                    best_gi = gi
            if best_gi >= 0 and best_score >= iou_threshold:
                used_gt.add(best_gi)
                g_idx = cls_to_idx.get(gts[best_gi].class_name, bg_idx)
                cm[g_idx, p_idx] += 1
            else:
                cm[bg_idx, p_idx] += 1
        for gi, gt in enumerate(gts):
            if gi not in used_gt:
                g_idx = cls_to_idx.get(gt.class_name, bg_idx)
                cm[g_idx, bg_idx] += 1

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "map50": round(map50, 4),
        "map50_95": round(map50_95, 4),
        "ap_per_class": ap50,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "confusion_matrix": cm.tolist(),
        "confusion_labels": [*classes, "background"],
        "pr_curves": pr_curves,
    }


def evaluate_tracking_metrics(
    ground_truth: Sequence[BoxAnnotation],
    predictions: Sequence[BoxAnnotation],
    *,
    iou_threshold: float = 0.50,
) -> dict[str, Any]:
    """Compute MOTA, IDF1, HOTA, identity switches, fragmentation, and persistence."""
    gt_tracks = [g for g in ground_truth if g.track_id is not None]
    pred_tracks = [p for p in predictions if p.track_id is not None]

    if not gt_tracks:
        return {
            "available": False,
            "reason": "No ground-truth track IDs provided.",
            "idf1": None,
            "mota": None,
            "hota": None,
            "id_switches": None,
            "track_fragmentations": None,
            "tracking_persistence": None,
        }

    gt_by_frame: dict[int, list[BoxAnnotation]] = defaultdict(list)
    pred_by_frame: dict[int, list[BoxAnnotation]] = defaultdict(list)
    for g in gt_tracks:
        gt_by_frame[g.frame_id].append(g)
    for p in pred_tracks:
        pred_by_frame[p.frame_id].append(p)

    frames = sorted(set(gt_by_frame.keys()) | set(pred_by_frame.keys()))

    def _run_at_iou(thr: float) -> dict[str, Any]:
        tp = 0
        fp = 0
        fn = 0
        id_switches = 0
        last_pred_for_gt: dict[int, int] = {}
        gt_matched_frames: dict[int, list[int]] = defaultdict(list)
        gt_total_frames: dict[int, int] = defaultdict(int)
        idtp_pairs: dict[tuple[int, int], int] = defaultdict(int)
        gt_len: dict[int, int] = defaultdict(int)
        pred_len: dict[int, int] = defaultdict(int)

        for g in gt_tracks:
            assert g.track_id is not None
            gt_total_frames[g.track_id] += 1
            gt_len[g.track_id] += 1
        for p in pred_tracks:
            assert p.track_id is not None
            pred_len[p.track_id] += 1

        for fid in frames:
            gts = gt_by_frame.get(fid, [])
            preds = pred_by_frame.get(fid, [])
            if not gts and not preds:
                continue
            if not gts:
                fp += len(preds)
                continue
            if not preds:
                fn += len(gts)
                continue

            iou_mat = np.zeros((len(gts), len(preds)), dtype=np.float64)
            for gi, g in enumerate(gts):
                for pi, p in enumerate(preds):
                    iou_mat[gi, pi] = box_iou(g.bbox, p.bbox)

            row_ind, col_ind = linear_sum_assignment(1.0 - iou_mat)
            matched_gts: set[int] = set()
            matched_preds: set[int] = set()

            for r, c in zip(row_ind, col_ind, strict=True):
                if iou_mat[r, c] >= thr:
                    matched_gts.add(int(r))
                    matched_preds.add(int(c))
                    tp += 1
                    gid = int(gts[r].track_id or -1)
                    pid = int(preds[c].track_id or -1)
                    gt_matched_frames[gid].append(fid)
                    idtp_pairs[(gid, pid)] += 1
                    if gid in last_pred_for_gt and last_pred_for_gt[gid] != pid:
                        id_switches += 1
                    last_pred_for_gt[gid] = pid

            fn += len(gts) - len(matched_gts)
            fp += len(preds) - len(matched_preds)

        total_gt = len(gt_tracks)
        mota = 1.0 - ((fn + fp + id_switches) / total_gt) if total_gt > 0 else 0.0

        # IDF1 via optimal global bipartite assignment between GT track IDs and Pred track IDs
        all_gids = sorted(gt_len.keys())
        all_pids = sorted(pred_len.keys())
        idtp = 0
        if all_gids and all_pids:
            weight_mat = np.zeros((len(all_gids), len(all_pids)), dtype=np.float64)
            for gi, gid in enumerate(all_gids):
                for pi, pid in enumerate(all_pids):
                    weight_mat[gi, pi] = float(idtp_pairs.get((gid, pid), 0))
            r_ind, c_ind = linear_sum_assignment(-weight_mat)
            for r, c in zip(r_ind, c_ind, strict=True):
                idtp += int(weight_mat[r, c])

        idf1 = (2.0 * idtp) / (len(gt_tracks) + len(pred_tracks)) if (gt_tracks or pred_tracks) else 0.0

        # Fragmentations: interruptions in contiguous matched frames for each GT track
        frags = 0
        persistences: list[float] = []
        gt_frames_map: dict[int, list[int]] = defaultdict(list)
        for g in gt_tracks:
            assert g.track_id is not None
            gt_frames_map[g.track_id].append(g.frame_id)

        for gid, all_fids in gt_frames_map.items():
            matched_set = set(gt_matched_frames.get(gid, []))
            persistences.append(len(matched_set) / len(all_fids))
            was_tracked = False
            lost_once = False
            for f in sorted(all_fids):
                if f in matched_set:
                    if lost_once:
                        frags += 1
                        lost_once = False
                    was_tracked = True
                elif was_tracked:
                    lost_once = True

        det_a = tp / (tp + fn + fp) if (tp + fn + fp) > 0 else 0.0
        # AssA approximated via matched pair Jaccard consistency
        ass_scores = []
        for (gid, pid), cnt in idtp_pairs.items():
            union_id = gt_len[gid] + pred_len[pid] - cnt
            if union_id > 0:
                ass_scores.append(cnt / union_id)
        ass_a = sum(ass_scores) / len(ass_scores) if ass_scores else 0.0
        hota_alpha = math.sqrt(max(0.0, det_a * ass_a))

        return {
            "mota": mota,
            "idf1": idf1,
            "hota_alpha": hota_alpha,
            "id_switches": id_switches,
            "track_fragmentations": frags,
            "tracking_persistence": (
                sum(persistences) / len(persistences) if persistences else 0.0
            ),
        }

    primary = _run_at_iou(iou_threshold)
    alphas = [round(0.05 * k, 2) for k in range(1, 20)]
    hota_vals = [_run_at_iou(a)["hota_alpha"] for a in alphas]
    hota = sum(hota_vals) / len(hota_vals)

    return {
        "available": True,
        "idf1": round(primary["idf1"], 4),
        "mota": round(primary["mota"], 4),
        "hota": round(hota, 4),
        "id_switches": primary["id_switches"],
        "track_fragmentations": primary["track_fragmentations"],
        "tracking_persistence": round(primary["tracking_persistence"], 4),
    }


def evaluate_advisory_metrics(
    predicted_states: Sequence[str],
    *,
    duration_sec: float,
    annotated_hazards: Sequence[bool] | None = None,
    detection_to_alert_latencies_ms: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Compute advisory stability, unknown frequency, and ground-truth-backed hazard rates."""
    if not predicted_states:
        return {
            "frames": 0,
            "alert_flicker_count": 0,
            "alert_stability": 1.0,
            "unknown_state_frequency": 0.0,
            "false_alerts_per_minute": None,
            "missed_annotated_hazard_rate": None,
        }

    flips = sum(
        1
        for prev, curr in zip(predicted_states[:-1], predicted_states[1:], strict=True)
        if prev != curr
    )
    stability = 1.0 - (flips / max(1, len(predicted_states) - 1))
    unknown_count = sum(
        1
        for s in predicted_states
        if s in {"INSUFFICIENT_INFORMATION", "NO_RELEVANT_DETECTION", "CAMERA_UNAVAILABLE", "INFERENCE_ERROR"}
    )
    unknown_freq = unknown_count / len(predicted_states)

    false_alerts_per_min: float | None = None
    missed_hazard_rate: float | None = None
    if annotated_hazards is not None:
        if len(annotated_hazards) != len(predicted_states):
            raise ValueError(
                "annotated_hazards length must match predicted_states length."
            )
        false_alerts = sum(
            1
            for pred, has_haz in zip(predicted_states, annotated_hazards, strict=True)
            if pred == "POTENTIAL_HAZARD" and not has_haz
        )
        total_haz = sum(1 for h in annotated_hazards if h)
        missed_haz = sum(
            1
            for pred, has_haz in zip(predicted_states, annotated_hazards, strict=True)
            if has_haz and pred != "POTENTIAL_HAZARD"
        )
        minutes = max(1e-6, duration_sec / 60.0)
        false_alerts_per_min = round(false_alerts / minutes, 3)
        missed_hazard_rate = (
            round(missed_haz / total_haz, 4) if total_haz > 0 else 0.0
        )

    mean_alert_latency = (
        round(sum(detection_to_alert_latencies_ms) / len(detection_to_alert_latencies_ms), 2)
        if detection_to_alert_latencies_ms
        else None
    )

    return {
        "frames": len(predicted_states),
        "alert_flicker_count": flips,
        "alert_stability": round(stability, 4),
        "unknown_state_frequency": round(unknown_freq, 4),
        "false_alerts_per_minute": false_alerts_per_min,
        "missed_annotated_hazard_rate": missed_hazard_rate,
        "detection_to_alert_latency_ms": mean_alert_latency,
    }
