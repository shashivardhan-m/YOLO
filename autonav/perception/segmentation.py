"""Pretrained semantic road-scene segmentation and object overlap analysis."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Protocol

import cv2
import numpy as np

from autonav.perception.detector import Detection, resolve_device

logger = logging.getLogger(__name__)

# Cityscapes class IDs: 0 = road, 1 = sidewalk
CITYSCAPES_ROAD_CLASS_IDS = (0,)


@dataclass
class SegmentationResult:
    """Output of road-region segmentation on a single frame."""

    available: bool
    road_mask: np.ndarray | None
    confidence_map: np.ndarray | None
    road_coverage: float
    mean_confidence: float | None
    inference_time_ms: float
    model_name: str
    error: str | None = None


class BaseRoadSegmenter(Protocol):
    """Model-independent interface for learned road/drivable-area segmentation."""

    @property
    def is_loaded(self) -> bool:
        ...

    def load(self) -> None:
        ...

    def segment(self, frame: np.ndarray) -> SegmentationResult:
        ...


class SegFormerRoadSegmenter:
    """Pretrained Cityscapes SegFormer road-region segmenter with safe degradation."""

    DEFAULT_MODEL_ID = "nvidia/segformer-b0-finetuned-cityscapes-512-1024"

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        *,
        device: str = "auto",
        local_files_only: bool = False,
        backend_loader: Any = None,
    ) -> None:
        self.model_id = model_id
        self.device = resolve_device(device)
        self.local_files_only = local_files_only
        self._backend_loader = backend_loader
        self._processor: Any = None
        self._model: Any = None
        self._load_error: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._processor is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def load(self) -> None:
        """Load pretrained SegFormer Cityscapes processor and model."""
        if self._backend_loader is not None:
            try:
                self._processor, self._model = self._backend_loader(
                    self.model_id, self.device
                )
                self._load_error = None
                return
            except Exception as exc:
                self._load_error = str(exc)
                raise RuntimeError(f"Failed to load segmentation backend: {exc}") from exc

        try:
            import torch
            from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

            self._processor = AutoImageProcessor.from_pretrained(
                self.model_id, local_files_only=self.local_files_only
            )
            model_obj: Any = SegformerForSemanticSegmentation.from_pretrained(
                self.model_id, local_files_only=self.local_files_only
            )
            model_obj.to(self.device)
            model_obj.eval()
            self._model = model_obj
            self._load_error = None
            logger.info(
                "Loaded road segmentation model '%s' on device='%s'.",
                self.model_id,
                self.device,
            )
            _ = torch  # keep explicit import check
        except Exception as exc:
            self._load_error = str(exc)
            self._model = None
            self._processor = None
            raise RuntimeError(
                f"Unable to load road segmentation model '{self.model_id}': {exc}"
            ) from exc

    def segment(self, frame: np.ndarray) -> SegmentationResult:
        """Run semantic road-region segmentation on a BGR frame."""
        t0 = time.perf_counter()
        if not self.is_loaded:
            return SegmentationResult(
                available=False,
                road_mask=None,
                confidence_map=None,
                road_coverage=0.0,
                mean_confidence=None,
                inference_time_ms=0.0,
                model_name=self.model_id,
                error=self._load_error or "Segmentation model is not loaded.",
            )

        if frame is None or frame.size == 0 or frame.ndim != 3:
            return SegmentationResult(
                available=False,
                road_mask=None,
                confidence_map=None,
                road_coverage=0.0,
                mean_confidence=None,
                inference_time_ms=0.0,
                model_name=self.model_id,
                error="Invalid frame for segmentation.",
            )

        try:
            import torch
            import torch.nn.functional as F

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            inputs = self._processor(images=rgb, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = self._model(**inputs)
                logits = outputs.logits  # (1, C, h, w)
                upsampled = F.interpolate(
                    logits,
                    size=frame.shape[:2],
                    mode="bilinear",
                    align_corners=False,
                )
                probs = torch.softmax(upsampled, dim=1)[0]
                pred_classes = probs.argmax(dim=0).cpu().numpy()
                road_probs = probs[CITYSCAPES_ROAD_CLASS_IDS[0]].cpu().numpy()

            road_mask = np.isin(pred_classes, CITYSCAPES_ROAD_CLASS_IDS).astype(np.uint8)
            road_coverage = float(np.mean(road_mask))
            road_pixels = road_mask > 0
            mean_conf = (
                float(np.mean(road_probs[road_pixels]))
                if np.any(road_pixels)
                else float(np.mean(road_probs))
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return SegmentationResult(
                available=True,
                road_mask=road_mask,
                confidence_map=road_probs.astype(np.float32),
                road_coverage=round(road_coverage, 4),
                mean_confidence=round(mean_conf, 4),
                inference_time_ms=round(elapsed_ms, 2),
                model_name=self.model_id,
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            logger.warning("Segmentation inference failed: %s", exc)
            return SegmentationResult(
                available=False,
                road_mask=None,
                confidence_map=None,
                road_coverage=0.0,
                mean_confidence=None,
                inference_time_ms=round(elapsed_ms, 2),
                model_name=self.model_id,
                error=f"Segmentation inference failed: {exc}",
            )


def compute_bbox_road_overlap(
    bbox: tuple[int, int, int, int], road_mask: np.ndarray | None
) -> float | None:
    """Compute fraction of lower object bounding box overlapping segmented road area."""
    if road_mask is None or road_mask.size == 0:
        return None
    h, w = road_mask.shape[:2]
    x1 = max(0, min(w - 1, bbox[0]))
    y1 = max(0, min(h - 1, bbox[1]))
    x2 = max(0, min(w, bbox[2]))
    y2 = max(0, min(h, bbox[3]))
    if x2 <= x1 or y2 <= y1:
        return 0.0

    # Focus on bottom 40% (ground contact region) of the bounding box
    contact_y1 = y1 + int(0.6 * (y2 - y1))
    roi = road_mask[contact_y1:y2, x1:x2]
    if roi.size == 0:
        return 0.0
    return round(float(np.mean(roi > 0)), 4)


def enrich_detections_with_road_overlap(
    detections: list[Detection], seg_result: SegmentationResult
) -> list[Detection]:
    """Attach road-region overlap ratio to each detection when segmentation is available."""
    if not seg_result.available or seg_result.road_mask is None:
        return detections
    return [
        det.with_enrichments(
            road_overlap=compute_bbox_road_overlap(det.bbox, seg_result.road_mask)
        )
        for det in detections
    ]


def blend_road_overlay(
    frame: np.ndarray, road_mask: np.ndarray | None, *, alpha: float = 0.28
) -> np.ndarray:
    """Blend transparent green/teal overlay onto segmented road pixels."""
    if road_mask is None or road_mask.shape[:2] != frame.shape[:2]:
        return frame
    overlay = frame.copy()
    mask_bool = road_mask > 0
    if not np.any(mask_bool):
        return frame
    overlay[mask_bool] = (0, 180, 140)
    return cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0)
