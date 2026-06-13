from __future__ import annotations
import numpy as np
import cv2
import torch
from ultralytics import YOLO
from database.models import Detection
from core.inference_lock import INFERENCE_LOCK


class PersonDetector:
    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence: float = 0.5,
        device: str = "cuda:0",
        min_box_confidence: float = 0.62,
        min_height_ratio: float = 0.16,
        min_area_ratio: float = 0.012,
        min_aspect_ratio: float = 1.15,
        max_aspect_ratio: float = 4.8,
        ignore_zones: list | None = None,
        imgsz: int | None = None,
        max_detections: int = 6,
        allow_close_seated: bool = False,
    ):
        if device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        self.device = device
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.min_box_confidence = min_box_confidence
        self.min_height_ratio = min_height_ratio
        self.min_area_ratio = min_area_ratio
        self.min_aspect_ratio = min_aspect_ratio
        self.max_aspect_ratio = max_aspect_ratio
        self.ignore_zones = ignore_zones or []
        self.max_detections = max(1, int(max_detections))
        self.allow_close_seated = bool(allow_close_seated)
        # CPU模式用320尺寸加速，GPU模式用640
        self._imgsz = int(imgsz or (320 if device == "cpu" else 640))

    def detect(self, frame: np.ndarray) -> list[Detection]:
        with INFERENCE_LOCK:
            results = self.model.predict(
                frame,
                conf=self.confidence,
                classes=[0],
                device=self.device,
                verbose=False,
                imgsz=self._imgsz,
                half=(self.device != "cpu")
            )
        detections = []
        if results and len(results) > 0:
            boxes = results[0].boxes
            if boxes is not None:
                for box in boxes:
                    xyxy = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0].cpu().numpy())
                    if not self._looks_like_person(xyxy, conf, frame.shape):
                        continue
                    detections.append(Detection(
                        bbox=(float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])),
                        confidence=conf,
                        class_id=0
                    ))
        detections = self._dedupe_detections(detections)
        detections.sort(key=lambda det: det.confidence, reverse=True)
        return detections[:self.max_detections]

    def _looks_like_person(self, xyxy, confidence: float, frame_shape) -> bool:
        if confidence < self.min_box_confidence:
            return False
        frame_h, frame_w = frame_shape[:2]
        x1, y1, x2, y2 = [float(v) for v in xyxy]
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        if self._in_ignore_zone(cx / max(1.0, frame_w), cy / max(1.0, frame_h)):
            return False
        w = max(1.0, x2 - x1)
        h = max(1.0, y2 - y1)
        area_ratio = (w * h) / max(1.0, frame_w * frame_h)
        height_ratio = h / max(1.0, frame_h)
        aspect = h / w

        if height_ratio < self.min_height_ratio:
            return False
        if area_ratio < self.min_area_ratio:
            return False
        close_person = (
            confidence >= 0.84
            and area_ratio >= 0.20
            and height_ratio >= 0.45
            and y1 <= frame_h * 0.50
        )
        if close_person:
            return True
        close_seated_person = (
            self.allow_close_seated
            and confidence >= 0.88
            and area_ratio >= 0.22
            and height_ratio >= 0.55
            and aspect >= 0.78
            and y1 <= frame_h * 0.34
        )
        if close_seated_person:
            return True
        if aspect < self.min_aspect_ratio or aspect > self.max_aspect_ratio:
            return False

        # Common chair/desk false positives are squat, bottom-heavy boxes near
        # the lower half of the frame. Keep this conservative so seated people
        # are not discarded solely by position.
        center_y = (y1 + y2) / 2.0
        if center_y > frame_h * 0.58 and aspect < 1.45 and confidence < 0.86:
            return False
        return True

    def _dedupe_detections(self, detections: list[Detection]) -> list[Detection]:
        kept: list[Detection] = []
        for det in sorted(detections, key=lambda item: item.confidence, reverse=True):
            if all(self._bbox_iou(det.bbox, other.bbox) < 0.68 for other in kept):
                kept.append(det)
        return kept

    @staticmethod
    def _bbox_iou(a: tuple, b: tuple) -> float:
        ax1, ay1, ax2, ay2 = [float(v) for v in a]
        bx1, by1, bx2, by2 = [float(v) for v in b]
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        return inter / max(1e-8, area_a + area_b - inter)

    def _in_ignore_zone(self, x_norm: float, y_norm: float) -> bool:
        for zone in self.ignore_zones:
            if not isinstance(zone, (list, tuple)) or len(zone) != 4:
                continue
            x1, y1, x2, y2 = [float(v) for v in zone]
            if x1 <= x_norm <= x2 and y1 <= y_norm <= y2:
                return True
        return False
