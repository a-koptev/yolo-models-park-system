"""Application-neutral wrappers around Ultralytics YOLO detectors.

The caller owns model paths, device selection, frame scheduling, batching and
camera lifecycle. These wrappers return plain Python records rather than
Ultralytics Results objects.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
from ultralytics import YOLO


class YOLODetector:
    def __init__(
        self,
        model_path: str | Path,
        *,
        confidence: float = 0.25,
        iou: float = 0.7,
        image_size: int = 640,
        device: str | int = "0",
    ) -> None:
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"YOLO model not found: {path}")
        self.model = YOLO(str(path))
        self.confidence = float(confidence)
        self.iou = float(iou)
        self.image_size = int(image_size)
        self.device = device

    def detect(self, frames: Iterable[np.ndarray]) -> list[list[dict]]:
        batch = list(frames)
        if not batch:
            return []
        results = self.model.predict(
            source=batch,
            batch=len(batch),
            imgsz=self.image_size,
            conf=self.confidence,
            iou=self.iou,
            device=self.device,
            verbose=False,
        )
        output: list[list[dict]] = []
        for result in results:
            rows = []
            boxes = result.boxes
            if boxes is not None and len(boxes):
                xyxy = boxes.xyxy.detach().cpu().numpy()
                conf = boxes.conf.detach().cpu().numpy()
                cls = boxes.cls.detach().cpu().numpy()
                for box, score, class_id in zip(xyxy, conf, cls):
                    cid = int(class_id)
                    names = result.names
                    name = names.get(cid, str(cid)) if isinstance(names, dict) else (
                        names[cid] if cid < len(names) else str(cid)
                    )
                    rows.append({
                        "bbox_xyxy": [float(v) for v in box],
                        "confidence": float(score),
                        "class_id": cid,
                        "class_name": str(name),
                    })
            output.append(rows)
        return output


class VehicleDetector(YOLODetector):
    """YOLO vehicle detector; classes are defined by the supplied weights."""


class PlateDetector(YOLODetector):
    """YOLO plate detector for vehicle crops; OCR is intentionally separate."""
