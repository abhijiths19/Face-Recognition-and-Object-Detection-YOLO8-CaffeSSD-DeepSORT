from dataclasses import dataclass, field
from typing import List
import numpy as np
import torch
from ultralytics import YOLO
import config


@dataclass
class Detection:
    class_name: str
    class_id: int
    confidence: float
    bbox: List[int]     # [x1, y1, x2, y2]
    sub_objects: List["Detection"] = field(default_factory=list)


class ObjectDetector:
    def __init__(self):
        self.model = YOLO(config.YOLO_MODEL)
        self.conf = config.YOLO_CONF_THRESHOLD
        self.iou = config.YOLO_IOU_THRESHOLD
        # MPS gives ~3-5x speedup over CPU on Apple Silicon
        if torch.backends.mps.is_available():
            self.model.to("mps")
            print("[ObjectDetector] Using MPS (Apple Silicon GPU)")

    def detect(self, frame: np.ndarray) -> List[Detection]:
        results = self.model(frame, conf=self.conf, iou=self.iou, verbose=False)
        detections: List[Detection] = []
        for box in results[0].boxes.data.cpu().numpy():
            x1, y1, x2, y2, conf, cls_id = box
            cls_id = int(cls_id)
            name = self.model.names[cls_id]
            det = Detection(
                class_name=name,
                class_id=cls_id,
                confidence=float(conf),
                bbox=[int(x1), int(y1), int(x2), int(y2)],
            )
            if config.DETECT_SUBOBJECTS and name in config.SUBOBJECT_CLASSES:
                det.sub_objects = self._detect_sub(frame, det.bbox)
            detections.append(det)
        return detections

    def _detect_sub(self, frame: np.ndarray, bbox: List[int]) -> List[Detection]:
        x1, y1, x2, y2 = bbox
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return []
        results = self.model(crop, conf=self.conf, iou=self.iou, verbose=False)
        subs = []
        for box in results[0].boxes.data.cpu().numpy():
            sx1, sy1, sx2, sy2, conf, cls_id = box
            cls_id = int(cls_id)
            subs.append(Detection(
                class_name=self.model.names[cls_id],
                class_id=cls_id,
                confidence=float(conf),
                # offset sub-bbox back to full-frame coordinates
                bbox=[int(sx1 + x1), int(sy1 + y1), int(sx2 + x1), int(sy2 + y1)],
            ))
        return subs
