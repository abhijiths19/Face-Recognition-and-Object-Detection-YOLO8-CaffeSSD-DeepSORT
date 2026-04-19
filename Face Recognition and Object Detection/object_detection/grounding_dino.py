"""
Open-vocabulary detector using Grounding DINO.
Detects any object described in plain text — no retraining needed.
"""

import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from dataclasses import dataclass, field
from typing import List
import numpy as np
import torch
torch.set_num_threads(1)
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
import config


@dataclass
class Detection:
    class_name: str
    class_id: int       # stable hash of the label string
    confidence: float
    bbox: List[int]     # [x1, y1, x2, y2]
    sub_objects: List = field(default_factory=list)


class GroundingDINODetector:
    def __init__(self):
        print(f"[GDINO] Loading {config.GDINO_MODEL} — downloads ~700 MB on first run...")
        self._processor = AutoProcessor.from_pretrained(config.GDINO_MODEL, use_fast=False)
        self._model = AutoModelForZeroShotObjectDetection.from_pretrained(config.GDINO_MODEL)
        self._device = "cpu"
        self._model.to(self._device)
        self._model.eval()
        print("[GDINO] Ready.")

    def detect(self, frame: np.ndarray) -> List[Detection]:
        h, w = frame.shape[:2]
        pil_image = Image.fromarray(frame[:, :, ::-1])  # BGR → RGB

        inputs = self._processor(
            images=pil_image,
            text=config.GDINO_PROMPT,
            return_tensors="pt",
        ).to(self._device)

        with torch.no_grad():
            outputs = self._model(**inputs)

        results = self._processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            target_sizes=[(h, w)],
        )[0]

        detections: List[Detection] = []
        for box, score, label in zip(results["boxes"], results["scores"], results["labels"]):
            if float(score) < config.GDINO_BOX_THRESHOLD:
                continue
            x1, y1, x2, y2 = box.tolist()
            name = label.strip()
            detections.append(Detection(
                class_name=name,
                class_id=abs(hash(name)) % 10000,
                confidence=float(score),
                bbox=[max(0, int(x1)), max(0, int(y1)), min(w, int(x2)), min(h, int(y2))],
            ))

        return detections
