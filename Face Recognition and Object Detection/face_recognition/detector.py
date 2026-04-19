"""
Face detection with optional glasses identification.
SSD (Caffe) handles frontal face detection; GlassesChecker runs GDINO
on each face crop in a background thread to avoid blocking the camera.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict
import os
import threading
import cv2
import numpy as np
import config


@dataclass
class FaceDetection:
    bbox: List[int]             # [x1, y1, x2, y2]
    confidence: float
    method: str                 # "ssd" | "haar"
    has_glasses: bool = False
    parent_track_id: Optional[int] = None


class GlassesChecker:
    """
    Async GDINO-based glasses detector.
    Each face bbox gets queried once; results are cached until the face leaves frame.
    """

    def __init__(self):
        from object_detection.grounding_dino import GroundingDINODetector
        self._gdino = GroundingDINODetector()
        self._cache: Dict[Tuple, bool] = {}
        self._pending: set = set()
        self._lock = threading.Lock()

    def query(self, frame: np.ndarray, bbox: List[int]):
        key = tuple(bbox)
        with self._lock:
            if key in self._cache or key in self._pending:
                return
            self._pending.add(key)
        threading.Thread(target=self._worker, args=(frame.copy(), bbox, key), daemon=True).start()

    def has_glasses(self, bbox: List[int]) -> bool:
        return self._cache.get(tuple(bbox), False)

    def evict_old(self, active_bboxes: List[List[int]]):
        active = {tuple(b) for b in active_bboxes}
        with self._lock:
            for k in [k for k in self._cache if k not in active]:
                del self._cache[k]

    def _worker(self, frame: np.ndarray, bbox: List[int], key: Tuple):
        x1, y1, x2, y2 = bbox
        crop = frame[y1:y2, x1:x2]
        result = False
        if crop.size > 0:
            # temporarily swap the global prompt for the focused glasses prompt
            original = config.GDINO_PROMPT
            config.GDINO_PROMPT = config.GLASSES_GDINO_PROMPT
            try:
                result = len(self._gdino.detect(crop)) > 0
            finally:
                config.GDINO_PROMPT = original
        with self._lock:
            self._cache[key] = result
            self._pending.discard(key)


class FaceDetector:
    def __init__(self):
        self._ssd = None
        self._profile_haar = None
        self._glasses: Optional[GlassesChecker] = None
        self._frame_count = 0
        self._last_faces: List[FaceDetection] = []
        self._load_models()

    def _load_models(self):
        proto, weights = config.CAFFE_PROTO, config.CAFFE_MODEL
        if os.path.exists(proto) and os.path.exists(weights):
            self._ssd = cv2.dnn.readNetFromCaffe(proto, weights)
        else:
            print("[FaceDetector] Caffe model not found — SSD disabled.")

        if config.ENABLE_PROFILE_FACE:
            self._profile_haar = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_profileface.xml"
            )

        if config.ENABLE_GLASSES_DETECTION:
            print("[FaceDetector] Loading GDINO for glasses detection...")
            self._glasses = GlassesChecker()
            print("[FaceDetector] Glasses detector ready.")

    def detect(self, frame: np.ndarray) -> List[FaceDetection]:
        self._frame_count += 1
        if self._frame_count % config.FACE_SKIP != 0:
            return self._last_faces

        faces: List[FaceDetection] = []
        h, w = frame.shape[:2]

        if self._ssd is not None:
            blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), (104.0, 177.0, 123.0))
            self._ssd.setInput(blob)
            dets = self._ssd.forward()
            for i in range(dets.shape[2]):
                conf = float(dets[0, 0, i, 2])
                if conf < config.FACE_CONF_THRESHOLD:
                    continue
                box = dets[0, 0, i, 3:7] * np.array([w, h, w, h])
                x1, y1, x2, y2 = box.astype(int)
                bbox = [max(0, x1), max(0, y1), min(w, x2), min(h, y2)]

                if self._glasses:
                    self._glasses.query(frame, bbox)
                    has_g = self._glasses.has_glasses(bbox)
                else:
                    has_g = False

                faces.append(FaceDetection(bbox=bbox, confidence=conf,
                                           method="ssd", has_glasses=has_g))

        if self._profile_haar is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            profile = self._profile_haar.detectMultiScale(
                gray,
                scaleFactor=config.HAAR_SCALE_FACTOR,
                minNeighbors=config.HAAR_MIN_NEIGHBORS,
                minSize=config.HAAR_MIN_SIZE,
            )
            for (px, py, pw, ph) in (profile if len(profile) else []):
                faces.append(FaceDetection(bbox=[px, py, px + pw, py + ph],
                                           confidence=1.0, method="haar"))

        if self._glasses:
            self._glasses.evict_old([f.bbox for f in faces])

        self._last_faces = faces
        return faces
