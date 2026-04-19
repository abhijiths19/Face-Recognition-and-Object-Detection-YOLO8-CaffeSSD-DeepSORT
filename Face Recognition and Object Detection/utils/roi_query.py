"""
ROI Query — drag a box on the live window to identify what's inside it.
Runs Grounding DINO only on the selected crop (fast).
Mouse state is stored in ROISelector; call attach() once after cv2.namedWindow.
"""

import threading
import cv2
import numpy as np
from typing import Optional, Tuple, List
import config


class ROISelector:
    """Tracks mouse drag state and fires a GDINO query on release."""

    def __init__(self, gdino_detector):
        self._detector = gdino_detector
        self._drawing = False
        self._start: Optional[Tuple[int, int]] = None
        self._end: Optional[Tuple[int, int]] = None

        # last confirmed result — persists until next query
        self.roi_box: Optional[List[int]] = None        # [x1,y1,x2,y2]
        self.roi_labels: List[Tuple[str, float]] = []   # [(label, conf), ...]
        self._lock = threading.Lock()
        self._busy = False   # GDINO query in flight

    def attach(self, window_name: str):
        cv2.setMouseCallback(window_name, self._on_mouse)

    def _on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self._drawing = True
            self._start = (x, y)
            self._end = (x, y)

        elif event == cv2.EVENT_MOUSEMOVE and self._drawing:
            self._end = (x, y)

        elif event == cv2.EVENT_LBUTTONUP:
            self._drawing = False
            self._end = (x, y)
            x1 = min(self._start[0], self._end[0])
            y1 = min(self._start[1], self._end[1])
            x2 = max(self._start[0], self._end[0])
            y2 = max(self._start[1], self._end[1])
            if (x2 - x1) > 10 and (y2 - y1) > 10:
                self._fire_query([x1, y1, x2, y2])

        elif event == cv2.EVENT_RBUTTONDOWN:
            # right-click clears the last result
            with self._lock:
                self.roi_box = None
                self.roi_labels = []

    def _fire_query(self, bbox: List[int]):
        if self._busy:
            return
        self._busy = True
        # run GDINO in background thread so the live feed doesn't freeze
        t = threading.Thread(target=self._query_worker, args=(bbox,), daemon=True)
        t.start()

    def _query_worker(self, bbox: List[int]):
        try:
            # store the frame reference set by main loop
            frame = self._current_frame
            if frame is None:
                return
            x1, y1, x2, y2 = bbox
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                return

            # temporarily override prompt to the broad query prompt
            original = config.GDINO_PROMPT
            config.GDINO_PROMPT = config.GDINO_QUERY_PROMPT
            detections = self._detector.detect(crop)
            config.GDINO_PROMPT = original

            # re-map bbox coords back to full-frame space
            labels = []
            for det in detections:
                labels.append((det.class_name, det.confidence))

            # keep top-3 by confidence
            labels.sort(key=lambda t: t[1], reverse=True)
            labels = labels[:3]

            with self._lock:
                self.roi_box = bbox
                self.roi_labels = labels
        finally:
            self._busy = False

    def update_frame(self, frame: np.ndarray):
        """Call once per loop iteration so the query worker has the latest frame."""
        self._current_frame = frame.copy()

    def draw_in_progress(self, frame: np.ndarray) -> np.ndarray:
        """Draw the rubber-band box while user is dragging."""
        if self._drawing and self._start and self._end:
            x1 = min(self._start[0], self._end[0])
            y1 = min(self._start[1], self._end[1])
            x2 = max(self._start[0], self._end[0])
            y2 = max(self._start[1], self._end[1])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(frame, "Release to identify", (x1, max(y1 - 8, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        return frame

    def draw_result(self, frame: np.ndarray) -> np.ndarray:
        """Draw the last completed query result."""
        with self._lock:
            box = self.roi_box
            labels = self.roi_labels[:]
            busy = self._busy

        if box:
            x1, y1, x2, y2 = box
            color = (0, 200, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            if busy:
                cv2.putText(frame, "Identifying...", (x1, max(y1 - 8, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            elif labels:
                for i, (label, conf) in enumerate(labels):
                    text = f"{label}  {conf:.0%}"
                    cv2.putText(frame, text, (x1, max(y1 - 8 - i * 22, 12)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            else:
                cv2.putText(frame, "Nothing detected", (x1, max(y1 - 8, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 100, 255), 2)

        if self._busy and not box:
            cv2.putText(frame, "Identifying...", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)

        return frame
