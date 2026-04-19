"""
Camera capture utilities.
ThreadedCapture is the primary class — a background thread drains the camera
buffer continuously so the display loop always gets the freshest frame.
"""

import cv2
import threading
import numpy as np
import config


class ThreadedCapture:

    def __init__(self, source=None):
        self.source = source if source is not None else config.INPUT_SOURCE
        self._cap = cv2.VideoCapture(self.source)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open input source: {self.source}")

        self.fps    = int(self._cap.get(cv2.CAP_PROP_FPS)) or 30
        self.width  = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        self._frame: np.ndarray = None
        self._stopped = False
        self._lock = threading.Lock()

        t = threading.Thread(target=self._reader, daemon=True)
        t.start()

    def _reader(self):
        while not self._stopped:
            ret, frame = self._cap.read()
            if not ret:
                self._stopped = True
                break
            if config.RESIZE_WIDTH > 0:
                scale = config.RESIZE_WIDTH / frame.shape[1]
                frame = cv2.resize(
                    frame,
                    (config.RESIZE_WIDTH, int(frame.shape[0] * scale)),
                    interpolation=cv2.INTER_LINEAR,
                )
            with self._lock:
                self._frame = frame

    def read(self):
        with self._lock:
            return self._frame.copy() if self._frame is not None else None

    @property
    def stopped(self):
        return self._stopped

    def release(self):
        self._stopped = True
        self._cap.release()


# Sequential fallback — kept for video-file playback and testing
class FrameCapture:
    def __init__(self, source=None):
        self.source = source if source is not None else config.INPUT_SOURCE
        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open input source: {self.source}")
        self.fps    = int(self.cap.get(cv2.CAP_PROP_FPS)) or 30
        self.width  = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._frame_idx = 0

    def __iter__(self):
        return self

    def __next__(self):
        while True:
            ret, frame = self.cap.read()
            if not ret:
                raise StopIteration
            self._frame_idx += 1
            if (self._frame_idx - 1) % config.FRAME_SKIP != 0:
                continue
            if config.RESIZE_WIDTH > 0 and frame.shape[1] != config.RESIZE_WIDTH:
                scale = config.RESIZE_WIDTH / frame.shape[1]
                frame = cv2.resize(frame, (config.RESIZE_WIDTH, int(frame.shape[0] * scale)))
            return self._frame_idx, frame

    def release(self):
        self.cap.release()
