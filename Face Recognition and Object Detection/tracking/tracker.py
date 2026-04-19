"""
DeepSORT tracker wrapper.
Uses appearance embeddings (MobileNet) to maintain stable IDs across occlusions,
unlike pure IoU trackers that lose identity whenever boxes stop overlapping.
"""

from dataclasses import dataclass
from typing import List
from deep_sort_realtime.deepsort_tracker import DeepSort
import numpy as np
import config


@dataclass
class Track:
    track_id: int
    bbox: List[int]     # [x1, y1, x2, y2]
    class_name: str
    age: int = 1


class DeepSORTTracker:
    def __init__(self):
        self._tracker = DeepSort(
            max_age=config.MAX_LOST_FRAMES,
            n_init=2,               # require 2 hits before confirming a track
            nms_max_overlap=1.0,
            embedder="mobilenet",
            half=False,
            bgr=True,
        )

    def update(self, detections, frame: np.ndarray) -> List[Track]:
        if not detections:
            self._tracker.update_tracks([], frame=frame)
            return []

        # DeepSORT input format: ([left, top, w, h], confidence, class_name)
        ds_input = []
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            ds_input.append(([x1, y1, x2 - x1, y2 - y1], det.confidence, det.class_name))

        raw_tracks = self._tracker.update_tracks(ds_input, frame=frame)

        tracks = []
        for t in raw_tracks:
            if not t.is_confirmed():
                continue
            ltrb = t.to_ltrb()
            tracks.append(Track(
                track_id=int(t.track_id),   # DeepSORT returns numpy.int64
                bbox=[int(ltrb[0]), int(ltrb[1]), int(ltrb[2]), int(ltrb[3])],
                class_name=t.det_class or "person",
                age=int(t.age),
            ))
        return tracks
