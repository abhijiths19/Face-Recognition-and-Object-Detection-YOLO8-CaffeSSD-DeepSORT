import cv2
import json
import random
import numpy as np
from typing import List
import config

random.seed(42)
_PALETTE = [(random.randint(60, 255), random.randint(60, 255), random.randint(60, 255))
            for _ in range(200)]


def _color(track_id: int):
    return _PALETTE[track_id % len(_PALETTE)]


class FrameRenderer:
    def __init__(self, frame_width: int, frame_height: int, fps: int):
        self._writer = None
        if config.SAVE_OUTPUT_VIDEO:
            import os, sys
            os.makedirs("output", exist_ok=True)
            # avc1 (H.264) on macOS; mp4v on Linux/Windows
            codec = "avc1" if sys.platform == "darwin" else "mp4v"
            fourcc = cv2.VideoWriter_fourcc(*codec)
            self._writer = cv2.VideoWriter(
                config.OUTPUT_VIDEO_PATH, fourcc, fps, (frame_width, frame_height)
            )
            if not self._writer.isOpened():
                print("[Renderer] Video writer failed to open — saving disabled.")
                self._writer = None
        self._json_records: List[dict] = []

    def render(self, frame: np.ndarray, frame_data: dict,
               highlight_class: str = None) -> np.ndarray:
        vis = frame.copy()

        for obj in frame_data.get("objects", []):
            cls = obj["class_name"]
            tid = obj.get("track_id")
            is_highlight = highlight_class and cls == highlight_class

            color     = (0, 230, 120) if is_highlight else (_color(tid) if tid else (0, 220, 0))
            thickness = 4 if is_highlight else 2
            x1, y1, x2, y2 = obj["bbox"]
            label = f"{cls} #{tid}" if tid else cls

            cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)

            if is_highlight:
                # filled background makes the label readable against any background
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                ly = max(y1 - 6, 14)
                cv2.rectangle(vis, (x1, ly - th - 4), (x1 + tw + 4, ly + 2), color, -1)
                cv2.putText(vis, label, (x1 + 2, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
            else:
                cv2.putText(vis, label, (x1, max(y1 - 6, 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

            for sub in obj.get("sub_objects", []):
                sx1, sy1, sx2, sy2 = sub["bbox"]
                cv2.rectangle(vis, (sx1, sy1), (sx2, sy2), (255, 140, 0), 1)
                cv2.putText(vis, sub["class_name"], (sx1, max(sy1 - 4, 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 140, 0), 1)

        for face in frame_data.get("faces", []):
            fx1, fy1, fx2, fy2 = face["bbox"]
            tid = face.get("parent_track_id")
            is_highlight = highlight_class == "face"
            color     = (0, 230, 120) if is_highlight else (_color(tid) if tid else (0, 80, 255))
            thickness = 4 if is_highlight else 2
            method_tag   = "F" if face["method"] == "ssd" else "P"
            glasses_tag  = " [Glasses]" if face.get("has_glasses") else ""
            cv2.rectangle(vis, (fx1, fy1), (fx2, fy2), color, thickness)
            cv2.putText(vis, f"Face[{method_tag}]{glasses_tag}", (fx1, max(fy1 - 6, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)

        return vis

    def write_frame(self, annotated: np.ndarray):
        if self._writer:
            self._writer.write(annotated)

    def log_frame(self, frame_data: dict):
        if config.LOG_JSON:
            self._json_records.append(frame_data)

    def finalize(self):
        if self._writer:
            self._writer.release()
        if config.LOG_JSON and self._json_records:
            import os
            os.makedirs("output", exist_ok=True)
            with open(config.OUTPUT_JSON_PATH, "w") as f:
                json.dump(self._json_records, f, indent=2)
            print(f"[Renderer] JSON → {config.OUTPUT_JSON_PATH}")
        if config.SAVE_OUTPUT_VIDEO:
            print(f"[Renderer] Video → {config.OUTPUT_VIDEO_PATH}")
