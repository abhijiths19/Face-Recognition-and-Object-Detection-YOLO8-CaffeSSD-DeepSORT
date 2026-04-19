"""
Side panel rendered next to the camera feed.
Clicking a row highlights that object class in the camera view.
"""

import cv2
import numpy as np
from typing import List, Optional, Dict

PANEL_W = 280
ROW_H   = 44
HEADER_H = 50
FOOTER_H = 36
BG       = (18, 18, 18)
ROW_BG   = (30, 30, 30)
ROW_SEL  = (0, 120, 60)
TEXT_COL = (220, 220, 220)
ACCENT   = (0, 230, 120)
DIM      = (110, 110, 110)
FONT     = cv2.FONT_HERSHEY_SIMPLEX


class SidePanel:
    def __init__(self):
        self.selected_class: Optional[str] = None
        self._rows: List[str] = []
        self._cam_w = 0
        self._cam_h = 0

    def build(self, cam_frame: np.ndarray, detections: list, faces: list) -> np.ndarray:
        self._cam_h, self._cam_w = cam_frame.shape[:2]

        counts: Dict[str, int] = {}
        for obj in detections:
            name = obj["class_name"]
            counts[name] = counts.get(name, 0) + 1
        if faces:
            counts["face"] = len(faces)
            glasses_count = sum(1 for f in faces if f.get("has_glasses"))
            if glasses_count:
                counts["glasses"] = glasses_count

        self._rows = sorted(counts.keys())
        panel = self._render_panel(counts, self._cam_h)
        return np.hstack([cam_frame, panel])

    def on_click(self, x: int, y: int):
        if x < self._cam_w:
            return
        row_idx = (y - HEADER_H) // ROW_H
        if y < HEADER_H or row_idx >= len(self._rows):
            return
        clicked = self._rows[row_idx]
        # second click on the same row deselects
        self.selected_class = None if self.selected_class == clicked else clicked

    def on_right_click(self, x: int, y: int):
        self.selected_class = None

    def _render_panel(self, counts: Dict[str, int], h: int) -> np.ndarray:
        panel = np.full((h, PANEL_W, 3), BG, dtype=np.uint8)

        cv2.rectangle(panel, (0, 0), (PANEL_W, HEADER_H), (25, 25, 25), -1)
        cv2.putText(panel, "Detected Objects", (12, 32), FONT, 0.62, ACCENT, 2)
        cv2.putText(panel, f"{sum(counts.values())} total", (PANEL_W - 80, 32), FONT, 0.45, DIM, 1)
        cv2.line(panel, (0, HEADER_H), (PANEL_W, HEADER_H), (50, 50, 50), 1)

        for i, cls in enumerate(self._rows):
            y0 = HEADER_H + i * ROW_H
            y1 = y0 + ROW_H
            if y1 > h - FOOTER_H:
                break

            is_sel = cls == self.selected_class
            bg = ROW_SEL if is_sel else (ROW_BG if i % 2 == 0 else BG)
            cv2.rectangle(panel, (0, y0), (PANEL_W, y1), bg, -1)
            cv2.circle(panel, (18, y0 + ROW_H // 2), 5, ACCENT if is_sel else DIM, -1)
            cv2.putText(panel, cls, (32, y0 + 27), FONT, 0.58,
                        (255, 255, 255) if is_sel else TEXT_COL, 1)

            badge = str(counts[cls])
            (bw, _), _ = cv2.getTextSize(badge, FONT, 0.5, 1)
            bx = PANEL_W - bw - 14
            cv2.rectangle(panel, (bx - 6, y0 + 10), (PANEL_W - 8, y1 - 10),
                          ACCENT if is_sel else (70, 70, 70), -1)
            cv2.putText(panel, badge, (bx, y0 + 29), FONT, 0.5,
                        (0, 0, 0) if is_sel else (180, 180, 180), 1)
            cv2.line(panel, (0, y1), (PANEL_W, y1), (40, 40, 40), 1)

        cv2.rectangle(panel, (0, h - FOOTER_H), (PANEL_W, h), (25, 25, 25), -1)
        cv2.putText(panel, "Click to highlight | Right-click clear",
                    (8, h - 12), FONT, 0.38, DIM, 1)

        return panel
