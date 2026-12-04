"""Camera window: the picture with the three tags marked and the run's state.  q or Esc stops."""
from __future__ import annotations

import math
from typing import Optional

import cv2
import numpy as np

from .vision import three_tags

COLOURS = {1: (60, 200, 60), 2: (230, 150, 40), 3: (40, 140, 240)}     # BGR


def annotate(frame: np.ndarray, detections, lines=()) -> np.ndarray:
    img = frame.copy()
    h, w = img.shape[:2]
    scale = max(0.5, w / 1280.0)
    cv2.line(img, (w // 2, 0), (w // 2, h), (90, 90, 90), 1)
    tags = three_tags(list(detections or []))
    named = list(zip((1, 2, 3), tags)) if tags else [(None, d) for d in detections or []]
    for role, d in named:
        colour = COLOURS.get(role, (160, 160, 160))
        cv2.polylines(img, [np.round(d.corners).astype(int).reshape(-1, 1, 2)], True, colour, 2)
        cv2.circle(img, (int(round(d.u)), int(round(d.v))), 4, colour, -1)
        text = (f"Tag {role}" if role else f"id {d.tag_id}") + f"  {math.degrees(d.bearing):+.3f} deg"
        cv2.putText(img, text, (int(d.u) - 80, int(d.v) - int(28 * scale)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, colour, 2, cv2.LINE_AA)
    y = int(30 * scale)
    for line in lines:
        cv2.putText(img, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * scale, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(img, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * scale, (255, 255, 255), 2,
                    cv2.LINE_AA)
        y += int(30 * scale)
    return img


class LiveView:
    def __init__(self, enabled: bool = True, name: str = "phase5"):
        self.enabled, self._open, self.NAME = enabled, False, name

    def show(self, image: Optional[np.ndarray]) -> Optional[int]:
        """Show one picture; returns the key pressed (or None)."""
        if not self.enabled:
            return None
        try:
            if image is not None:
                if not self._open:
                    cv2.namedWindow(self.NAME, cv2.WINDOW_NORMAL)
                    self._open = True
                cv2.imshow(self.NAME, image)
            key = cv2.waitKey(1) & 0xFF if self._open else 255
        except cv2.error:                       # no display: run without the window
            self.enabled = False
            return None
        return None if key == 255 else key

    def close(self):
        if self._open:
            try:
                cv2.destroyWindow(self.NAME)
                cv2.waitKey(1)
            except cv2.error:
                pass
            self._open = False
