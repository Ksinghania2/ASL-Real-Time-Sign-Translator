"""Optional MediaPipe-based hand detection / ROI extraction."""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from asl_translator.logging_config import get_logger

logger = get_logger(__name__)

try:
    import mediapipe as mp  # type: ignore
except Exception:  # pragma: no cover
    mp = None


class HandDetector:
    def __init__(self, min_detection_confidence: float = 0.6, min_tracking_confidence: float = 0.5):
        self._hands = None
        if mp is not None:
            self._mp_hands = mp.solutions.hands
            self._hands = self._mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=1,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
        else:
            logger.warning("MediaPipe not available; falling back to fixed ROI")

    @property
    def available(self) -> bool:
        return self._hands is not None

    def detect_roi(
        self, frame: np.ndarray, box_size: int = 260
    ) -> Optional[Tuple[int, int, int, int]]:
        if self._hands is None:
            return None
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._hands.process(rgb)
        if not results.multi_hand_landmarks:
            return None
        lm = results.multi_hand_landmarks[0].landmark
        h, w = frame.shape[:2]
        xs = [p.x * w for p in lm]
        ys = [p.y * h for p in lm]
        cx, cy = int(sum(xs) / len(xs)), int(sum(ys) / len(ys))
        half = box_size // 2
        x1 = max(0, cx - half)
        y1 = max(0, cy - half)
        x2 = min(w, x1 + box_size)
        y2 = min(h, y1 + box_size)
        return x1, y1, x2, y2

    def close(self) -> None:
        if self._hands is not None:
            self._hands.close()