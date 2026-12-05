from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

try:
    import mediapipe as mp
except Exception:  # pragma: no cover
    mp = None

try:
    from mediapipe.tasks.python.vision.hand_landmarker import HandLandmarker
except Exception:  # pragma: no cover
    HandLandmarker = None

from config import (
    MAX_NUM_HANDS,
    MIN_DETECTION_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
    MODEL_COMPLEXITY,
)


class HandDetector:
    """MediaPipe hand detector compatible with the installed package API."""

    def __init__(
        self,
        max_num_hands: int = MAX_NUM_HANDS,
        min_detection_confidence: float = MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence: float = MIN_TRACKING_CONFIDENCE,
        model_complexity: int = MODEL_COMPLEXITY,
    ) -> None:
        self._hands = None
        self._detector = None
        self._available = False

        if mp is not None and hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            try:
                self._hands = mp.solutions.hands.Hands(
                    static_image_mode=False,
                    max_num_hands=max_num_hands,
                    min_detection_confidence=min_detection_confidence,
                    min_tracking_confidence=min_tracking_confidence,
                )
                self._available = True
            except Exception:
                self._hands = None

        if self._hands is None and HandLandmarker is not None:
            model_candidates = [
                Path(__file__).resolve().parent / "models" / "hand_landmarker.task",
                Path(__file__).resolve().parent / "models" / "hand_landmarker.tflite",
                Path(__file__).resolve().parent / "hand_landmarker.task",
                Path(__file__).resolve().parent / "hand_landmarker.tflite",
            ]
            model_path = next((str(p) for p in model_candidates if p.exists()), None)
            if model_path is not None:
                try:
                    self._detector = HandLandmarker.create_from_model_path(model_path)
                    self._available = True
                except Exception:
                    self._detector = None

    @property
    def available(self) -> bool:
        return self._available

    def detect(self, frame_bgr: np.ndarray) -> Optional[List[Tuple[float, float, float]]]:
        """Return the first hand's normalized landmarks as 21 (x, y, z) points."""
        if frame_bgr is None:
            return None

        if self._hands is not None:
            try:
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                results = self._hands.process(rgb)
                if not getattr(results, "multi_hand_landmarks", None):
                    return None
                landmarks = results.multi_hand_landmarks[0].landmark
                return [(float(lm.x), float(lm.y), float(lm.z)) for lm in landmarks]
            except Exception:
                return None

        if self._detector is not None:
            try:
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = self._detector.detect(image)
                if not getattr(result, "hand_landmarks", None):
                    return None
                landmarks = result.hand_landmarks[0]
                return [(float(lm.x), float(lm.y), float(lm.z)) for lm in landmarks]
            except Exception:
                return None

        return None

    def close(self) -> None:
        if self._hands is not None and hasattr(self._hands, "close"):
            try:
                self._hands.close()
            except Exception:
                pass
        if self._detector is not None and hasattr(self._detector, "close"):
            try:
                self._detector.close()
            except Exception:
                pass
        self._hands = None
        self._detector = None
        self._available = False