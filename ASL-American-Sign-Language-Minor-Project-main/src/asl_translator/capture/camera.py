"""Camera capture wrapper."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from asl_translator.logging_config import get_logger

logger = get_logger(__name__)


class CameraCapture:
    def __init__(self, device_index: int = 0, width: int = 640, height: int = 480):
        self.device_index = device_index
        self.width = width
        self.height = height
        self._cap: Optional[cv2.VideoCapture] = None

    def open(self) -> bool:
        self._cap = cv2.VideoCapture(self.device_index)
        if not self._cap or not self._cap.isOpened():
            logger.error("Unable to open camera device %d", self.device_index)
            return False
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        logger.info("Camera %d opened (%dx%d)", self.device_index, self.width, self.height)
        return True

    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        if self._cap is None:
            return False, None
        return self._cap.read()

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
            logger.info("Camera released")

    def __enter__(self) -> "CameraCapture":
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.release()