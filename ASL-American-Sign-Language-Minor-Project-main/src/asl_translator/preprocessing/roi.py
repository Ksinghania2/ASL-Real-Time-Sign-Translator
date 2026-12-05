"""Image preprocessing utilities."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def resize_roi(roi: np.ndarray, size: int) -> np.ndarray:
    if roi is None or roi.size == 0:
        raise ValueError("Empty ROI provided")
    return cv2.resize(roi, (size, size), interpolation=cv2.INTER_AREA)


def bgr_to_rgb(frame: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def normalize(img: np.ndarray) -> np.ndarray:
    return img.astype(np.float32) / 255.0


def prepare_tensor(
    roi: np.ndarray,
    target_size: int = 64,
    normalize_pixels: bool = True,
) -> np.ndarray:
    """Convert a BGR ROI into a model-ready (1, H, W, 3) float tensor."""
    resized = resize_roi(roi, target_size)
    rgb = bgr_to_rgb(resized)
    arr = rgb.astype(np.float32)
    if normalize_pixels:
        arr = arr / 255.0
    return np.expand_dims(arr, axis=0)


def compute_roi_box(
    frame_shape: Tuple[int, int, int],
    box_size: int,
    x_ratio: float,
    y_ratio: float,
) -> Tuple[int, int, int, int]:
    h, w = frame_shape[:2]
    x1 = int(w * x_ratio)
    y1 = int(h * y_ratio)
    x2 = min(w, x1 + box_size)
    y2 = min(h, y1 + box_size)
    return x1, y1, x2, y2