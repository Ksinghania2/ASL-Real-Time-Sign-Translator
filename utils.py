"""
Shared utilities: landmark normalization, drawing helpers, FPS counter,
and temporal smoothing for stable predictions.
"""
from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Deque, List, Optional, Tuple

import cv2
import numpy as np

from config import ASL_CLASSES, SMOOTHING_WINDOW


class FPSCounter:
    """Lightweight moving-average FPS counter."""

    def __init__(self, window_size: int = 30) -> None:
        self._timestamps: Deque[float] = deque(maxlen=window_size)

    def tick(self) -> float:
        """Record a frame timestamp and return current FPS."""
        now = cv2.getTickCount()
        self._timestamps.append(now)
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = (self._timestamps[-1] - self._timestamps[0]) / cv2.getTickFrequency()
        return (len(self._timestamps) - 1) / elapsed if elapsed > 0 else 0.0


class PredictionSmoother:
    """Temporal smoothing to reduce jittery predictions."""

    def __init__(self, window_size: int = SMOOTHING_WINDOW) -> None:
        self._buffer: Deque[Optional[int]] = deque(maxlen=window_size)

    def push(self, class_idx: Optional[int]) -> None:
        self._buffer.append(class_idx)

    def get(self) -> Optional[int]:
        """Return the most common class index in the buffer (ignoring None)."""
        if not self._buffer:
            return None
        valid = [c for c in self._buffer if c is not None]
        if not valid:
            return None
        return max(set(valid), key=valid.count)

    def reset(self) -> None:
        self._buffer.clear()


def normalize_landmarks(landmarks: List[Tuple[float, float, float]]) -> np.ndarray:
    """
    Normalize 21 hand landmarks to a translation- and scale-invariant vector.

    Returns a flat float32 array of shape (63,).
    """
    pts = np.array(landmarks, dtype=np.float32)  # (21, 3)

    # Translate so wrist (landmark 0) is at origin
    pts = pts - pts[0]

    # Scale by max distance from origin (avoid divide-by-zero)
    max_dist = np.max(np.linalg.norm(pts, axis=1))
    if max_dist > 1e-6:
        pts = pts / max_dist

    return pts.flatten().astype(np.float32)


def draw_landmarks(
    frame: np.ndarray,
    landmarks: List[Tuple[float, float, float]],
    color: Tuple[int, int, int] = (0, 255, 0),
) -> np.ndarray:
    """Draw hand landmarks and connections on the frame."""
    h, w = frame.shape[:2]
    points = [
        (int(x * w), int(y * h)) for x, y, _ in landmarks
    ]

    # MediaPipe hand connections
    connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),      # thumb
        (0, 5), (5, 6), (6, 7), (7, 8),      # index
        (5, 9), (9, 10), (10, 11), (11, 12), # middle
        (9, 13), (13, 14), (14, 15), (15, 16),# ring
        (13, 17), (17, 18), (18, 19), (19, 20),# pinky
        (0, 5), (5, 9), (9, 13), (13, 17), (17, 0),  # palm
    ]

    for pt in points:
        cv2.circle(frame, pt, 4, color, -1)
    for a, b in connections:
        cv2.line(frame, points[a], points[b], color, 2)

    return frame


def draw_ui(
    frame: np.ndarray,
    prediction: str,
    confidence: float,
    fps: float,
    recording: bool = False,
) -> np.ndarray:
    """Draw the HUD: prediction, confidence, FPS, recording indicator."""
    h, w = frame.shape[:2]

    # Semi-transparent overlay
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 90), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # Prediction text
    pred_text = f"Sign: {prediction}"
    cv2.putText(
        frame, pred_text, (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 2,
    )

    # Confidence
    conf_text = f"Confidence: {confidence:.2f}"
    cv2.putText(
        frame, conf_text, (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1,
    )

    # FPS
    fps_text = f"FPS: {fps:.1f}"
    cv2.putText(
        frame, fps_text, (w - 120, 35),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2,
    )

    # Recording indicator
    if recording:
        cv2.circle(frame, (w - 30, h - 30), 12, (0, 0, 255), -1)
        cv2.putText(
            frame, "RECORDING", (w - 180, h - 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2,
        )

    return frame


def save_class_map(path: Path, classes: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump({i: c for i, c in enumerate(classes)}, f, indent=2)


def load_class_map(path: Path) -> List[str]:
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    return [raw[str(i)] for i in range(len(raw))]