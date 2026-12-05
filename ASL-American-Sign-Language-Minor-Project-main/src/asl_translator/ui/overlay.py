"""On-screen UI overlay helpers."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def draw_roi(frame: np.ndarray, box: Tuple[int, int, int, int], color=(0, 255, 0)) -> None:
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)


def draw_prediction(
    frame: np.ndarray,
    text: str,
    origin: Tuple[int, int],
    color=(0, 255, 0),
) -> None:
    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)


def draw_fps(frame: np.ndarray, fps: float) -> None:
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def draw_text_panel(frame: np.ndarray, sentence: str, current_word: str) -> None:
    h, w = frame.shape[:2]
    panel_y = h - 60
    cv2.rectangle(frame, (0, panel_y), (w, h), (0, 0, 0), -1)
    cv2.putText(frame, f"Word: {current_word}", (10, panel_y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.putText(frame, f"Sentence: {sentence}", (10, panel_y + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def draw_confidence_bar(frame: np.ndarray, confidence: float, origin: Tuple[int, int], width: int = 120) -> None:
    x, y = origin
    filled = int(width * (confidence / 100.0))
    cv2.rectangle(frame, (x, y), (x + width, y + 12), (50, 50, 50), -1)
    cv2.rectangle(frame, (x, y), (x + filled, y + 12), (0, 255, 0), -1)
    cv2.putText(frame, f"{confidence:.1f}%", (x + width + 8, y + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)