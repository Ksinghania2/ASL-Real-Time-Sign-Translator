"""Temporal smoothing and stabilization utilities."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from typing import Deque, List, Optional


@dataclass
class StabilizedPrediction:
    label: str
    confidence: float
    stable: bool


class TemporalSmoother:
    """Majority-vote smoothing over a sliding window of predictions."""

    def __init__(self, window_size: int = 15, min_stable_frames: int = 8):
        self.window_size = window_size
        self.min_stable_frames = min_stable_frames
        self._history: Deque[str] = deque(maxlen=window_size)

    def update(self, label: str) -> str:
        self._history.append(label)
        counts = Counter(self._history)
        return counts.most_common(1)[0][0]

    def reset(self) -> None:
        self._history.clear()

    @property
    def history(self) -> List[str]:
        return list(self._history)

    def is_stable(self, label: str) -> bool:
        if not self._history:
            return False
        counts = Counter(self._history)
        return counts.get(label, 0) >= self.min_stable_frames


class ConfidenceGate:
    def __init__(self, threshold: float = 92.0):
        self.threshold = threshold

    def passes(self, confidence: float) -> bool:
        return confidence >= self.threshold