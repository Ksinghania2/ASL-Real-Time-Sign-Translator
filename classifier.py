"""
ONNX Runtime classifier wrapper for fast, zero-latency ASL inference.

Loads a trained .onnx model and class_map.json, then predicts the ASL class
from a 63-dimensional normalized landmark vector.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import onnxruntime as ort

from config import CLASS_MAP_PATH, CONFIDENCE_THRESHOLD, MODEL_PATH


class ASLClassifier:
    """ONNX Runtime-backed ASL gesture classifier."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        class_map_path: Path = CLASS_MAP_PATH,
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
    ) -> None:
        self.model_path = model_path
        self.class_map_path = class_map_path
        self.confidence_threshold = confidence_threshold
        self._session: Optional[ort.InferenceSession] = None
        self._class_names: List[str] = []
        self._input_name: Optional[str] = None
        self._scores_name: Optional[str] = None

    def load(self) -> bool:
        """Load the ONNX model and class map. Returns True on success."""
        if not self.model_path.exists():
            return False
        if not self.class_map_path.exists():
            return False

        # CPU execution provider for maximum compatibility / zero GPU dependency
        self._session = ort.InferenceSession(
            str(self.model_path),
            providers=["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name
        self._scores_name = self._session.get_outputs()[-1].name

        with self.class_map_path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        self._class_names = [raw[str(i)] for i in range(len(raw))]
        return True

    def is_loaded(self) -> bool:
        return self._session is not None

    def predict(
        self, landmarks: np.ndarray
    ) -> Tuple[Optional[str], Optional[float]]:
        """
        Predict the ASL class from a normalized landmark vector.

        Returns (class_name, confidence) or (None, None) if no model loaded
        or confidence below threshold.
        """
        if self._session is None or self._input_name is None or self._scores_name is None:
            return None, None

        # Ensure shape (1, 63) float32
        x = landmarks.reshape(1, -1).astype(np.float32)
        scores = self._session.run(
            [self._scores_name], {self._input_name: x}
        )[0][0]

        # Normalize LinearSVC decision scores for a relative confidence value.
        exp_scores = np.exp(scores - np.max(scores))
        probs = exp_scores / exp_scores.sum()

        best_idx = int(np.argmax(probs))
        best_conf = float(probs[best_idx])

        if best_conf < self.confidence_threshold:
            return None, best_conf

        return self._class_names[best_idx], best_conf

    @property
    def class_names(self) -> List[str]:
        return self._class_names