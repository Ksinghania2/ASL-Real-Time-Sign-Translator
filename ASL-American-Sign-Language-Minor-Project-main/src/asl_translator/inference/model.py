"""Model loading and prediction helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional

import numpy as np

from asl_translator.logging_config import get_logger

logger = get_logger(__name__)

try:
    import tensorflow as tf  # type: ignore
except Exception:  # pragma: no cover
    tf = None  # type: ignore


class ModelLoader:
    def __init__(self, path: str):
        self.path = path
        self.model: Optional[Any] = None

    def load(self) -> bool:
        if tf is None:
            logger.error("TensorFlow is not available")
            return False
        p = Path(self.path)
        if not p.exists():
            logger.error("Model file not found: %s", p)
            return False
        try:
            self.model = tf.keras.models.load_model(str(p))
            logger.info("Model loaded from %s", p)
            return True
        except Exception as exc:  # pragma: no cover
            logger.exception("Failed to load model: %s", exc)
            return False

    def has_rescaling_layer(self) -> bool:
        if self.model is None:
            return False
        try:
            return any(isinstance(layer, tf.keras.layers.Rescaling) for layer in self.model.layers)
        except Exception:
            return False


class Predictor:
    def __init__(self, loader: ModelLoader, class_names: List[str]):
        self.loader = loader
        self.class_names = class_names

    def predict(self, tensor: np.ndarray) -> tuple[str, float, np.ndarray]:
        if self.loader.model is None:
            raise RuntimeError("Model not loaded")
        preds = self.loader.model.predict(tensor, verbose=0)[0]
        # Stable softmax
        shifted = preds - np.max(preds)
        probs = np.exp(shifted)
        probs = probs / probs.sum()
        idx = int(np.argmax(probs))
        label = self.class_names[idx] if idx < len(self.class_names) else str(idx)
        confidence = float(probs[idx] * 100.0)
        return label, confidence, probs
class MockPredictor:
    """Demo predictor that cycles through letters for UI demonstration."""

    def __init__(self, class_names: List[str]):
        self.class_names = [c for c in class_names if c not in ("nothing",)]
        self._counter = 0
        self._stable = self.class_names[0] if self.class_names else "A"

    def predict(self, tensor: np.ndarray) -> tuple[str, float, np.ndarray]:
        self._counter += 1
        if self._counter % 20 == 0:
            idx = (self._counter // 20) % len(self.class_names)
            self._stable = self.class_names[idx]
        probs = np.zeros(len(self.class_names), dtype=np.float32)
        i = self.class_names.index(self._stable) if self._stable in self.class_names else 0
        probs[i] = 0.95
        s = probs.sum()
        if s > 0:
            probs = probs / s
        return self._stable, 95.0, probs