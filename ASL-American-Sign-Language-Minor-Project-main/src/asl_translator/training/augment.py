"""Data augmentation helpers."""

from __future__ import annotations

try:
    import tensorflow as tf  # type: ignore
except Exception:  # pragma: no cover
    tf = None


def build_augmentation() -> "tf.keras.Sequential":
    if tf is None:
        raise RuntimeError("TensorFlow not available")
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.15),
            tf.keras.layers.RandomZoom(0.1),
            tf.keras.layers.RandomContrast(0.1),
        ],
        name="augmentation",
    )