"""Dataset utilities for training."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

try:
    import tensorflow as tf  # type: ignore
except Exception:  # pragma: no cover
    tf = None


def load_datasets(
    data_dir: str,
    image_size: int = 64,
    batch_size: int = 32,
    validation_split: float = 0.2,
    seed: int = 42,
):
    if tf is None:
        raise RuntimeError("TensorFlow not available")
    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"Data directory not found: {data_path}")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_path,
        validation_split=validation_split,
        subset="training",
        seed=seed,
        image_size=(image_size, image_size),
        batch_size=batch_size,
        label_mode="int",
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_path,
        validation_split=validation_split,
        subset="validation",
        seed=seed,
        image_size=(image_size, image_size),
        batch_size=batch_size,
        label_mode="int",
    )

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
    return train_ds, val_ds, train_ds.class_names if hasattr(train_ds, "class_names") else None