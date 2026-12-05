"""Evaluation utilities."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from asl_translator.logging_config import setup_logging, get_logger

logger = get_logger(__name__)


def evaluate_model(model_path: str, data_dir: str) -> None:
    import tensorflow as tf
    from sklearn.metrics import classification_report, confusion_matrix

    model = tf.keras.models.load_model(model_path)
    ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        image_size=(64, 64),
        batch_size=32,
        shuffle=False,
    )
    class_names = ds.class_names
    y_true = []
    y_pred = []
    for images, labels in ds:
        preds = model.predict(images, verbose=0)
        y_true.extend(labels.numpy().tolist())
        y_pred.extend(np.argmax(preds, axis=1).tolist())

    print(classification_report(y_true, y_pred, target_names=class_names))
    cm = confusion_matrix(y_true, y_pred)
    out = Path("evaluation_report.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write("Confusion Matrix:\n")
        f.write(str(cm))
    logger.info("Evaluation report written to %s", out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ASL model")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--data-dir", type=str, required=True)
    args = parser.parse_args()
    setup_logging("INFO")
    evaluate_model(args.model, args.data_dir)


if __name__ == "__main__":
    main()