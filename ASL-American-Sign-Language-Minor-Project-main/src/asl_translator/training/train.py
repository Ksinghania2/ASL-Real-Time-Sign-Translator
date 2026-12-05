"""Training entry point."""

from __future__ import annotations

import argparse
from pathlib import Path

from asl_translator.config import ASLConfig, TrainingConfig
from asl_translator.logging_config import setup_logging, get_logger
from asl_translator.training.dataset import load_datasets
from asl_translator.training.model_builder import build_cnn

logger = get_logger(__name__)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Train ASL model")
    parser.add_argument("--data-dir", type=str, default="data/raw")
    parser.add_argument("--output", type=str, default="models/asl_image_model.keras")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    args = parser.parse_args(argv)

    setup_logging("INFO")
    import tensorflow as tf

    cfg = TrainingConfig(data_dir=args.data_dir)
    if args.epochs:
        cfg.epochs = args.epochs
    if args.batch_size:
        cfg.batch_size = args.batch_size

    train_ds, val_ds, class_names = load_datasets(
        cfg.data_dir,
        image_size=cfg.image_size,
        batch_size=cfg.batch_size,
        validation_split=cfg.validation_split,
    )
    num_classes = len(class_names) if class_names else 29
    model = build_cnn(num_classes=num_classes, input_shape=(cfg.image_size, cfg.image_size, 3), learning_rate=cfg.learning_rate)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=cfg.early_stopping_patience, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(args.output, save_best_only=True),
        tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=2),
    ]

    model.fit(train_ds, validation_data=val_ds, epochs=cfg.epochs, callbacks=callbacks)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    model.save(args.output)
    logger.info("Model saved to %s", args.output)

    # Save class names
    import json
    with open(Path(args.output).with_suffix(".classes.json"), "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)


if __name__ == "__main__":
    main()