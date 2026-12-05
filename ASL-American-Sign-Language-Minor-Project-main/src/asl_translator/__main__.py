"""CLI entry point."""

from __future__ import annotations

import argparse
from pathlib import Path

from asl_translator.config import ASLConfig
from asl_translator.logging_config import setup_logging
from asl_translator.pipeline import ASLPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time ASL Translator")
    parser.add_argument("--config", type=Path, default=None, help="Path to YAML config")
    parser.add_argument("--model", type=str, default=None, help="Override model path")
    parser.add_argument("--camera", type=int, default=None, help="Camera device index")
    parser.add_argument("--no-speech", action="store_true", help="Disable TTS")
    parser.add_argument("--demo", action="store_true", help="Run with mock predictions (no model required)")
    parser.add_argument("--no-mediapipe", action="store_true", help="Disable MediaPipe hand detection")
    parser.add_argument("--log-level", type=str, default=None)
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> ASLConfig:
    if args.config and args.config.exists():
        config = ASLConfig.from_yaml(args.config)
    else:
        config = ASLConfig()
    if args.model:
        config.model.path = args.model
    if args.camera is not None:
        config.camera.device_index = args.camera
    if args.no_speech:
        config.speech.enabled = False
    if args.no_mediapipe:
        config.model.use_mediapipe = False
    if args.log_level:
        config.log_level = args.log_level
    return config


def main() -> None:
    args = parse_args()
    config = build_config(args)
    setup_logging(config.log_level)
    pipeline = ASLPipeline(config, demo=args.demo)
    pipeline.run()


if __name__ == "__main__":
    main()