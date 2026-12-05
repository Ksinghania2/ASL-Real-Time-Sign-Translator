"""Real-time American Sign Language (ASL) translation engine.

Top-level package providing capture, preprocessing, inference, smoothing,
speech synthesis and training utilities.
"""

__version__ = "1.0.0"
__author__ = "ASL Translator Contributors"

from asl_translator.config import ASLConfig  # noqa: E402

__all__ = ["ASLConfig", "__version__"]