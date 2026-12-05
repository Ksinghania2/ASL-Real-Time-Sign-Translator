"""Asynchronous text-to-speech worker."""

from __future__ import annotations

import multiprocessing
from multiprocessing import Process, Queue
from typing import Optional

from asl_translator.logging_config import get_logger

logger = get_logger(__name__)


def audio_worker(text_queue: Queue, rate: int = 180, volume: float = 1.0) -> None:
    """Run in a separate process to avoid threading conflicts."""
    try:
        import pyttsx3
    except Exception as exc:  # pragma: no cover
        logger.error("pyttsx3 unavailable: %s", exc)
        while True:
            item = text_queue.get()
            if item is None:
                break
        return

    try:
        engine = pyttsx3.init()
        engine.setProperty("rate", rate)
        engine.setProperty("volume", volume)
    except Exception as exc:  # pragma: no cover
        logger.error("TTS engine init failed: %s", exc)
        engine = None

    while True:
        text = text_queue.get()
        if text is None:
            break
        if engine is None:
            continue
        try:
            engine.say(text)
            engine.runAndWait()
        except Exception as exc:  # pragma: no cover
            logger.error("TTS say failed: %s", exc)


class SpeechService:
    def __init__(self, rate: int = 180, volume: float = 1.0, enabled: bool = True):
        self.rate = rate
        self.volume = volume
        self.enabled = enabled
        self._queue: Optional[Queue] = None
        self._process: Optional[Process] = None

    def start(self) -> None:
        if not self.enabled:
            return
        self._queue = Queue()
        self._process = Process(target=audio_worker, args=(self._queue, self.rate, self.volume))
        self._process.daemon = True
        self._process.start()

    def say(self, text: str) -> None:
        if self.enabled and self._queue is not None:
            try:
                self._queue.put(text)
            except Exception as exc:
                logger.error("Failed to queue speech: %s", exc)

    def stop(self) -> None:
        if self._queue is not None:
            try:
                self._queue.put(None)
            except Exception:
                pass
        if self._process is not None:
            self._process.join(timeout=5)
            if self._process.is_alive():
                self._process.terminate()
        self._queue = None
        self._process = None