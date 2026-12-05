"""Main real-time translation pipeline."""

from __future__ import annotations

import time
from typing import Optional

import cv2
import numpy as np

from asl_translator.capture import CameraCapture
from asl_translator.config import ASLConfig
from asl_translator.inference import ModelLoader, Predictor, MockPredictor
from asl_translator.logging_config import get_logger, setup_logging
from asl_translator.preprocessing.roi import compute_roi_box, prepare_tensor
from asl_translator.smoothing import ConfidenceGate, TemporalSmoother
from asl_translator.speech import SpeechService
from asl_translator.text import SentenceBuilder
from asl_translator.ui import overlay
from asl_translator.vision import HandDetector

logger = get_logger(__name__)


class ASLPipeline:
    def __init__(self, config: ASLConfig, demo: bool = False):
        self.config = config
        self.demo = demo
        setup_logging(config.log_level)
        self.camera = CameraCapture(
            device_index=config.camera.device_index,
            width=config.camera.width,
            height=config.camera.height,
        )
        self.loader = ModelLoader(config.model.path)
        self.predictor = Predictor(self.loader, config.model.class_names)
        self.smoother = TemporalSmoother(
            window_size=config.smoothing.history_window_size,
            min_stable_frames=config.smoothing.min_stable_frames,
        )
        self.gate = ConfidenceGate(config.smoothing.confidence_threshold)
        self.speech = SpeechService(
            rate=config.speech.rate,
            volume=config.speech.volume,
            enabled=config.speech.enabled,
        )
        self.builder = SentenceBuilder()
        self.hand_detector = HandDetector() if config.model.use_mediapipe else None
        self._last_prediction = ""
        self._fps = 0.0

    def _load_model(self) -> bool:
        if self.demo:
            logger.info("Demo mode enabled")
            self.predictor = MockPredictor(self.config.model.class_names)
            self._demo = True
            return True
        ok = self.loader.load()
        if not ok:
            logger.warning("Model unavailable; enabling demo mode")
            self.predictor = MockPredictor(self.config.model.class_names)
            self._demo = True
            return True
        self._demo = False
        return True
    def run(self) -> None:
        if not self._load_model():
            logger.warning("Continuing without model (predictions disabled)")

        if not self.camera.open():
            raise RuntimeError("Camera unavailable")

        self.speech.start()
        window_name = "ASL Translator - Top Tier"
        prev_time = time.time()
        frame_count = 0

        try:
            while True:
                ret, frame = self.camera.read()
                if not ret or frame is None:
                    logger.warning("Empty frame received")
                    break

                if self.config.camera.flip_horizontal:
                    frame = cv2.flip(frame, 1)

                box = None
                if self.hand_detector is not None and self.hand_detector.available:
                    box = self.hand_detector.detect_roi(frame, self.config.roi.box_size)
                if box is None:
                    box = compute_roi_box(
                        frame.shape,
                        self.config.roi.box_size,
                        self.config.roi.x_ratio,
                        self.config.roi.y_ratio,
                    )

                x1, y1, x2, y2 = box
                roi = frame[y1:y2, x1:x2]
                overlay.draw_roi(frame, box)

                prediction_label = ""
                confidence = 0.0
                if roi.size > 0:
                    try:
                        tensor = prepare_tensor(
                            roi,
                            target_size=self.config.preprocessing.target_size,
                            normalize_pixels=self.config.preprocessing.normalize
                            and not self.loader.has_rescaling_layer(),
                        )
                        raw_label, raw_conf, _ = self.predictor.predict(tensor)
                        stabilized = self.smoother.update(raw_label)
                        confidence = raw_conf if stabilized == raw_label else 0.0

                        prediction_label = stabilized
                        ui_text = f"ASL Sign: {stabilized} ({confidence:.1f}%)"
                        overlay.draw_prediction(frame, ui_text, (x1, y1 - 12))
                        overlay.draw_confidence_bar(frame, confidence, (x1, y2 + 8))

                        if (
                            stabilized != self._last_prediction
                            and self.gate.passes(confidence)
                            and stabilized not in ("nothing", "del", "space")
                            and self.smoother.is_stable(stabilized)
                        ):
                            self.speech.say(stabilized)
                            self.builder.add_letter(stabilized)
                            self._last_prediction = stabilized
                    except Exception as exc:
                        logger.exception("Inference error: %s", exc)
                # FPS
                frame_count += 1
                now = time.time()
                if now - prev_time >= 1.0:
                    self._fps = frame_count / (now - prev_time)
                    frame_count = 0
                    prev_time = now
                overlay.draw_fps(frame, self._fps)

                # Text panel
                overlay.draw_text_panel(frame, self.builder.sentence(), self.builder.current_word())

                cv2.imshow(window_name, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("r"):
                    self.builder.reset()
                    self.smoother.reset()
                    self._last_prediction = ""
                if key == ord("s"):
                    self.speech.say(self.builder.sentence())

        finally:
            self.camera.release()
            if self.hand_detector is not None:
                self.hand_detector.close()
            self.speech.stop()
            cv2.destroyAllWindows()
            logger.info("Pipeline shut down")