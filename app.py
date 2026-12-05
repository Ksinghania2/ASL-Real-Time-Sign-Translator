"""
Real-time ASL recognition application.

Zero-latency, local-only inference using MediaPipe + ONNX Runtime.
Run with:  python app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

# Ensure package imports work when run as a script
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    CAMERA_INDEX,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    FLIP_FRAME,
    WINDOW_NAME,
)
from classifier import ASLClassifier
from detector import HandDetector
from utils import (
    FPSCounter,
    PredictionSmoother,
    draw_landmarks,
    draw_ui,
    normalize_landmarks,
)


def main() -> None:
    print("=" * 60)
    print("ASL Real-Time Recognition")
    print("=" * 60)

    # Initialize detector
    detector = HandDetector()

    # Initialize classifier
    classifier = ASLClassifier()
    if not classifier.load():
        print("[!] No trained model found at models/asl_model.onnx")
        print("[!] Run 'python train.py' after collecting data to create one.")
        print("[!] Continuing in detection-only mode (no classification).")
    else:
        print(f"[*] Model loaded: {len(classifier.class_names)} classes")

    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    smoother = PredictionSmoother()
    fps = FPSCounter()
    last_prediction: str | None = None
    last_confidence: float = 0.0

    print("[*] Starting camera. Press ESC to quit, 'r' to reset smoother.\n")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if FLIP_FRAME:
                frame = cv2.flip(frame, 1)

            # Detect hand
            landmarks = detector.detect(frame)

            if landmarks is not None:
                # Draw landmarks
                frame = draw_landmarks(frame, landmarks)

                # Classify
                normalized = normalize_landmarks(landmarks)
                pred_name, pred_conf = classifier.predict(normalized)

                if pred_name is not None:
                    smoother.push(classifier.class_names.index(pred_name))
                    smoothed_idx = smoother.get()
                    if smoothed_idx is not None:
                        last_prediction = classifier.class_names[smoothed_idx]
                        last_confidence = pred_conf if pred_conf is not None else 0.0
                else:
                    last_prediction = None
                    last_confidence = 0.0
            else:
                last_prediction = None
                last_confidence = 0.0

            fps_val = fps.tick()
            frame = draw_ui(
                frame,
                prediction=last_prediction or "—",
                confidence=last_confidence,
                fps=fps_val,
            )

            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF

            if key == 27:  # ESC
                break
            elif key == ord("r"):
                smoother.reset()
                last_prediction = None
                last_confidence = 0.0
    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.close()
        print("\n[*] Shutting down...")


if __name__ == "__main__":
    main()