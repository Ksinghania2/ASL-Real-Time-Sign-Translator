"""
Real-time ASL data collection tool.

Press A-Z or SPACE to record a class. Use '-' for delete and '0' for nothing.
Press ENTER to consolidate samples, BACKSPACE to stop recording, or ESC to quit.
Collected landmarks are saved to data/raw/<class>/ and later consolidated into
data/processed/ for training.
"""
from __future__ import annotations

import cv2
import numpy as np
from pathlib import Path

from config import ASL_CLASSES, CAMERA_INDEX, FLIP_FRAME, FRAME_HEIGHT, FRAME_WIDTH, RAW_DATA_PATH
from detector import HandDetector
from utils import FPSCounter, draw_landmarks, draw_ui, normalize_landmarks


def main() -> None:
    detector = HandDetector()
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    current_class: str | None = None
    fps = FPSCounter()

    print("=" * 60)
    print("ASL Data Collection Tool")
    print("=" * 60)
    print("Press A-Z or SPACE to record samples; '-' = DELETE, '0' = NOTHING.")
    print("Press BACKSPACE to stop recording the selected class.")
    print("Press ENTER to consolidate raw data into processed/.")
    print("Press ESC to quit.")
    print("=" * 60)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if FLIP_FRAME:
            frame = cv2.flip(frame, 1)

        landmarks = detector.detect(frame)
        if landmarks is not None:
            frame = draw_landmarks(frame, landmarks)

        fps_val = fps.tick()
        frame = draw_ui(
            frame,
            prediction=current_class or "—",
            confidence=1.0 if current_class else 0.0,
            fps=fps_val,
            recording=current_class is not None,
        )

        cv2.imshow("ASL Data Collection", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == 27:  # ESC
            break
        elif key == 13:  # Enter
            _consolidate_raw_data()
        elif key == 8:  # Backspace
            current_class = None
        elif key == 32:  # Space class
            selected = "space"
            current_class = selected
            print(f"[*] Recording class: {current_class}")
        elif key in (ord("-"), ord("0")):
            selected = "delete" if key == ord("-") else "nothing"
            current_class = selected
            print(f"[*] Recording class: {current_class}")
        else:
            selected = chr(key).upper()
            if selected in ASL_CLASSES:
                current_class = selected
                print(f"[*] Recording class: {current_class}")

        # If recording, save the normalized landmark sample
        if current_class is not None and landmarks is not None:
            normalized = normalize_landmarks(landmarks)
            class_dir = RAW_DATA_PATH / current_class
            class_dir.mkdir(parents=True, exist_ok=True)
            existing = len(list(class_dir.glob("*.npy")))
            np.save(class_dir / f"{existing:05d}.npy", normalized)

    cap.release()
    cv2.destroyAllWindows()
    detector.close()

    # Print summary
    print("\nCollection summary:")
    for c in ASL_CLASSES:
        class_dir = RAW_DATA_PATH / c
        n = len(list(class_dir.glob("*.npy"))) if class_dir.exists() else 0
        print(f"  {c}: {n} samples")


def _consolidate_raw_data() -> None:
    """Combine per-class .npy files into a single .npz for training."""
    from config import PROCESSED_DATA_PATH

    PROCESSED_DATA_PATH.mkdir(parents=True, exist_ok=True)

    X_list: list[np.ndarray] = []
    y_list: list[str] = []

    for class_dir in sorted(RAW_DATA_PATH.iterdir()):
        if not class_dir.is_dir():
            continue
        class_name = class_dir.name
        for npy_file in sorted(class_dir.glob("*.npy")):
            X_list.append(np.load(npy_file))
            y_list.append(class_name)

    if not X_list:
        print("[!] No raw data found to consolidate.")
        return

    X = np.vstack(X_list).astype(np.float32)
    y = np.array(y_list)
    out_path = PROCESSED_DATA_PATH / "asl_dataset.npz"
    np.savez(out_path, landmarks=X, labels=y)
    print(f"[*] Saved consolidated dataset to {out_path} ({X.shape[0]} samples)")


if __name__ == "__main__":
    main()