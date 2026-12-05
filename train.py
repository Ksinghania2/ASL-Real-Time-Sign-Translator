"""
Train an ASL landmark classifier and export it to ONNX.

Usage:
    python train.py --data data/processed --models models/

The script expects processed data saved by collect_data.py as .npz files
containing arrays "landmarks" (N, 63) and "labels" (N,).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, accuracy_score

from config import ASL_CLASSES, CLASS_MAP_PATH, MODEL_PATH, PROCESSED_DATA_PATH
from utils import save_class_map


def load_processed_data(data_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    X_list: list[np.ndarray] = []
    y_list: list[str] = []

    for npz_file in sorted(data_dir.glob("*.npz")):
        data = np.load(npz_file)
        X_list.append(data["landmarks"])
        y_list.extend(data["labels"].tolist())

    if not X_list:
        raise FileNotFoundError(f"No .npz files found in {data_dir}")

    X = np.vstack(X_list).astype(np.float32)
    y = np.array(y_list)
    return X, y


def train_and_export(
    data_dir: Path = PROCESSED_DATA_PATH,
    model_dir: Path = MODEL_PATH.parent,
) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)

    print("[*] Loading processed data...")
    X, y = load_processed_data(data_dir)
    print(f"    Loaded {X.shape[0]} samples, {X.shape[1]} features, {len(np.unique(y))} classes")

    # Encode labels
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    # Train / validation split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )

    # Pipeline: StandardScaler + LinearSVC (fast, works well on landmarks)
    print("[*] Training model...")
    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", LinearSVC(C=1.0, max_iter=5000)),
    ])
    clf.fit(X_train, y_train)

    # Evaluate
    y_pred = clf.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    print(f"    Validation accuracy: {acc:.4f}")
    print(classification_report(y_val, y_pred, target_names=le.classes_))

    # Save sklearn pipeline + label encoder
    pipeline_path = model_dir / "asl_pipeline.pkl"
    joblib.dump({"clf": clf, "le": le}, pipeline_path)
    print(f"    Saved pipeline to {pipeline_path}")

    # Save class map
    class_names = [str(c) for c in le.classes_]
    save_class_map(CLASS_MAP_PATH, class_names)
    print(f"    Saved class map to {CLASS_MAP_PATH}")

    # Export to ONNX using the pipeline's predict_proba / decision_function
    # We wrap the sklearn model in a small ONNX-compatible inference script
    # For maximum speed and zero dependencies at inference, we export a
    # simple ONNX model that mirrors the pipeline.
    export_onnx(clf, le, model_dir / "asl_model.onnx")


def export_onnx(clf, le: LabelEncoder, onnx_path: Path) -> None:
    """
    Export a minimal ONNX model that applies StandardScaler + LinearSVC.
    This keeps inference dependency-free (only onnxruntime + numpy).
    """
    try:
        from skl2onnx import convert_sklearn
        from skl2onnx.common.data_types import FloatTensorType
    except ImportError:
        print("[!] skl2onnx not installed. Install with: pip install skl2onnx")
        print("[!] Falling back to pickle-only mode. Inference will use classifier.py's sklearn loader.")
        return

    initial_type = [("float_input", FloatTensorType([None, 63]))]
    onnx_model = convert_sklearn(
        clf,
        initial_types=initial_type,
        options={id(clf.named_steps["svc"]): {"raw_scores": True}},
    )

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    with open(onnx_path, "wb") as f:
        f.write(onnx_model.SerializeToString())
    print(f"    Saved ONNX model to {onnx_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ASL landmark classifier")
    parser.add_argument("--data", type=Path, default=PROCESSED_DATA_PATH,
                        help="Directory containing processed .npz files")
    parser.add_argument("--models", type=Path, default=MODEL_PATH.parent,
                        help="Directory to save trained models")
    args = parser.parse_args()

    train_and_export(args.data, args.models)