"""
Configuration for the American Sign Language recognition project.

All constants are centralized here so the project is easy to tune and deploy.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "asl_model.onnx"
CLASS_MAP_PATH = MODEL_DIR / "class_map.json"
RAW_DATA_PATH = DATA_DIR / "raw"
PROCESSED_DATA_PATH = DATA_DIR / "processed"

# Create directories at import time
for _p in (DATA_DIR, MODEL_DIR, RAW_DATA_PATH, PROCESSED_DATA_PATH):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# MediaPipe / detection settings
# ---------------------------------------------------------------------------
MAX_NUM_HANDS = 1
MIN_DETECTION_CONFIDENCE = 0.7
MIN_TRACKING_CONFIDENCE = 0.5
MODEL_COMPLEXITY = 0  # 0 = lightweight, 1 = full (use 0 for max speed)

# ---------------------------------------------------------------------------
# Inference settings
# ---------------------------------------------------------------------------
CONFIDENCE_THRESHOLD = 0.65
SMOOTHING_WINDOW = 5  # frames for temporal smoothing of predictions
INPUT_DIM = 63  # 21 landmarks * (x, y, z)

# ---------------------------------------------------------------------------
# Camera / display
# ---------------------------------------------------------------------------
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
FPS_TARGET = 30
WINDOW_NAME = "ASL Recognition"
FLIP_FRAME = True  # mirror view for natural interaction

# ---------------------------------------------------------------------------
# ASL alphabet (A-Z, space, delete, nothing)
# ---------------------------------------------------------------------------
ASL_CLASSES = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
    "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
    "space", "delete", "nothing",
]
NUM_CLASSES = len(ASL_CLASSES)