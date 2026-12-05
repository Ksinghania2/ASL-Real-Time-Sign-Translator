"""Configuration management for the ASL translator."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class CameraConfig:
    device_index: int = 0
    width: int = 640
    height: int = 480
    flip_horizontal: bool = True


@dataclass
class ROIConfig:
    box_size: int = 260
    x_ratio: float = 0.55
    y_ratio: float = 0.15


@dataclass
class PreprocessingConfig:
    target_size: int = 64
    normalize: bool = True


@dataclass
class SmoothingConfig:
    history_window_size: int = 15
    confidence_threshold: float = 92.0
    min_stable_frames: int = 8


@dataclass
class SpeechConfig:
    rate: int = 180
    volume: float = 1.0
    enabled: bool = True


@dataclass
class ModelConfig:
    path: str = "models/asl_image_model.keras"
    class_names: List[str] = field(
        default_factory=lambda: [
            "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
            "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
            "del", "nothing", "space",
        ]
    )
    use_mediapipe: bool = True


@dataclass
class TrainingConfig:
    data_dir: str = "data/raw"
    output_dir: str = "models"
    image_size: int = 64
    batch_size: int = 32
    epochs: int = 30
    learning_rate: float = 1e-3
    validation_split: float = 0.2
    augmentation: bool = True
    early_stopping_patience: int = 5


@dataclass
class ASLConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    roi: ROIConfig = field(default_factory=ROIConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    smoothing: SmoothingConfig = field(default_factory=SmoothingConfig)
    speech: SpeechConfig = field(default_factory=SpeechConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    log_level: str = "INFO"

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ASLConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw: Dict[str, Any] = yaml.safe_load(f) or {}
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "ASLConfig":
        def _build(name, dataclass_type, section):
            if section in raw and isinstance(raw[section], dict):
                return dataclass_type(**{k: v for k, v in raw[section].items()
                                         if k in dataclass_type.__dataclass_fields__})
            return dataclass_type()

        return cls(
            camera=_build("camera", CameraConfig, "camera"),
            roi=_build("roi", ROIConfig, "roi"),
            preprocessing=_build("preprocessing", PreprocessingConfig, "preprocessing"),
            smoothing=_build("smoothing", SmoothingConfig, "smoothing"),
            speech=_build("speech", SpeechConfig, "speech"),
            model=_build("model", ModelConfig, "model"),
            training=_build("training", TrainingConfig, "training"),
            log_level=raw.get("log_level", "INFO"),
        )

    def to_dict(self) -> Dict[str, Any]:
        from dataclasses import asdict
        return asdict(self)