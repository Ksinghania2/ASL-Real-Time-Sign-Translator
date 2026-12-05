# Architecture

## Overview
The ASL Translator is organized into focused modules:

- `capture/` – camera abstraction
- `preprocessing/` – ROI extraction and tensor preparation
- `vision/` – optional MediaPipe hand detection
- `inference/` – model loading and prediction
- `smoothing/` – temporal majority-vote stabilization
- `text/` – sentence/word builder
- `speech/` – multiprocess TTS
- `ui/` – OpenCV overlay rendering
- `training/` – data loading, augmentation, model building, training
- `evaluation/` – metrics and reports

## Data flow
Camera frame -> hand/ROI detection -> preprocessing -> CNN inference -> temporal smoothing -> sentence builder -> TTS + UI.