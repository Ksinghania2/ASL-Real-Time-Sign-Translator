# Real-Time American Sign Language (ASL) Translation Engine

A production-grade, real-time ASL recognition and translation system. It captures webcam video, detects the signing hand, classifies ASL letters with a convolutional neural network, stabilizes predictions over time, builds words/sentences, speaks them aloud, and provides an interactive on-screen UI.

## Highlights
- Modular, typed, and testable architecture
- Optional MediaPipe hand tracking for adaptive ROI
- Temporal majority-vote smoothing + confidence gating
- Sentence builder with backspace/space handling
- Multiprocess text-to-speech (no UI lag)
- Training & evaluation pipelines with augmentation
- CLI, YAML config, logging, docs, tests, CI-ready packaging

## Quick Start
```bash
pip install -r requirements.txt
python -m asl_translator --config configs/default.yaml
```
Keys: `q` quit, `r` reset, `s` speak sentence.

## Project Layout
```
src/asl_translator/   # package
configs/              # YAML configs
tests/                # pytest suite
docs/                 # architecture & usage
```

## Training
```bash
python -m asl_translator.training.train --data-dir data/raw --output models/asl_image_model.keras
```

## Evaluation
```bash
python -m asl_translator.evaluation.metrics --model models/asl_image_model.keras --data-dir data/raw
```

## Development
```bash
pip install -e ".[dev]"
pytest -q
```

## License
MIT