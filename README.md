# ASL Recognition — Real-Time, Zero-Latency, Deploy-Ready

A production-grade American Sign Language recognition system that runs
entirely on your CPU with **zero network latency**. Built with MediaPipe
for hand tracking and ONNX Runtime for blazing-fast inference.

## Features

| Feature | Description |
|---------|-------------|
| ⚡ **Zero latency** | All inference runs locally — no API calls, no cloud round-trips |
| 🚀 **Fast** | ~30+ FPS on CPU using lightweight MediaPipe + ONNX Runtime |
| 📹 **Real-time webcam** | Live video feed with hand landmarks and prediction HUD |
| 🎯 **29 classes** | A–Z alphabet + space, delete, nothing |
| 🧠 **Temporal smoothing** | Prediction buffering eliminates jittery output |
| 📦 **Deploy-ready** | Dockerfile, requirements.txt, PyInstaller support |
| 🛠️ **Data collection** | Built-in tool to record your own training samples |
| 🎓 **Training pipeline** | Train + export to ONNX with one command |

## Project Structure

```
asl-recognition/
├── app.py              # Real-time recognition (run this)
├── collect_data.py     # Data collection tool
├── train.py            # Train + export ONNX model
├── detector.py         # MediaPipe hand landmark detector
├── classifier.py       # ONNX Runtime inference wrapper
├── utils.py            # FPS counter, smoothing, drawing helpers
├── config.py           # Centralized configuration
├── requirements.txt    # Python dependencies
├── Dockerfile          # Container deployment
├── .gitignore
└── README.md
```

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Collect training data

```bash
python collect_data.py
```

- Press a letter key (`A`–`Z`) or `SPACE` to start recording samples for that class
- Press `C` to clear the current class
- Press `S` to consolidate all raw data into a single training file
- Press `ESC` to exit

Your samples are saved under `data/raw/<class>/`.

### 3. Train the model

```bash
python train.py
```

This trains a fast linear SVM on your landmarks, exports:
- `models/asl_model.onnx` — ONNX model for zero-dependency inference
- `models/class_map.json` — class index → label mapping

### 4. Run real-time recognition

```bash
python app.py
```

- Look at your webcam — the HUD shows the detected sign, confidence, and FPS
- Press `ESC` to quit
- Press `R` to reset the prediction smoother

## Deployment

### Docker

```bash
docker build -t asl-recognition .
docker run --rm -it --device=/dev/video0:/dev/video0 asl-recognition
```

### Standalone executable (PyInstaller)

```bash
pip install pyinstaller
pyinstaller --onefile --windowed app.py
```

## Controls

| Key | Action |
|-----|--------|
| `ESC` | Quit the application |
| `R` | Reset prediction smoother (app.py) |
| `A`-`Z`, `SPACE` | Select class to record (collect_data.py) |
| `C` | Clear class selection (collect_data.py) |
| `S` | Consolidate data for training (collect_data.py) |

## Performance Tips

- Use `MODEL_COMPLEXITY = 0` in `config.py` for the fastest MediaPipe model
- Lower `FRAME_WIDTH` / `FRAME_HEIGHT` if you need more headroom
- The `LinearSVC` classifier is intentionally lightweight — no GPU required

## License

MIT