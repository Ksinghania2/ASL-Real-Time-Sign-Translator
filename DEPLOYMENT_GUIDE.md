# Deployment Guide for ASL Recognition Project

## Overview
This guide covers deploying the American Sign Language recognition system as:
1. A standalone Windows executable (.exe)
2. A Docker container
3. Direct Python execution

## Prerequisites
- Windows 10/11 or Linux/macOS
- Webcam/camera connected
- ~500MB disk space

---

## METHOD 1: Standalone Executable (PyInstaller)

### Quick Build
```powershell
# From the project root
.\deploy.bat
# OR manually:
pyinstaller --onefile --windowed app.py
```

### Output
- `dist/app.exe` — The standalone ASL recognition application
- `build/` — Build artifacts (can be deleted)
- `app.spec` — PyInstaller configuration file

### First Run
The first run may take a moment as PyInstaller extracts dependencies. Subsequent runs are fast.

### Controls (in the exe)
| Key | Action |
|-----|--------|
| `ESC` | Quit |
| `R` | Reset prediction smoother |

### Notes
- The first executable build may take 2-5 minutes
- Requires camera permissions on first run
- All inference is local — no internet required after download

---

## METHOD 2: Docker Container

### Build the Image
```bash
docker build -t asl-recognition .
```

### Run with Camera Access
```bash
docker run --rm -it \
  --device=/dev/video0:/dev/video0 \
  --group-add=$(getent group video | cut -d: -f3 | cut -d, -f1) \
  asl-recognition
```

### On Windows (Docker Desktop)
```bash
docker build -t asl-recognition .
docker run --rm -it ^
  --device-access="/dev/video0" ^
  asl-recognition
```

### Dockerfile Details
The Dockerfile uses:
- `python:3.11-slim` — minimal base image
- System dependencies for OpenCV + camera support
- All Python deps from `requirements.txt`
- Runs `python app.py` on container start

### Docker Compose (optional)
```yaml
version: '3.8'
services:
  asl-recognition:
    build: .
    volumes:
      - /dev/video0:/dev/video0
    environment:
      - DISPLAY=$DISPLAY
    environment:
      - QT_X11_NO_MIT_SCREENSAVER=1
```

---

## METHOD 3: Direct Python Execution

### Run the Application
```bash
python app.py
```

### Requirements
```bash
pip install -r requirements.txt
```

### What Happens on First Run
1. App checks for `models/asl_model.onnx` and `models/class_map.json`
2. If not found, it informs you and exits (needs training first)
3. If found, real-time recognition starts immediately

### Training Pipeline (if needed)
```bash
# 1. Collect data
python collect_data.py

# 2. Train model
python train.py

# 3. Run recognition
python app.py
```

### Development Workflow
```
┌─────────────┐    Collect data    ┌──────────────────┐
│  python app │ ─────────────────▶ │ data/raw/<class>/│
│  (no model)  │ ◄───────────────── │ (collect samples)│
└─────────────┐                    └──────────────────┘
              │ Training
              ▼
┌────────────────────┐
│  python train.py   │  → Creates models/asl_model.onnx
└────────────────────┘
              │
              ▼
┌────────────────────┐
│  python app.py     │  → Real-time recognition
└────────────────────┘
```

---

## METHOD 4: Development / Hacking

### Adding New ASL Classes
1. Add the class name to `config.py` in the `ASL_CLASSES` list
2. Retrain with new data or fine-tune the model
3. Retrain: `python train.py`

### Tuning Performance
Edit `config.py`:
- `MODEL_COMPLEXITY` = 0 (fastest) or 1 (more accurate)
- `CONFIDENCE_THRESHOLD` = 0.5 to 0.8 (default 0.65)
- `SMOOTHING_WINDOW` = 3 (less smoothing) to 15 (more smoothing)
- `FRAME_WIDTH` / `FRAME_HEIGHT` — lower = faster

### Adding Custom Models
Replace `models/asl_model.onnx` with your own ONNX model that:
- Takes input shape `(None, 63)` — 63 float32 features
- Outputs logits for `NUM_CLASSES` classes (29 classes in config)

The `classifier.py` loads any ONNX model matching these specs.

---

## Troubleshooting

### Issue: "No webcam detected"
- Ensure camera is connected and not in use by other apps
- In Docker: add `--device=/dev/video0:/dev/video0`
- Check `CAMERA_INDEX` in `config.py` (default 0)

### Issue: "Model not found"
- Run training: `python train.py`
- Or collect data first: `python collect_data.py` then `python train.py`

### Issue: Low FPS (< 10 FPS)
- Lower `FRAME_WIDTH` and `FRAME_HEIGHT` in `config.py`
- Set `MODEL_COMPLEXITY = 0` in `config.py`
- Reduce `SMOOTHING_WINDOW` in `config.py`

### Issue: Predictions jitter/shake
- Increase `SMOOTHING_WINDOW` in `config.py` (default 5)
- Ensure good lighting on hand
- Keep hand within camera frame

### Issue: EXE won't start
- Make sure all deps are installed: `pip install -r requirements.txt`
- Try running from command line to see error output
- Rebuild: `pyinstaller --onefile --windowed app.py`

---

## Performance Benchmarks (Typical)

| Configuration | Expected FPS |
|--------------|-------------|
| Default (config.py) | 25-35 FPS |
| Low resolution (480p) | 40-50 FPS |
| Model complexity 0 | Max speed |
| Model complexity 1 | ~60% slower, slightly more accurate |

All inference runs on CPU — no GPU required, no network latency.

---

## License
MIT License — free for personal, educational, and commercial use.