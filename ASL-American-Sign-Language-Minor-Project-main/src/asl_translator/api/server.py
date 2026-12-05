"""FastAPI inference service for ASL recognition."""

from __future__ import annotations

import io
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from asl_translator.config import ASLConfig
from asl_translator.inference import ModelLoader, Predictor, MockPredictor
from asl_translator.logging_config import setup_logging, get_logger
from asl_translator.preprocessing.roi import prepare_tensor

logger = get_logger(__name__)

app = FastAPI(title="ASL Translator API", version="1.0.0")

_config = ASLConfig()
_loader = ModelLoader(_config.model.path)
_predictor = None
_demo = False


@app.on_event("startup")
def startup() -> None:
    global _predictor, _demo
    setup_logging(_config.log_level)
    if _loader.load():
        _predictor = Predictor(_loader, _config.model.class_names)
        _demo = False
    else:
        _predictor = MockPredictor(_config.model.class_names)
        _demo = True
    logger.info("API started (demo=%s)", _demo)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "demo": _demo, "model_loaded": not _demo}


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> JSONResponse:
    if _predictor is None:
        raise HTTPException(status_code=503, detail="Model not ready")
    try:
        import cv2
        import numpy as np

        data = await file.read()
        arr = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image")
        tensor = prepare_tensor(img, target_size=_config.preprocessing.target_size,
                                normalize_pixels=_config.preprocessing.normalize and not _loader.has_rescaling_layer())
        label, conf, _ = _predictor.predict(tensor)
        return JSONResponse({"label": label, "confidence": conf, "demo": _demo})
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Prediction failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))