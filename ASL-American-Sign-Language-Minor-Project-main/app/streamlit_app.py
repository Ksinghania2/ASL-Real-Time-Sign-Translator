"""Streamlit demo for ASL recognition."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import streamlit as st
import numpy as np
from PIL import Image

from asl_translator.config import ASLConfig
from asl_translator.inference import ModelLoader, Predictor, MockPredictor
from asl_translator.preprocessing.roi import prepare_tensor

st.set_page_config(page_title="ASL Translator", layout="centered")
st.title("Real-Time ASL Translator (Demo)")

uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
demo = st.checkbox("Demo mode (no model)", value=True)

cfg = ASLConfig()
loader = ModelLoader(cfg.model.path)
if demo or not loader.load():
    predictor = MockPredictor(cfg.model.class_names)
    st.info("Running in demo mode")
else:
    predictor = Predictor(loader, cfg.model.class_names)

if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Input", use_column_width=True)
    import cv2
    arr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    tensor = prepare_tensor(arr, target_size=cfg.preprocessing.target_size,
                            normalize_pixels=cfg.preprocessing.normalize and not loader.has_rescaling_layer())
    label, conf, _ = predictor.predict(tensor)
    st.metric("Predicted Sign", label, f"{conf:.1f}%")