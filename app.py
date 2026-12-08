"""Serve Model D masks without exposing the ONNX weights."""
import base64
from io import BytesIO
import os
from pathlib import Path

import cv2
from flask import Flask, jsonify, request, send_from_directory
import numpy as np
import onnxruntime as ort
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
HEIGHT, WIDTH = 128, 800
THRESHOLD = 0.50
COLORS = np.array([[255, 121, 107], [255, 210, 85], [63, 229, 178], [124, 168, 255]])
FLIPS = ((), (3,), (2,), (2, 3))

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 10_100_000

options = ort.SessionOptions()
options.intra_op_num_threads = 1
options.inter_op_num_threads = 1
options.enable_cpu_mem_arena = False
options.enable_mem_pattern = False
model_path = os.environ.get("MODEL_PATH", str(ROOT / "model.onnx"))
session = ort.InferenceSession(model_path, options, providers=["CPUExecutionProvider"])


@app.get("/")
def index():
    return send_from_directory(ROOT, "index.html")


@app.get("/<any(style.css,app.js):asset>")
def static_asset(asset):
    return send_from_directory(ROOT, asset)


@app.get("/health")
def health():
    return {"status": "ready", "model": "Model D"}


@app.errorhandler(413)
def too_large(_error):
    return {"error": "Choose an image up to 10 MB."}, 413


@app.post("/predict")
def predict():
    upload = request.files.get("image")
    if upload is None:
        return {"error": "Choose an image to analyze."}, 400
    if len(upload.read(10_000_001)) > 10_000_000:
        return too_large(None)
    upload.seek(0)
    try:
        with Image.open(upload.stream, formats=["JPEG", "PNG", "WEBP"]) as image:
            if image.width * image.height > 12_000_000:
                return {"error": "Choose an image with up to 12 megapixels."}, 400
            rgb = np.asarray(image.convert("RGB"))
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        return {"error": "Choose a readable JPEG, PNG or WebP image."}, 400

    resized = cv2.resize(rgb, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
    tensor = resized.transpose(2, 0, 1)[None].astype(np.float32) / 255
    probabilities = np.zeros((1, 4, HEIGHT, WIDTH), dtype=np.float32)
    for axes in FLIPS:
        view = np.ascontiguousarray(np.flip(tensor, axis=axes))
        (logits,) = session.run(["logits"], {"image": view})
        scores = 1 / (1 + np.exp(-np.clip(logits, -80, 80)))
        probabilities += np.flip(scores, axis=axes) / len(FLIPS)

    scores = probabilities[0]
    detected = scores > THRESHOLD
    visible = detected.any(axis=0)
    overlay = np.zeros((HEIGHT, WIDTH, 4), dtype=np.uint8)
    overlay[visible, :3] = COLORS[scores.argmax(axis=0)[visible]]
    overlay[visible, 3] = 160
    png = BytesIO()
    Image.fromarray(overlay).save(png, format="PNG")
    response = jsonify(
        mask=base64.b64encode(png.getvalue()).decode("ascii"),
        counts=detected.sum(axis=(1, 2)).tolist(),
    )
    response.headers["Cache-Control"] = "no-store"
    return response
