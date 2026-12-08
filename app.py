"""Serve the calibrated four-model ensemble without exposing weights."""
import base64
from io import BytesIO
from subprocess import SubprocessError
from threading import Lock
from pathlib import Path

import cv2
from flask import Flask, jsonify, request, send_from_directory
import numpy as np
from PIL import Image, UnidentifiedImageError

from inference import apply_filters, combine, preprocess

ROOT = Path(__file__).resolve().parent
COLORS = np.array([[255, 121, 107], [255, 210, 85], [63, 229, 178], [124, 168, 255]])

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 10_100_000
inference_lock = Lock()

@app.get("/")
def index():
    return send_from_directory(ROOT, "index.html")


@app.get("/<any(style.css,app.js):asset>")
def static_asset(asset):
    return send_from_directory(ROOT, asset)


@app.get("/health")
def health():
    if not all((ROOT / f"{key}.onnx").is_file() for key in "ABCD"):
        return {"status": "missing model"}, 503
    return {"status": "ready", "model": "four-model ensemble"}


@app.errorhandler(413)
def too_large(_error):
    return {"error": "Choose an image up to 10 MB."}, 413


@app.post("/predict")
def predict():
    if not inference_lock.acquire(blocking=False):
        return {"error": "Another image is being analyzed. Please try again shortly."}, 503
    try:
        return analyze_upload()
    finally:
        inference_lock.release()


def analyze_upload():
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

    height, width = rgb.shape[:2]
    tensor = preprocess(rgb)
    del rgb
    try:
        scores = combine(tensor)
    except SubprocessError:
        app.logger.exception("Ensemble inference failed")
        return {"error": "Analysis could not complete. Please try again."}, 503

    detected = apply_filters(scores)
    visible = detected.any(axis=0)
    most_confident = np.where(detected, scores, -np.inf).argmax(axis=0)
    overlay = np.zeros((*visible.shape, 4), dtype=np.uint8)
    overlay[visible, :3] = COLORS[most_confident[visible]]
    overlay[visible, 3] = 160
    overlay = cv2.resize(overlay, (width, height), interpolation=cv2.INTER_NEAREST)
    png = BytesIO()
    Image.fromarray(overlay).save(png, format="PNG")
    response = jsonify(
        mask=base64.b64encode(png.getvalue()).decode("ascii"),
        counts=[int(cv2.resize(mask.astype(np.uint8), (width, height),
                               interpolation=cv2.INTER_NEAREST).sum()) for mask in detected],
    )
    response.headers["Cache-Control"] = "no-store"
    return response
