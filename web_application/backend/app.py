"""SteelGuard UI and calibrated server-side segmentation."""
import base64
from io import BytesIO
from pathlib import Path
from struct import error as StructError
from subprocess import SubprocessError
from threading import Lock
from time import perf_counter

import cv2
from flask import Flask, jsonify, request, send_from_directory
import numpy as np
from PIL import Image, UnidentifiedImageError

from inference import SETTINGS, apply_filters, combine, preprocess

ROOT = Path(__file__).resolve().parent
MAX_FILE = 10_000_000
MAX_PIXELS = 12_000_000
app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE + 100_000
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


@app.get("/configuration")
def configuration():
    return {"settings": SETTINGS, "mode": "Full ensemble", "views": 4}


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
    started = perf_counter()
    upload = request.files.get("image")
    if upload is None:
        return {"error": "Choose an image to analyze."}, 400
    upload.stream.seek(0, 2)
    if upload.stream.tell() > MAX_FILE:
        return too_large(None)
    upload.stream.seek(0)
    try:
        with Image.open(upload.stream, formats=["JPEG", "PNG", "WEBP"]) as image:
            width, height = image.size
            if width * height > MAX_PIXELS:
                return {"error": "Choose an image with up to 12 megapixels."}, 400
            tensor = preprocess(np.asarray(image.convert("RGB")))
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        return {"error": "Choose a readable JPEG, PNG or WebP image."}, 400
    processed = perf_counter()
    try:
        scores, timing = combine(tensor)
    except (SubprocessError, ValueError, StructError):
        app.logger.exception("Ensemble inference failed")
        return {"error": "Analysis could not complete. Please try again."}, 503
    inferred = perf_counter()

    masks = apply_filters(scores)
    counts, affected = mask_statistics(masks, width, height)
    # Use independent bits so overlapping classes remain available to the UI.
    packed = np.bitwise_or.reduce(masks.astype(np.uint8) << np.arange(4, dtype=np.uint8)[:, None, None])
    data = BytesIO()
    Image.fromarray(packed).save(data, format="PNG")
    mask_bits = base64.b64encode(data.getvalue()).decode("ascii")
    # Keep the existing prediction contract available to callers using the original UI.
    legacy_mask = None
    if request.form.get("format") != "mask-bits":
        colors = np.array([[255, 121, 107], [255, 210, 85], [63, 229, 178], [124, 168, 255]], dtype=np.uint8)
        visible = masks.any(axis=0)
        strongest = np.where(masks, scores, -np.inf).argmax(axis=0)
        legacy = np.zeros((*visible.shape, 4), dtype=np.uint8)
        legacy[visible, :3] = colors[strongest[visible]]
        legacy[visible, 3] = 160
        image_data = BytesIO()
        Image.fromarray(cv2.resize(legacy, (width, height), interpolation=cv2.INTER_NEAREST)).save(image_data, format="PNG")
        legacy_mask = base64.b64encode(image_data.getvalue()).decode("ascii")
    finished = perf_counter()
    timing.update(
        preprocessing_ms=(processed - started) * 1000,
        inference_ms=(inferred - processed) * 1000,
        postprocessing_ms=(finished - inferred) * 1000,
        total_ms=(finished - started) * 1000,
    )
    response = jsonify(
        mask=legacy_mask, mask_bits=mask_bits, counts=counts, affected=affected,
        width=width, height=height, mode="Full ensemble", views=4, timing=timing,
    )
    response.headers["Cache-Control"] = "no-store"
    return response


def mask_statistics(masks, width, height):
    union = masks.any(axis=0)
    source_height, source_width = union.shape
    if (source_height, source_width) == (height, width):
        return masks.sum(axis=(1, 2)).tolist(), int(union.sum())
    # INTER_NEAREST maps floor(dst * src / dst_size). Reuse the replication
    # weights for every class and the union without allocating enlarged masks.
    rows = np.bincount(np.arange(height) * source_height // height, minlength=source_height)
    cols = np.bincount(np.arange(width) * source_width // width, minlength=source_width)
    return [int(rows @ mask @ cols) for mask in masks], int(rows @ union @ cols)
