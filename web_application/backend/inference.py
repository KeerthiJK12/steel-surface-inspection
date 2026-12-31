"""Notebook-compatible CPU ensemble inference."""
import json
from pathlib import Path
from struct import unpack_from
import subprocess
import sys
from time import perf_counter

import cv2
import numpy as np

HEIGHT, WIDTH = 128, 800
# Model order A, B, C, D. Class order defect_a, defect_b, defect_c, defect_d.
SETTINGS = (
    ((0.4, 0.0, 0.0, 0.6), 0.45, 60, 0.12),
    ((0.2, 0.2, 0.4, 0.2), 0.15, 240, 0.12),
    ((0.4, 0.0, 0.0, 0.6), 0.35, 120, 0.12),
    ((0.4, 0.0, 0.0, 0.6), 0.25, 240, 0.12),
)
WEIGHTS = np.asarray([row[0] for row in SETTINGS], dtype=np.float32).T
ROOT = Path(__file__).resolve().parent


def preprocess(rgb):
    resized = cv2.resize(rgb, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray((resized.astype(np.float32) / 255.0).transpose(2, 0, 1)[None])


def combine(tensor, views=4):
    started = perf_counter()
    completed = subprocess.run(
        [sys.executable, str(ROOT / "onnx_worker.py"), str(views)],
        input=tensor.tobytes(), stdout=subprocess.PIPE, check=True, timeout=105,
    )
    (length,) = unpack_from("<I", completed.stdout)
    timing = json.loads(completed.stdout[4:4 + length])
    probability = np.frombuffer(completed.stdout, dtype=np.float32, offset=4 + length).reshape(4, HEIGHT, WIDTH)
    stages = sum(model["load_ms"] + model["inference_ms"] for model in timing["models"].values())
    timing["worker_ms"] = max(0, (perf_counter() - started) * 1000 - stages - timing["ensemble_ms"])
    return probability, timing


def mask_for_class(probability, threshold, min_area, gap):
    count, labels = cv2.connectedComponents((probability > threshold).astype(np.uint8), connectivity=8)
    area = np.bincount(labels.ravel(), minlength=count)
    peak = np.zeros(count, dtype=np.float32)
    np.maximum.at(peak, labels.ravel(), probability.ravel())
    keep = (area >= min_area) & (peak >= threshold + gap)
    keep[0] = False
    return keep[labels]


def apply_filters(combined):
    return np.stack([
        mask_for_class(channel, threshold, area, gap)
        for channel, (_, threshold, area, gap) in zip(combined, SETTINGS)
    ])
