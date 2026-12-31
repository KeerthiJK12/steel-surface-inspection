"""Run a single ONNX model in an isolated process."""
from pathlib import Path
import json
from struct import pack
import sys
from time import perf_counter

import numpy as np
import onnxruntime as ort

FLIPS = ((), (3,), (2,), (3, 2))


def predict(model_path, flips):
    started = perf_counter()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    if Path(model_path).stem.split(".")[0] == "A":
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(model_path, options, providers=["CPUExecutionProvider"])
    loaded = perf_counter()

    # B and C feed only Defect B. Their model graphs are unchanged.
    channels = slice(1, 2) if Path(model_path).stem.split(".")[0] in "BC" else slice(None)
    count = 1 if channels.start == 1 else 4
    total = np.zeros((1, count, 128, 800), dtype=np.float32)
    for axes, view in flips:
        (logits,) = session.run(["logits"], {"image": view})
        active = logits[:, channels]
        probabilities = 1.0 / (1.0 + np.exp(-np.clip(active, -88.0, 88.0)))
        total += np.flip(probabilities, axis=axes)
    return total[0] / len(flips), (loaded - started) * 1000, (perf_counter() - loaded) * 1000


if __name__ == "__main__":
    from inference import HEIGHT, ROOT, WEIGHTS, WIDTH

    tensor = np.frombuffer(sys.stdin.buffer.read(), dtype=np.float32).reshape(1, 3, HEIGHT, WIDTH)
    views = int(sys.argv[1])
    flips = [(axes, np.ascontiguousarray(np.flip(tensor, axis=axes))) for axes in FLIPS[:views]]
    combined = np.zeros((4, HEIGHT, WIDTH), dtype=np.float32)
    timing = {"models": {}, "ensemble_ms": 0.0}
    for model, weights in zip("ABCD", WEIGHTS):
        graph = ROOT / f"{model}.onnx"
        prediction, load_ms, infer_ms = predict(str(graph), flips)
        timing["models"][model] = {"load_ms": load_ms, "inference_ms": infer_ms}
        start = perf_counter()
        if model in "BC":
            combined[1] += prediction[0] * weights[1]
        else:
            combined += prediction * weights[:, None, None]
        timing["ensemble_ms"] += (perf_counter() - start) * 1000
    header = json.dumps(timing).encode("utf-8")
    sys.stdout.buffer.write(pack("<I", len(header)))
    sys.stdout.buffer.write(header)
    sys.stdout.buffer.write(combined.tobytes())
