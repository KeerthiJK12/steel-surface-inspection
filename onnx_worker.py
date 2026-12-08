"""Run four flip views with one ONNX session."""
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

FLIPS = ((), (3,), (2,), (3, 2))


def predict(model_path, tensor):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    if Path(model_path).stem == "A":
        # Model A is preoptimized with ORT_ENABLE_EXTENDED to reduce startup RAM.
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(model_path, options, providers=["CPUExecutionProvider"])
    total = np.zeros((1, 4, 128, 800), dtype=np.float32)
    for axes in FLIPS:
        view = np.ascontiguousarray(np.flip(tensor, axis=axes))
        (logits,) = session.run(["logits"], {"image": view})
        probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits, -88.0, 88.0)))
        total += np.flip(probabilities, axis=axes)
    return total[0] / 4.0


if __name__ == "__main__":
    image = np.frombuffer(sys.stdin.buffer.read(), dtype=np.float32).reshape(1, 3, 128, 800)
    sys.stdout.buffer.write(predict(sys.argv[1], image).tobytes())
