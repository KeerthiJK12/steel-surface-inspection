# Deployment model artifacts

This directory contains the pre-existing split ONNX files from the SteelGuard deployment, relocated without changing their binary contents. No new weights were trained or uploaded.

| Model | Chunk prefix | Assembled filename |
|---|---|---|
| A | `A.onnx.part-*` | `A.onnx` |
| B | `B.onnx.part-*` | `B.onnx` |
| C | `C.onnx.part-*` | `C.onnx` |
| D | `model.onnx.part-*` | `D.onnx` |

The root Dockerfile assembles the parts in filename order and checks them against `onnx/ensemble-models.sha256`. The legacy single-model checksum is no longer needed by the current four-model build and is preserved in the pre-consolidation backup branch.

Verify the current artifact bytes from the repository root:

```bash
python scripts/verify_model_artifacts.py
```

Unsplit model files are not committed. The original competition dataset and PyTorch checkpoints are not distributed. Existing artifacts are publicly accessible via this repository; verify redistribution permissions before sharing or mirroring.
