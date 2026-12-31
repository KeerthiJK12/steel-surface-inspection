# Web application

**Live demo:** https://steel-surface-inspection.onrender.com/

## Components

| Location | Responsibility |
|---|---|
| `frontend/index.html` | Inspection UI and architecture information |
| `frontend/style.css` | Responsive visual layout |
| `frontend/app.js` | Upload validation, API requests, mask rendering and results |
| `backend/app.py` | Flask routes, upload handling, result serialization |
| `backend/inference.py` | RGB preprocessing, ensemble coordination and calibrated mask filtering |
| `backend/onnx_worker.py` | Memory-conscious CPU inference and four-view TTA |
| `backend/requirements.txt` | Existing serving dependencies |

The root Dockerfile assembles the trained ONNX graphs from split chunks, verifies their SHA-256 hashes, then copies the backend and frontend files into the same `/app` layout expected by the existing inference code. The Docker build remains the supported runtime entry point.

## Local run

From the repository root:

```bash
docker build -t steelguard .
docker run --rm -p 10000:10000 steelguard
```

Open http://localhost:10000. Supported inputs: JPEG, PNG and WebP (up to 10 MB and 12 megapixels). Use only images you are authorized to upload.

## API

| Method | Path | Description |
|---|---|---|
| GET | `/` | Inspection interface |
| GET | `/health` | Reports readiness when all four assembled ONNX files exist |
| GET | `/configuration` | Calibrated settings and inference mode |
| POST | `/predict` | Multipart image upload, returning predicted masks, class pixel counts, union area and timings |

Example:

```bash
curl -F "image=@steel.jpg" -F "format=mask-bits" http://localhost:10000/predict
```

The response contains `mask_bits` (base64 PNG with independent class bits), `counts`, `affected`, source dimensions, inference mode, view count and timing metadata. Without the mask-bits format, a legacy overlay is also returned. The class masks can overlap; the affected count measures their union.

## Deployment

Root-level `Dockerfile` and `render.yaml` preserve the existing Render setup (Docker runtime, free plan, `/health` health check). The model worker is isolated in a subprocess and the server handles one active inference at a time. A free instance may cold-start or take time for inference.

After any deployment change, open the UI, check `/health`, upload an approved labeled image, confirm the four results and overlay render, and confirm `/model.onnx` returns 404. The app never intentionally serves raw graph artifacts over its HTTP endpoints. The artifacts already existed in the public Git repository; public repository visibility and web route access are separate.

## Smoke tests

After building the container, run lightweight tests without GPU training or real checkpoint inference:

```bash
docker run --rm --entrypoint python -e PYTHONPATH=/app -v "$PWD/tests:/tests:ro" steelguard -m unittest discover -s /tests -v
```

These tests use a mocked ensemble response to exercise request validation, result shapes and mask representation. They do not measure segmentation accuracy or real inference latency.
