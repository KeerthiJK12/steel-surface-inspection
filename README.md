# SteelGuard AI | Industrial Surface Defect Segmentation

**A deep learning system for pixel-level steel surface inspection, from Kaggle experimentation to a deployed web application.**

Developed by **Keerthi J.K.** for the *Introduction to Deep Learning and Generative AI* project, BS in Data Science and Applications, **IIT Madras (T3 2026)**.

[![Live demo](https://img.shields.io/badge/Live%20demo-Render-46E3B7?logo=render&logoColor=white)](https://steel-surface-inspection.onrender.com/) [![PyTorch](https://img.shields.io/badge/Training-PyTorch-EE4C2C?logo=pytorch&logoColor=white)](model_development/) [![ONNX Runtime](https://img.shields.io/badge/Inference-ONNX%20Runtime-005CED?logo=onnx&logoColor=white)](web_application/) [![Docker](https://img.shields.io/badge/Deployment-Docker-2496ED?logo=docker&logoColor=white)](Dockerfile)

## Overview

Industrial surface defects can vary considerably in appearance, shape and size. SteelGuard explores how computer vision can support quality inspection by predicting **four separate pixel-level defect masks**, rather than assigning a single label to an entire image.

The project originated in Kaggle's Industrial Surface Defect Detection competition and evolved into a web application that accepts a steel surface image, displays color-coded segmentation overlays, and reports the predicted affected area and inference timings.

| | Project at a glance |
|---|---|
| Dataset | 11,393 labeled images and 3,000 test images |
| Prediction | Four independent defect masks, 128 × 800 pixels |
| Final pipeline | Four CNN segmentation models + four-view test-time augmentation |
| Main Kaggle public score | **0.70948** (four-model pipeline) |
| Best recorded public score | **0.70960** (separate normalization experiment) |

## How it works

```mermaid
flowchart TD
    I["Steel surface image"] --> P["Resize to 128 × 800 · RGB normalization"]
    P --> A["U-Net / ResNet50"]
    P --> B["DeepLabV3+ / EfficientNet-B0"]
    P --> C["U-Net++ / EfficientNet-B2"]
    P --> D["FPN / SE-ResNeXt50"]
    A --> E["Four-view TTA + class-weighted probability blending"]
    B --> E
    C --> E
    D --> E
    E --> F["Class-specific thresholds + connected-component filtering"]
    F --> G["Four defect masks"]
    G --> H["Kaggle RLE submission"]
    G --> J["Web app: overlays, defect classes and affected area"]
```

## Results

| Experiment | Kaggle public leaderboard score |
|---|---:|
| ResNet34 U-Net baseline | 0.65453 |
| Two-model ensemble | 0.68867 |
| Three-model ensemble | 0.68993 |
| Optimized ensemble | 0.69767 |
| **Four-model pipeline** | **0.70948** |
| Separate encoder-normalization experiment | **0.70960** |

The FPN model was the strongest individual checkpoint on the common validation proxy (0.7148). Class-specific calibration improved the held-out comparison proxy from 0.734226 to 0.738374, primarily by reducing false positives on empty masks. These are segmentation/competition scores, not classification accuracy. The comparison subset was used in selection; it is not an independent final test.

For the full model comparison, per-class metrics and limitations, see [results and experiments](docs/results.md).

## Technology stack

| Layer | Tools |
|---|---|
| Model development | Python, PyTorch, Segmentation Models PyTorch, Kaggle notebooks |
| Image and data processing | OpenCV, Albumentations, NumPy, pandas, Pillow, SciPy |
| Evaluation & tracking | scikit-learn, Matplotlib, Weights & Biases |
| Inference | ONNX Runtime (CPU), calibrated four-model ensemble |
| Backend | Flask, Python, Gunicorn |
| Frontend | HTML, CSS, vanilla JavaScript |
| Deployment | Docker, Render |

## Repository structure

```text
steel-surface-inspection/
├── model_development/
│   ├── notebooks/             # Baseline, transfer learning, ensemble, final notebook
│   ├── scripts/               # Optional checkpoint-to-ONNX export and packaging
│   ├── requirements.txt       # Training dependencies
│   └── README.md              # Training workflow and checkpoint provenance
├── web_application/
│   ├── backend/               # Flask API, preprocessing, ONNX inference and filtering
│   ├── frontend/              # HTML, CSS and JavaScript inspection interface
│   └── README.md              # Application and API guide
├── model_artifacts/
│   ├── onnx/                  # Existing split inference graphs and SHA-256 manifest
│   └── README.md
├── scripts/                   # Model integrity verification
├── tests/                     # Lightweight web application smoke tests
├── docs/                      # Metrics, calibration and limitations
├── Dockerfile                 # Root build; assembles verified ONNX graphs
└── render.yaml                # Render service configuration
```

## Run the application locally

The application does not require training the models again. The existing ONNX graph parts are sufficient for the Docker build.

```bash
git clone https://github.com/KeerthiJK12/steel-surface-inspection.git
cd steel-surface-inspection
python scripts/verify_model_artifacts.py
docker build -t steelguard .
docker run --rm -p 10000:10000 steelguard
```

Open **http://localhost:10000** and upload an approved JPEG, PNG or WebP steel image. Confirm the service is ready with `curl http://localhost:10000/health`.

**Try the hosted demo:** https://steel-surface-inspection.onrender.com/

The Render free instance may take time to wake up. This is an academic demonstration, not a validated production quality-control system.

## Model development

Start with [the training guide](model_development/README.md) and [the final experiment notebook](model_development/notebooks/05_final_experiment.ipynb). The selected notebooks preserve the core research workflow without redundant coursework or unrelated experiments. Training needs authorized Kaggle competition access and original PyTorch checkpoints for exact reproduction.

Raw competition images, annotations, training checkpoints and credentials are not included. The existing deployment ONNX graphs are retained; verify competition and model-distribution permissions before redistributing them.

## Next steps

- Improve rare defect B using targeted sampling and loss weighting.
- Evaluate on an independent test set and across multiple validation splits.
- Benchmark smaller ensembles against the full pipeline for CPU deployment.

---
**Keerthi J.K.** · IIT Madras BS in Data Science and Applications
