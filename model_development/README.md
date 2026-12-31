# Model development

This directory is the research and training portion of SteelGuard. The original Kaggle notebooks are curated around the final pipeline; they are not a dump of unrelated milestone questions or earlier unsuccessful experiments.

## What to run and in what order

| Notebook | Purpose | Origin |
|---|---|---|
| [01 · ResNet34 baseline](notebooks/01_resnet34_unet_baseline.ipynb) | RLE, EDA, scratch/pretrained U-Net model factory and initial Kaggle baseline | `resnet34-u-net.ipynb` |
| [02 · ResNet50 and DeepLabV3+](notebooks/02_train_resnet50_and_deeplabv3plus.ipynb) | Train checkpoints A and B | `deeplabv3-efficientnet-b0-encoder.ipynb` |
| [03 · U-Net++ reproduction recipe](notebooks/03_train_unetplusplus_recipe.ipynb) | Train a replacement checkpoint C using the documented architecture and shared training loop | Derived from the four-model notebook; not the original executed C run |
| [04 · FPN and ensemble](notebooks/04_train_fpn_and_ensemble.ipynb) | Train D, load A–C, four-view TTA, calibration and Kaggle submission | `Four_Model_Ensemble.ipynb` |
| [05 · Final experiment](notebooks/05_final_experiment.ipynb) | Full EDA, custom scratch U-Net, common checkpoint evaluation, calibrated ensemble, error analysis and RLE submission | `Final_notebook.ipynb` |

Original code and Markdown are preserved in the imported notebooks. Outputs, embedded competition images and execution metadata have been removed for a cleaner public repository. The model C recipe is explicitly a new adaptation of the existing training loop, not a historical run. No model was retrained during repository consolidation.

## Environment

1. Open the notebook in Kaggle with an appropriate GPU accelerator.
2. Attach the **Industrial Surface Defect Detection** competition dataset through your authorized Kaggle account. The notebooks expect `train.csv`, `sample_submission.csv`, and `train/` and `test/` directories beneath the competition input (or its `public/` child).
3. If using Weights & Biases, set `WANDB_API_KEY` in Kaggle Secrets or authenticate interactively. Never commit keys.
4. Install the notebook dependencies using the setup cells or the training requirements as appropriate for the runtime.
5. Run the cells in order. Checkpoint-loading experiments require access to the original files listed below.

The captured final notebook package versions are PyTorch 2.11.0+cu128, Segmentation Models PyTorch 0.6.0, Albumentations 2.0.8, NumPy 2.1.3, pandas 2.3.3, OpenCV 4.14.0, and W&B 0.31.0. GPU/CUDA package installation depends on your runtime. The requirements file is a dependency manifest, not a complete locked CUDA environment. Historical experiments used different settings (e.g. the archived two-model notebook specifies batch size 12); the project report describes the selected final runs.

## Checkpoint contract

| ID | Architecture | Expected PyTorch checkpoint |
|---|---|---|
| A | ResNet50 U-Net | `resnet50_unet.pt` |
| B | EfficientNet-B0 DeepLabV3+ | `efficientnet-b0_deeplabv3plus.pt` |
| C | EfficientNet-B2 U-Net++ | `efficientnet-b2_unetplusplus.pt` |
| D | SE-ResNeXt50 FPN | `se_resnext50_32x4d_fpn.pt` |

The final notebook resolves these checkpoints under `/kaggle/working/` or attached Kaggle datasets. Keep the checkpoint provenance and preprocessing consistent. Fresh training, including the model-C reproduction recipe, can yield different weights and scores.

The original PyTorch checkpoints and dataset are not included in this public repository. The deployment contains the already-existing inference graphs in [model_artifacts/onnx](../model_artifacts/onnx/).

### Exporting new deployment artifacts (optional)

With the matching PyTorch checkpoints and the training environment, the new helper exports four logits-producing graphs and packages them into the existing deployment filename convention:

```bash
python model_development/scripts/export_and_package.py --checkpoints /path/to/checkpoints --output /path/to/new_onnx_parts
```

Use a new output directory. The helper uses fixed RGB input dimensions `1 × 3 × 128 × 800` and output logits with four channels. It validates the graph format with ONNX and writes SHA-256 checksums. It has not been exercised against the original private PyTorch checkpoints in this consolidation. Before replacing any deployed model, compare its numerical predictions and validation results with the source checkpoint, test the app and benchmark inference memory/latency.

## Evaluation and caveats

See [results](../docs/results.md) for the recorded scores, calibration settings and per-class results. The 0.70960 result is a separate normalization experiment, not the main deployed preprocessing setting. No raw data or private Kaggle access tokens are bundled.
