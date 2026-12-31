# Experimental results

Recorded from Keerthi J.K.'s IIT Madras **Industrial Surface Defect Segmentation** project report and final notebook. These values are historical experiment results, not new benchmark measurements.

## Dataset

- 11,393 labeled images, 45,572 image/class annotation rows.
- 3,000 test images, 12,000 submission rows.
- Native dimensions: 128 × 800 pixels (height × width).
- Four binary masks per image using one-based, column-major run-length encoding.
- Final image-level split: 9,684 training images and 1,709 validation images.

| Defect class | Positive images | Median positive mask area (px) |
|---|---:|---:|
| A | 1,081 | 472 |
| B | 313 | 620 |
| C | 4,100 | 2,313 |
| D | 1,707 | 5,143 |

Some images contain multiple defect categories, so counts can overlap.

## Individual checkpoints

Common validation proxy at a 0.50 probability threshold (70% foreground Dice and 30% empty-mask accuracy):

| Model | Local proxy |
|---|---:|
| Custom U-Net (scratch) | 0.6101 |
| ResNet50 U-Net (A) | 0.6929 |
| EfficientNet-B0 DeepLabV3+ (B) | 0.6788 |
| EfficientNet-B2 U-Net++ (C) | 0.6865 |
| **SE-ResNeXt50 FPN (D)** | **0.7148** |

The custom U-Net had 7,766,084 trainable parameters in the final notebook. The selected pretrained models used ImageNet initialization, AdamW and a combined BCE + Dice loss.

## Ensemble calibration

Four original/flip views per model are aligned and averaged. Class-specific weights blend the probabilities; threshold, minimum connected-component area and peak-confidence gap determine which regions remain.

| Defect | A / B / C / D weights | Threshold | Minimum area | Confidence gap |
|---|---|---:|---:|---:|
| A | 0.4 / 0 / 0 / 0.6 | 0.45 | 60 px | 0.12 |
| B | 0.2 / 0.2 / 0.4 / 0.2 | 0.15 | 240 px | 0.12 |
| C | 0.4 / 0 / 0 / 0.6 | 0.35 | 120 px | 0.12 |
| D | 0.4 / 0 / 0 / 0.6 | 0.25 | 240 px | 0.12 |

| Configuration | Foreground Dice | Empty-mask accuracy | Local proxy |
|---|---:|---:|---:|
| Equal-weight reference | 0.664075 | 0.897912 | 0.734226 |
| **Class-specific ensemble** | 0.662295 | 0.915893 | **0.738374** |

The 513-image comparison subset was used to compare and select configurations. This is not an independent final evaluation. Correct empty-mask predictions increased while foreground Dice decreased slightly. The local proxy differs from the competition's weighted metric.

## Per-class evaluation

| Defect | IoU | Precision | Recall |
|---|---:|---:|---:|
| A | 0.4029 | 0.5714 | 0.5773 |
| B | 0.0795 | 0.0890 | 0.4273 |
| C | 0.6009 | 0.7325 | 0.7697 |
| D | 0.7228 | 0.7943 | 0.8892 |

The rarest defect category, B, remains the major weakness. IoU and precision indicate substantial room for improvement.

## Kaggle public leaderboard

| Configuration | Public score |
|---|---:|
| ResNet34 baseline | 0.65453 |
| Two-model ensemble | 0.68867 |
| Three-model ensemble | 0.68993 |
| Optimized ensemble | 0.69767 |
| Four-model pipeline (main notebook) | **0.70948** |
| Separate encoder-normalization experiment | **0.70960** |

No rank was recorded in the supplied report. These are scores on the competition metric, not accuracy percentages. The existing deployed graph pipeline uses the main notebook's RGB scaling and calibrated weights; do not attribute the normalization experiment's score to the exact live service.

## Limitations and planned improvements

- Small masks and imbalanced defect classes create difficult false-positive/false-negative tradeoffs.
- Four models × four views require up to 16 forward passes per image; latency and memory must be considered.
- Further validation should use multiple splits or cross-validation and an independent evaluation set.
- The web demo is intended for research demonstration, not safety-critical industrial acceptance/rejection decisions.
