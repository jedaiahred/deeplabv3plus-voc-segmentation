# Semantic Segmentation on Pascal VOC 2012 using DeepLabV3+

**21 Classes · 94% Test Accuracy · 0.73 mIoU**

A complete semantic segmentation pipeline built with TensorFlow and trained on the Pascal VOC 2012 dataset. The model classifies every pixel in an image as one of 20 object categories or background.

![Python](https://img.shields.io/badge/Python-3.10-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![GPU](https://img.shields.io/badge/GPU-RTX%205060%20Ti-green)

---

## Results

| Split | Accuracy | mIoU |
|------------|----------|------|
| Train | 99.5% | 0.98 |
| Validation | 92.6% | 0.68 |
| Test | 94.4% | 0.73 |

---

## Architecture

**DeepLabV3+** with a **ConvNeXtTiny** backbone pretrained on ImageNet.

- **Encoder**: ConvNeXtTiny provides low-level features (128×128×96 from stage 0) and high-level features (32×32×384 from stage 2).
- **ASPP**: Atrous Spatial Pyramid Pooling with dilation rates of 6, 12, and 18 plus image-level pooling for multi-scale context.
- **Decoder**: Fuses upsampled ASPP output with projected low-level features, followed by two 3×3 conv blocks and a final per-pixel classification layer.
- **Upsampling**: Learned `Conv2DTranspose` layers replace bilinear interpolation in both the ASPP-to-decoder and decoder-to-output stages.

---

## Training

Three-phase transfer learning strategy:

| Phase | Epochs | Backbone | Learning Rate | Notes |
|-------|--------|----------|---------------|-------|
| 1 — Decoder Warmup | 20 | Frozen | 1e-3 → 5e-6 (cosine) | 5-epoch linear warmup |
| 2 — Full Fine-Tuning | up to 35 | Unfrozen | 5e-4 → 4e-5 (cosine) | Early stopping (patience=12) |
| 3 — Final Convergence | 3 | Unfrozen | 1e-5 (constant) | No early stopping |

**Loss function**: Custom combined loss — a weighted average of class-weighted focal loss (to address class imbalance) and class-weighted dice loss (to optimize for the IoU metric), both masked to ignore void pixels.

**Mixed precision**: FP16 compute with FP32 accumulation in the softmax and loss for numerical stability.

See the training log files for full epoch-by-epoch metrics.

---

## Dataset

[Pascal VOC 2012](https://www.kaggle.com/datasets/gopalbhattrai/pascal-voc-2012-dataset) — 2,913 images with pixel-level segmentation annotations across 20 object classes + background.

| Split | Images |
|------------|--------|
| Train | 2,272 |
| Validation | 524 |
| Test | 117 |

**Preprocessing**: Images are normalized with ImageNet per-channel statistics, padded to at least 512×512, and center-cropped. Segmentation masks are converted from RGB palette to integer class labels. Void/boundary pixels (label 255) are excluded from training and evaluation.

---

## Environment

This project was trained on an **NVIDIA RTX 5060 Ti** (Blackwell architecture) using NVIDIA's NGC TensorFlow container. The `.devcontainer` directory provides a reproducible environment for VS Code + Docker.

### Quick Start

1. Clone the repo and open in VS Code.
2. When prompted, reopen in the dev container (requires Docker and the NVIDIA Container Toolkit).
3. Download the [Pascal VOC 2012 dataset](https://www.kaggle.com/datasets/gopalbhattrai/pascal-voc-2012-dataset) and place it in `/data/pascal-voc-2012`.
4. Run the notebook.

---

## Repository Structure

```
.devcontainer/
    devcontainer.json
    Dockerfile
README.md
image-seg-improved.ipynb
training_phase1.log
training_phase2.log
training_phase3.log
```
