# Finding Waldo in 0.43 Seconds: Tiled YOLOv8 for Small Object Detection

This repository contains the code for detecting Waldo in "Where's Waldo?" puzzle images using a tiled training and inference approach with YOLOv8.

**Paper:** [arXiv preprint coming soon]

## Key Results

| Approach | Detection Rate | Avg IoU | Time/Image |
|----------|----------------|---------|------------|
| Pretrained YOLOv8s | 0.0% | 0.009 | 0.042s |
| Fine-tuned (full images) | 20.7% | 0.145 | 0.094s |
| **Fine-tuned (tiles, ours)** | **93.1%** | **0.756** | **0.432s** |

Tiling provides a **4.5x improvement** in detection rate over naive fine-tuning.

## Why Tiling?

Waldo occupies only ~2% of typical puzzle images (~40x80 pixels in 1800x1800 images), far below the effective detection threshold of standard object detectors. By decomposing images into overlapping 512x512 tiles:

- **Training:** Waldo becomes 7-16% of each tile instead of 2% of the full image
- **Inference:** We scan the full image with overlapping tiles and merge detections using Weighted Box Fusion

## Installation

```bash
pip install ultralytics pillow numpy
```

## Dataset

Download the Where's Waldo dataset from Roboflow:
```bash
# Option 1: Via Roboflow (recommended)
pip install roboflow
# Then download via API

# Option 2: Manual download
# Visit: https://universe.roboflow.com/roboflow-100/wheres-waldo
# Download in YOLOv8 format and extract to ./waldo_dataset/
```

Expected directory structure:
```
waldo_dataset/
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
├── test/
│   ├── images/
│   └── labels/
└── data.yaml
```

## Quick Start

### 1. Generate Tiled Dataset

```bash
python tile_dataset.py --tile-size 512 --overlap 0.25
```

This creates `waldo_tiled_dataset/` with training tiles extracted from full images.

**Options:**
- `--tile-size`: Tile dimensions in pixels (default: 512)
- `--overlap`: Overlap ratio between tiles (default: 0.25)
- `--neg-ratio`: Negative:positive tile ratio (default: 3)
- `--copypaste`: Number of copy-paste augmented tiles (default: 0)

### 2. Train the Model

```bash
python train_tiled_yolo.py --tile-size 512 --epochs 100 --device mps
```

**Options:**
- `--model-size`: YOLOv8 variant (n/s/m/l/x, default: s)
- `--tile-size`: Must match tile generation size
- `--epochs`: Training epochs (default: 100)
- `--device`: Training device (mps/cuda/cpu)
- `--patience`: Early stopping patience (default: 20)

### 3. Run Inference

**Single image:**
```bash
python tiled_inference.py --image path/to/waldo_image.jpg
```

**Evaluate on dataset:**
```bash
python tiled_inference.py --evaluate --split all
```

**Options:**
- `--tile-size`: Tile size for inference (default: 512)
- `--overlap`: Overlap ratio (default: 0.25)
- `--conf`: Confidence threshold (default: 0.1)
- `--model`: Path to custom model weights

## Using Pre-trained Models

Download pre-trained models from HuggingFace:
```bash
# Coming soon - see HuggingFace link below
```

Then run inference:
```bash
python tiled_inference.py --image your_image.jpg --model waldo_yolov8s_tile512.pt
```

## Ablation Studies

We provide scripts to reproduce our ablation studies:

### Tile Size Ablation
Tests tile sizes: 256, 384, 512, 640, 768

### Overlap Ablation
Tests overlaps: 0%, 12.5%, 25%, 37.5%, 50%

```bash
python run_tile_overlap_ablations.py
```

Results are saved to `ablation_results/` and models to `ablation_models/`.

### Ablation Results Summary

**Tile Size (with 25% overlap):**
| Tile Size | Detection Rate | Avg IoU | Time/Image |
|-----------|----------------|---------|------------|
| 256 | 91.4% | 0.770 | 1.154s |
| 384 | 79.3% | 0.601 | 0.650s |
| **512** | **87.9%** | **0.742** | **0.666s** |
| 640 | 77.6% | 0.610 | 0.523s |
| 768 | 79.3% | 0.611 | 0.418s |

**Overlap (with 512px tiles):**
| Overlap | Detection Rate | Avg IoU | Time/Image |
|---------|----------------|---------|------------|
| 0% | 93.1% | 0.718 | 0.432s |
| 12.5% | 93.1% | 0.755 | 0.432s |
| **25%** | **93.1%** | **0.756** | 0.670s |
| 37.5% | 93.1% | 0.752 | 0.960s |
| 50% | 93.1% | 0.757 | 1.305s |

**Recommendations:**
- **Maximum accuracy:** 256px tiles, 25% overlap
- **Speed-accuracy balance:** 512px tiles, 12.5% overlap (0.43s/image)
- **Maximum speed:** 768px tiles, 0% overlap (0.42s/image)

## Baseline Comparisons

To reproduce baseline comparisons:

```bash
# Evaluate pretrained YOLOv8s (no fine-tuning)
python evaluate_baselines.py --pretrained

# Train and evaluate on full images (no tiling)
python evaluate_baselines.py --fullimage

# Run both
python evaluate_baselines.py --all
```

## File Descriptions

| File | Description |
|------|-------------|
| `tile_dataset.py` | Generates tiled training dataset from full images |
| `train_tiled_yolo.py` | Trains YOLOv8 on tiled dataset with small-object optimizations |
| `tiled_inference.py` | Runs tiled inference with Weighted Box Fusion |
| `evaluate_baselines.py` | Compares pretrained vs full-image vs tiled approaches |
| `run_tile_overlap_ablations.py` | Runs tile size and overlap ablation studies |

## Pre-trained Models

Models available on HuggingFace: [link coming soon]

| Model | Tile Size | Detection Rate | Avg IoU |
|-------|-----------|----------------|---------|
| waldo_yolov8s_tile256.pt | 256 | 91.4% | 0.770 |
| waldo_yolov8s_tile384.pt | 384 | 79.3% | 0.601 |
| waldo_yolov8s_tile512.pt | 512 | 87.9% | 0.742 |
| waldo_yolov8s_tile640.pt | 640 | 77.6% | 0.610 |
| waldo_yolov8s_tile768.pt | 768 | 79.3% | 0.611 |

## Citation

```bibtex
@article{ramakrishnan2026finding,
  title={Finding Waldo in 0.43 Seconds: Tiled YOLOv8 for Small Object Detection in Dense Scenes},
  author={Ramakrishnan, Siddharth},
  journal={arXiv preprint},
  year={2026}
}
```

## License

MIT License

## Acknowledgments

- Dataset from [Roboflow](https://universe.roboflow.com/roboflow-100/wheres-waldo)
- YOLOv8 by [Ultralytics](https://github.com/ultralytics/ultralytics)
