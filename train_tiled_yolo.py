"""
Tiled YOLO Training Script for Waldo Detection

Trains YOLOv8 on tiled dataset with small-object-friendly settings.
Key optimizations:
- Higher resolution input matching tile size
- Reduced mosaic/mixup to avoid shrinking Waldo further
- Lower confidence threshold for better recall
- Appropriate anchor sizes for small objects

Usage:
    python train_tiled_yolo.py

Requirements:
    pip install ultralytics torch torchvision
"""

import os
from pathlib import Path
from ultralytics import YOLO

# Configuration
BASE_DIR = Path(__file__).parent
TILED_DATA_YAML = BASE_DIR / "waldo_tiled_dataset" / "data.yaml"
OUTPUT_DIR = BASE_DIR / "runs_tiled"


def train_tiled_yolo(
    model_size: str = "n",  # n, s, m, l, x
    tile_size: int = 1024,
    epochs: int = 100,
    batch_size: int = 8,
    device: str = "mps",
    patience: int = 20,
):
    """Train YOLOv8 on tiled Waldo dataset."""

    print("=" * 60)
    print("TILED YOLO TRAINING FOR WALDO DETECTION")
    print("=" * 60)

    # Verify dataset exists
    if not TILED_DATA_YAML.exists():
        print(f"Tiled dataset not found at {TILED_DATA_YAML}")
        print("Please run: python tile_dataset.py")
        return None

    print(f"\nConfiguration:")
    print(f"  Data: {TILED_DATA_YAML}")
    print(f"  Model: YOLOv8{model_size}")
    print(f"  Image Size: {tile_size}")
    print(f"  Epochs: {epochs}")
    print(f"  Batch Size: {batch_size}")
    print(f"  Device: {device}")
    print()

    # Load pretrained model
    model = YOLO(f"yolov8{model_size}.pt")

    # Training configuration optimized for small objects
    results = model.train(
        data=str(TILED_DATA_YAML),

        # Training params
        epochs=epochs,
        batch=batch_size,
        imgsz=tile_size,  # Match tile size
        patience=patience,
        device=device,

        # Output
        project=str(OUTPUT_DIR),
        name="waldo_tiled",
        exist_ok=True,

        # Optimizer
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3,
        warmup_momentum=0.8,

        # Loss weights - emphasize box accuracy
        box=7.5,
        cls=0.5,
        dfl=1.5,

        # Augmentation - REDUCED to avoid shrinking Waldo
        # These are critical for small object detection
        hsv_h=0.015,       # Hue augmentation
        hsv_s=0.5,         # Saturation (reduced)
        hsv_v=0.3,         # Value (reduced)
        degrees=5.0,       # Slight rotation only
        translate=0.1,     # Translation
        scale=0.3,         # Scale - REDUCED (was 0.5)
        shear=0.0,         # No shear
        perspective=0.0,   # No perspective
        flipud=0.0,        # No vertical flip (Waldo has orientation)
        fliplr=0.5,        # Horizontal flip OK
        mosaic=0.5,        # REDUCED mosaic (was 1.0) - critical!
        mixup=0.0,         # Disable mixup
        copy_paste=0.0,    # Disable (we do this separately)

        # Validation
        val=True,
        plots=True,
        save=True,
        save_period=10,

        # Workers
        workers=4,

        # Verbose
        verbose=True,
    )

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"\nBest model: {OUTPUT_DIR / 'waldo_tiled' / 'weights' / 'best.pt'}")

    return results


def validate_model(model_path: str = None, conf: float = 0.1):
    """Validate trained model on tile validation set."""
    if model_path is None:
        model_path = OUTPUT_DIR / "waldo_tiled" / "weights" / "best.pt"

    model = YOLO(model_path)

    metrics = model.val(
        data=str(TILED_DATA_YAML),
        conf=conf,  # Low confidence for high recall
        iou=0.5,
        split="val",
        plots=True,
        save_json=True,
    )

    print("\nValidation Metrics:")
    print(f"  mAP50: {metrics.box.map50:.4f}")
    print(f"  mAP50-95: {metrics.box.map:.4f}")
    print(f"  Precision: {metrics.box.mp:.4f}")
    print(f"  Recall: {metrics.box.mr:.4f}")

    return metrics


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Train tiled YOLO for Waldo")
    parser.add_argument("--mode", choices=["train", "val"], default="train")
    parser.add_argument("--model-size", choices=["n", "s", "m", "l", "x"], default="s",
                        help="YOLOv8 model size (s recommended for balance)")
    parser.add_argument("--tile-size", type=int, default=512, help="Tile size (512 recommended)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", type=str, default="mps",
                        help="Device: mps (Apple), cuda (NVIDIA), cpu")
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--conf", type=float, default=0.1,
                        help="Confidence threshold for validation")
    parser.add_argument("--model", type=str, help="Model path for validation")

    args = parser.parse_args()

    if args.mode == "train":
        train_tiled_yolo(
            model_size=args.model_size,
            tile_size=args.tile_size,
            epochs=args.epochs,
            batch_size=args.batch,
            device=args.device,
            patience=args.patience,
        )
        # Validate after training
        validate_model(conf=args.conf)
    else:
        validate_model(model_path=args.model, conf=args.conf)


if __name__ == "__main__":
    main()
