"""
Tiled Inference for Waldo Detection

Runs YOLO inference on overlapping tiles and merges detections
using global NMS in full-image coordinates.

Usage:
    python tiled_inference.py --image path/to/image.jpg
    python tiled_inference.py --evaluate  # Run on test set

"""

import os
import json
import time
from pathlib import Path
from dataclasses import dataclass
from typing import Optional
import argparse

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Configuration
BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "runs_tiled" / "waldo_tiled" / "weights" / "best.pt"
TEST_IMAGES_DIR = BASE_DIR / "waldo_dataset" / "test" / "images"
TEST_LABELS_DIR = BASE_DIR / "waldo_dataset" / "test" / "labels"
TRAIN_IMAGES_DIR = BASE_DIR / "waldo_dataset" / "train" / "images"
TRAIN_LABELS_DIR = BASE_DIR / "waldo_dataset" / "train" / "labels"
VALID_IMAGES_DIR = BASE_DIR / "waldo_dataset" / "valid" / "images"
VALID_LABELS_DIR = BASE_DIR / "waldo_dataset" / "valid" / "labels"
OUTPUT_DIR = BASE_DIR / "tiled_inference_results"


@dataclass
class TiledInferenceConfig:
    tile_size: int = 512          # Match training tile size
    overlap: float = 0.25
    conf_threshold: float = 0.1   # Low for high recall
    iou_threshold: float = 0.5    # NMS IoU threshold
    max_detections: int = 10      # Max detections to return


@dataclass
class Detection:
    x1: float  # Pixel coordinates in full image
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int = 0

    @property
    def x_center(self):
        return (self.x1 + self.x2) / 2

    @property
    def y_center(self):
        return (self.y1 + self.y2) / 2

    @property
    def width(self):
        return self.x2 - self.x1

    @property
    def height(self):
        return self.y2 - self.y1

    def area(self):
        return self.width * self.height

    def to_normalized(self, img_width: int, img_height: int) -> tuple:
        """Convert to normalized YOLO format."""
        return (
            self.class_id,
            self.x_center / img_width,
            self.y_center / img_height,
            self.width / img_width,
            self.height / img_height,
            self.confidence
        )


def compute_iou(box1: Detection, box2: Detection) -> float:
    """Compute IoU between two detections."""
    # Intersection
    ix1 = max(box1.x1, box2.x1)
    iy1 = max(box1.y1, box2.y1)
    ix2 = min(box1.x2, box2.x2)
    iy2 = min(box1.y2, box2.y2)

    inter_area = max(0, ix2 - ix1) * max(0, iy2 - iy1)

    # Union
    union_area = box1.area() + box2.area() - inter_area

    if union_area <= 0:
        return 0

    return inter_area / union_area


def nms(detections: list[Detection], iou_threshold: float) -> list[Detection]:
    """Apply Non-Maximum Suppression to detections."""
    if not detections:
        return []

    # Sort by confidence (descending)
    detections = sorted(detections, key=lambda d: d.confidence, reverse=True)

    keep = []
    while detections:
        best = detections.pop(0)
        keep.append(best)

        # Filter out detections with high IoU
        detections = [
            d for d in detections
            if compute_iou(best, d) < iou_threshold
        ]

    return keep


def weighted_boxes_fusion(
    detections: list[Detection],
    iou_threshold: float = 0.5,
    conf_threshold: float = 0.0
) -> list[Detection]:
    """
    Weighted Boxes Fusion - merges overlapping boxes by averaging coordinates
    weighted by confidence. Often better than NMS for overlapping tiles.
    """
    if not detections:
        return []

    # Filter by confidence
    detections = [d for d in detections if d.confidence >= conf_threshold]
    if not detections:
        return []

    # Sort by confidence
    detections = sorted(detections, key=lambda d: d.confidence, reverse=True)

    fused = []

    while detections:
        # Take highest confidence detection
        base = detections.pop(0)

        # Find all overlapping detections
        cluster = [base]
        remaining = []

        for det in detections:
            if compute_iou(base, det) >= iou_threshold:
                cluster.append(det)
            else:
                remaining.append(det)

        detections = remaining

        # Fuse the cluster using weighted average
        total_conf = sum(d.confidence for d in cluster)
        fused_x1 = sum(d.x1 * d.confidence for d in cluster) / total_conf
        fused_y1 = sum(d.y1 * d.confidence for d in cluster) / total_conf
        fused_x2 = sum(d.x2 * d.confidence for d in cluster) / total_conf
        fused_y2 = sum(d.y2 * d.confidence for d in cluster) / total_conf

        # Confidence: use max or average
        fused_conf = max(d.confidence for d in cluster)

        fused.append(Detection(
            x1=fused_x1, y1=fused_y1, x2=fused_x2, y2=fused_y2,
            confidence=fused_conf, class_id=base.class_id
        ))

    return fused


def generate_tile_grid(
    img_width: int,
    img_height: int,
    tile_size: int,
    overlap: float
) -> list[tuple]:
    """Generate tile positions (x, y) for an image."""
    stride = int(tile_size * (1 - overlap))
    tiles = []

    for y in range(0, img_height - tile_size + 1, stride):
        for x in range(0, img_width - tile_size + 1, stride):
            tiles.append((x, y))

    # Add edge tiles
    if img_width > tile_size:
        x = img_width - tile_size
        for y in range(0, img_height - tile_size + 1, stride):
            if (x, y) not in tiles:
                tiles.append((x, y))

    if img_height > tile_size:
        y = img_height - tile_size
        for x in range(0, img_width - tile_size + 1, stride):
            if (x, y) not in tiles:
                tiles.append((x, y))

    # Bottom-right corner
    if img_width > tile_size and img_height > tile_size:
        corner = (img_width - tile_size, img_height - tile_size)
        if corner not in tiles:
            tiles.append(corner)

    return tiles


def run_tiled_inference(
    image_path: Path,
    model,
    config: TiledInferenceConfig
) -> list[Detection]:
    """
    Run tiled inference on a single image.

    Args:
        image_path: Path to image
        model: Loaded YOLO model
        config: Inference configuration

    Returns:
        List of detections in full-image coordinates
    """
    img = Image.open(image_path).convert('RGB')
    img_width, img_height = img.size

    # Generate tile grid
    tiles = generate_tile_grid(img_width, img_height, config.tile_size, config.overlap)

    all_detections = []

    for tile_x, tile_y in tiles:
        # Extract tile
        tile = img.crop((tile_x, tile_y, tile_x + config.tile_size, tile_y + config.tile_size))

        # Run inference
        results = model.predict(
            tile,
            conf=config.conf_threshold,
            iou=0.5,
            verbose=False,
            imgsz=config.tile_size
        )

        # Extract detections and map to full image coordinates
        for result in results:
            for box in result.boxes:
                # Get tile-local coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])

                # Map to full image coordinates
                full_x1 = tile_x + x1
                full_y1 = tile_y + y1
                full_x2 = tile_x + x2
                full_y2 = tile_y + y2

                all_detections.append(Detection(
                    x1=full_x1, y1=full_y1,
                    x2=full_x2, y2=full_y2,
                    confidence=conf, class_id=cls_id
                ))

    # Apply global NMS/WBF
    merged_detections = weighted_boxes_fusion(
        all_detections,
        iou_threshold=config.iou_threshold,
        conf_threshold=config.conf_threshold
    )

    # Sort by confidence and limit
    merged_detections = sorted(merged_detections, key=lambda d: d.confidence, reverse=True)
    merged_detections = merged_detections[:config.max_detections]

    return merged_detections


def load_ground_truth(label_path: Path, img_width: int, img_height: int) -> list[Detection]:
    """Load ground truth in pixel coordinates."""
    detections = []
    if label_path.exists():
        with open(label_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls_id = int(parts[0])
                    x_center = float(parts[1]) * img_width
                    y_center = float(parts[2]) * img_height
                    width = float(parts[3]) * img_width
                    height = float(parts[4]) * img_height

                    detections.append(Detection(
                        x1=x_center - width/2,
                        y1=y_center - height/2,
                        x2=x_center + width/2,
                        y2=y_center + height/2,
                        confidence=1.0,
                        class_id=cls_id
                    ))
    return detections


def visualize_detections(
    image_path: Path,
    detections: list[Detection],
    ground_truth: list[Detection],
    output_path: Path
):
    """Draw detections and ground truth on image with bold, prominent boxes."""
    img = Image.open(image_path).convert('RGB')
    draw = ImageDraw.Draw(img)

    # Try to load fonts - larger sizes for visibility
    try:
        font_large = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 36)
        font_medium = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 28)
        font_small = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 20)
    except:
        font_large = ImageFont.load_default()
        font_medium = font_large
        font_small = font_large

    # Bold box thickness
    GT_THICKNESS = 8       # Ground truth box thickness
    PRED_THICKNESS = 10    # Prediction box thickness

    # Draw ground truth (bright green with thick border)
    for gt in ground_truth:
        # Draw thick green box
        for i in range(GT_THICKNESS):
            draw.rectangle(
                [gt.x1 - i, gt.y1 - i, gt.x2 + i, gt.y2 + i],
                outline=(0, 255, 0)
            )
        # Draw label with background
        label = "GROUND TRUTH"
        label_y = gt.y1 - 35
        # Background rectangle for label
        draw.rectangle([gt.x1 - 2, label_y - 2, gt.x1 + 180, label_y + 24], fill=(0, 100, 0))
        draw.text((gt.x1, label_y), label, fill=(255, 255, 255), font=font_small)

    # Draw predictions (bright red/orange with thick border)
    for i, det in enumerate(detections):
        # Use bright colors - red for top prediction, orange for others
        if i == 0:
            color = (255, 50, 50)  # Bright red for top prediction
        else:
            color = (255, 165, 0)  # Orange for other predictions

        # Draw thick box
        for t in range(PRED_THICKNESS):
            draw.rectangle(
                [det.x1 - t, det.y1 - t, det.x2 + t, det.y2 + t],
                outline=color
            )

        # Draw label with background below the box
        label = f"#{i+1}: {det.confidence:.2f}"
        label_y = det.y2 + 8
        # Background rectangle for label
        draw.rectangle([det.x1 - 2, label_y - 2, det.x1 + 120, label_y + 24], fill=(150, 0, 0))
        draw.text((det.x1, label_y), label, fill=(255, 255, 255), font=font_small)

    # Add legend box in top-left corner with semi-transparent background
    legend_height = 120
    legend_width = 280
    # Draw legend background
    draw.rectangle([5, 5, legend_width, legend_height], fill=(0, 0, 0, 200), outline=(255, 255, 255))

    y = 15
    draw.text((15, y), f"Predictions: {len(detections)}", fill=(255, 50, 50), font=font_medium)
    y += 35
    draw.text((15, y), f"Ground Truth: {len(ground_truth)}", fill=(0, 255, 0), font=font_medium)

    # Compute IoU if we have predictions and ground truth
    if detections and ground_truth:
        best_iou = max(
            compute_iou(det, gt)
            for det in detections
            for gt in ground_truth
        )
        y += 35
        draw.text((15, y), f"Best IoU: {best_iou:.3f}", fill=(255, 255, 255), font=font_medium)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path, quality=95)


def evaluate_on_dataset(
    model,
    config: TiledInferenceConfig,
    split: str = "all"
) -> dict:
    """Evaluate tiled inference on dataset."""
    from ultralytics import YOLO

    # Collect images based on split
    image_label_pairs = []

    if split in ["all", "train"]:
        if TRAIN_IMAGES_DIR.exists():
            for img_path in TRAIN_IMAGES_DIR.glob("*.jpg"):
                label_path = TRAIN_LABELS_DIR / (img_path.stem + ".txt")
                image_label_pairs.append((img_path, label_path, "train"))

    if split in ["all", "valid"]:
        if VALID_IMAGES_DIR.exists():
            for img_path in VALID_IMAGES_DIR.glob("*.jpg"):
                label_path = VALID_LABELS_DIR / (img_path.stem + ".txt")
                image_label_pairs.append((img_path, label_path, "valid"))

    if split in ["all", "test"]:
        if TEST_IMAGES_DIR.exists():
            for img_path in TEST_IMAGES_DIR.glob("*.jpg"):
                label_path = TEST_LABELS_DIR / (img_path.stem + ".txt")
                image_label_pairs.append((img_path, label_path, "test"))

    print(f"Evaluating on {len(image_label_pairs)} images...")

    results = []
    total_iou = 0
    detected_count = 0

    total_time = 0
    for img_path, label_path, img_split in image_label_pairs:
        print(f"Processing: {img_path.name}", end="")

        # Get image dimensions
        with Image.open(img_path) as img:
            img_width, img_height = img.size

        # Run tiled inference with timing
        start_time = time.time()
        detections = run_tiled_inference(img_path, model, config)
        inference_time = time.time() - start_time
        total_time += inference_time
        print(f" - {inference_time:.2f}s")

        # Load ground truth
        ground_truth = load_ground_truth(label_path, img_width, img_height)

        # Compute best IoU
        best_iou = 0
        if detections and ground_truth:
            best_iou = max(
                compute_iou(det, gt)
                for det in detections
                for gt in ground_truth
            )

        detected = bool(best_iou >= 0.5)
        total_iou += best_iou
        if detected:
            detected_count += 1

        # Convert detections to serializable format
        predictions_data = [
            {
                "bbox": [float(d.x1), float(d.y1), float(d.x2), float(d.y2)],
                "confidence": float(d.confidence),
                "class_id": int(d.class_id),
                "center": [float(d.x_center), float(d.y_center)],
                "size": [float(d.width), float(d.height)]
            }
            for d in detections
        ]

        ground_truth_data = [
            {
                "bbox": [float(gt.x1), float(gt.y1), float(gt.x2), float(gt.y2)],
                "center": [float(gt.x_center), float(gt.y_center)],
                "size": [float(gt.width), float(gt.height)]
            }
            for gt in ground_truth
        ]

        result = {
            "image": img_path.name,
            "split": img_split,
            "image_size": [img_width, img_height],
            "inference_time_seconds": round(inference_time, 3),
            "num_predictions": len(detections),
            "num_ground_truth": len(ground_truth),
            "best_iou": float(best_iou),
            "detected": detected,
            "top_confidence": float(detections[0].confidence) if detections else 0.0,
            "predictions": predictions_data,
            "ground_truth": ground_truth_data
        }
        results.append(result)

        # Visualize
        output_path = OUTPUT_DIR / "visualizations" / f"{img_path.stem}_tiled.jpg"
        visualize_detections(img_path, detections, ground_truth, output_path)

    # Summary
    n_total = len(results)
    avg_iou = total_iou / n_total if n_total > 0 else 0
    detection_rate = detected_count / n_total if n_total > 0 else 0
    avg_time = total_time / n_total if n_total > 0 else 0
    times = [r["inference_time_seconds"] for r in results]

    summary = {
        "total_images": n_total,
        "detected": detected_count,
        "detection_rate": float(detection_rate),
        "avg_iou": float(avg_iou),
        "timing": {
            "total_time_seconds": round(total_time, 2),
            "avg_time_per_image_seconds": round(avg_time, 3),
            "min_time_seconds": round(min(times), 3) if times else 0,
            "max_time_seconds": round(max(times), 3) if times else 0
        },
        "config": {
            "tile_size": config.tile_size,
            "overlap": float(config.overlap),
            "conf_threshold": float(config.conf_threshold),
            "iou_threshold": float(config.iou_threshold)
        },
        "per_image": results
    }

    # Save results
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_DIR / "evaluation_results.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("TILED INFERENCE EVALUATION RESULTS")
    print("=" * 60)
    print(f"\nConfiguration:")
    print(f"  Tile Size: {config.tile_size}")
    print(f"  Overlap: {config.overlap * 100:.0f}%")
    print(f"  Conf Threshold: {config.conf_threshold}")
    print(f"  IoU Threshold: {config.iou_threshold}")
    print(f"\nResults:")
    print(f"  Total Images: {n_total}")
    print(f"  Detected (IoU >= 0.5): {detected_count}/{n_total} ({detection_rate*100:.1f}%)")
    print(f"  Average IoU: {avg_iou:.4f}")
    print(f"\nTiming:")
    print(f"  Total Time: {total_time:.2f}s")
    print(f"  Avg per Image: {avg_time:.3f}s ({1/avg_time:.1f} images/sec)" if avg_time > 0 else "  Avg per Image: N/A")
    print(f"  Min/Max: {min(times):.3f}s / {max(times):.3f}s" if times else "  Min/Max: N/A")
    print(f"\nVisualization saved to: {OUTPUT_DIR / 'visualizations'}")
    print(f"Results saved to: {OUTPUT_DIR / 'evaluation_results.json'}")

    return summary


def predict_single_image(
    image_path: Path,
    model,
    config: TiledInferenceConfig,
    visualize: bool = True
) -> list[Detection]:
    """Run tiled inference on a single image."""
    print(f"Running tiled inference on: {image_path}")

    detections = run_tiled_inference(image_path, model, config)

    print(f"\nFound {len(detections)} detection(s):")
    for i, det in enumerate(detections):
        print(f"  {i+1}. Confidence: {det.confidence:.3f}")
        print(f"      Position: ({det.x_center:.0f}, {det.y_center:.0f})")
        print(f"      Size: {det.width:.0f} x {det.height:.0f}")

    if visualize:
        output_path = OUTPUT_DIR / "single" / f"{image_path.stem}_tiled.jpg"

        # Try to load ground truth if exists
        # Check all possible label locations
        ground_truth = []
        for label_dir in [TEST_LABELS_DIR, TRAIN_LABELS_DIR, VALID_LABELS_DIR]:
            label_path = label_dir / (image_path.stem + ".txt")
            if label_path.exists():
                with Image.open(image_path) as img:
                    img_w, img_h = img.size
                ground_truth = load_ground_truth(label_path, img_w, img_h)
                break

        visualize_detections(image_path, detections, ground_truth, output_path)
        print(f"\nVisualization saved to: {output_path}")

    return detections


def main():
    parser = argparse.ArgumentParser(description="Tiled inference for Waldo detection")
    parser.add_argument("--image", type=str, help="Single image path")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate on dataset")
    parser.add_argument("--split", choices=["all", "train", "valid", "test"], default="all",
                        help="Dataset split to evaluate")
    parser.add_argument("--model", type=str, help="Model path (default: runs_tiled/waldo_tiled/weights/best.pt)")
    parser.add_argument("--tile-size", type=int, default=512, help="Tile size (must match training)")
    parser.add_argument("--overlap", type=float, default=0.25)
    parser.add_argument("--conf", type=float, default=0.1, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.5, help="NMS IoU threshold")

    args = parser.parse_args()

    # Load model
    from ultralytics import YOLO

    model_path = Path(args.model) if args.model else MODEL_PATH
    if not model_path.exists():
        print(f"Model not found at {model_path}")
        print("Please train first: python train_tiled_yolo.py")
        return

    print(f"Loading model from {model_path}")
    model = YOLO(model_path)

    config = TiledInferenceConfig(
        tile_size=args.tile_size,
        overlap=args.overlap,
        conf_threshold=args.conf,
        iou_threshold=args.iou
    )

    if args.image:
        predict_single_image(Path(args.image), model, config)
    elif args.evaluate:
        evaluate_on_dataset(model, config, split=args.split)
    else:
        print("Please specify --image or --evaluate")
        print("Examples:")
        print("  python tiled_inference.py --image path/to/image.jpg")
        print("  python tiled_inference.py --evaluate --split test")


if __name__ == "__main__":
    main()
