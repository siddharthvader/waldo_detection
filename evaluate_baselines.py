"""
Baseline Evaluation Script

Compares:
1. Pretrained YOLOv8s (no fine-tuning)
2. YOLOv8s fine-tuned on full images (no tiling)
3. YOLOv8s fine-tuned on tiled images (our approach)

This demonstrates the value of tiling for small object detection.
"""

import json
import time
from pathlib import Path
from ultralytics import YOLO
from PIL import Image

BASE_DIR = Path(__file__).parent
DATASET_DIR = BASE_DIR / "waldo_dataset"
OUTPUT_DIR = BASE_DIR / "baseline_results"
OUTPUT_DIR.mkdir(exist_ok=True)


def load_ground_truth(label_path: Path, img_width: int, img_height: int) -> list:
    """Load ground truth boxes in pixel coordinates."""
    boxes = []
    if label_path.exists():
        with open(label_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    x_center = float(parts[1]) * img_width
                    y_center = float(parts[2]) * img_height
                    width = float(parts[3]) * img_width
                    height = float(parts[4]) * img_height
                    boxes.append({
                        "x1": x_center - width/2,
                        "y1": y_center - height/2,
                        "x2": x_center + width/2,
                        "y2": y_center + height/2
                    })
    return boxes


def compute_iou(box1: dict, box2: dict) -> float:
    """Compute IoU between two boxes."""
    ix1 = max(box1["x1"], box2["x1"])
    iy1 = max(box1["y1"], box2["y1"])
    ix2 = min(box1["x2"], box2["x2"])
    iy2 = min(box1["y2"], box2["y2"])

    inter_area = max(0, ix2 - ix1) * max(0, iy2 - iy1)

    box1_area = (box1["x2"] - box1["x1"]) * (box1["y2"] - box1["y1"])
    box2_area = (box2["x2"] - box2["x1"]) * (box2["y2"] - box2["y1"])
    union_area = box1_area + box2_area - inter_area

    if union_area <= 0:
        return 0
    return inter_area / union_area


def evaluate_model(model, model_name: str, conf_threshold: float = 0.1) -> dict:
    """Evaluate a model on the full dataset."""
    print(f"\n{'='*60}")
    print(f"Evaluating: {model_name}")
    print(f"{'='*60}")

    results = []
    total_time = 0
    detected_count = 0
    total_iou = 0

    # Collect all images
    splits = ["train", "valid", "test"]
    image_label_pairs = []

    for split in splits:
        img_dir = DATASET_DIR / split / "images"
        label_dir = DATASET_DIR / split / "labels"
        if img_dir.exists():
            for img_path in img_dir.glob("*.jpg"):
                label_path = label_dir / (img_path.stem + ".txt")
                image_label_pairs.append((img_path, label_path, split))

    print(f"Processing {len(image_label_pairs)} images...")

    for img_path, label_path, split in image_label_pairs:
        # Get image dimensions
        with Image.open(img_path) as img:
            img_width, img_height = img.size

        # Run inference with timing
        start_time = time.time()
        predictions = model.predict(
            str(img_path),
            conf=conf_threshold,
            verbose=False
        )
        inference_time = time.time() - start_time
        total_time += inference_time

        # Extract predictions
        pred_boxes = []
        for result in predictions:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0])
                pred_boxes.append({
                    "x1": float(x1), "y1": float(y1),
                    "x2": float(x2), "y2": float(y2),
                    "confidence": conf
                })

        # Load ground truth
        gt_boxes = load_ground_truth(label_path, img_width, img_height)

        # Compute best IoU
        best_iou = 0
        if pred_boxes and gt_boxes:
            for pred in pred_boxes:
                for gt in gt_boxes:
                    iou = compute_iou(pred, gt)
                    best_iou = max(best_iou, iou)

        detected = best_iou >= 0.5
        if detected:
            detected_count += 1
        total_iou += best_iou

        results.append({
            "image": img_path.name,
            "split": split,
            "num_predictions": len(pred_boxes),
            "num_ground_truth": len(gt_boxes),
            "best_iou": round(best_iou, 4),
            "detected": detected,
            "inference_time": round(inference_time, 3),
            "top_confidence": round(pred_boxes[0]["confidence"], 3) if pred_boxes else 0
        })

    n_total = len(results)
    detection_rate = detected_count / n_total if n_total > 0 else 0
    avg_iou = total_iou / n_total if n_total > 0 else 0
    avg_time = total_time / n_total if n_total > 0 else 0

    summary = {
        "model_name": model_name,
        "total_images": n_total,
        "detected": detected_count,
        "detection_rate": round(detection_rate, 4),
        "avg_iou": round(avg_iou, 4),
        "avg_time_seconds": round(avg_time, 3),
        "total_time_seconds": round(total_time, 2),
        "per_image": results
    }

    print(f"\nResults for {model_name}:")
    print(f"  Detection Rate: {detected_count}/{n_total} ({detection_rate*100:.1f}%)")
    print(f"  Average IoU: {avg_iou:.4f}")
    print(f"  Avg Time/Image: {avg_time:.3f}s")

    return summary


def evaluate_pretrained():
    """Evaluate pretrained YOLOv8s with no fine-tuning."""
    print("\n" + "="*60)
    print("BASELINE 1: Pretrained YOLOv8s (no fine-tuning)")
    print("="*60)

    model = YOLO("yolov8s.pt")
    results = evaluate_model(model, "pretrained_yolov8s", conf_threshold=0.1)

    # Save results
    with open(OUTPUT_DIR / "pretrained_results.json", "w") as f:
        json.dump(results, f, indent=2)

    return results


def train_and_evaluate_full_image():
    """Train YOLOv8s on full images (no tiling) and evaluate."""
    print("\n" + "="*60)
    print("BASELINE 2: YOLOv8s fine-tuned on full images (no tiling)")
    print("="*60)

    # Check if data.yaml exists
    data_yaml = DATASET_DIR / "data.yaml"
    if not data_yaml.exists():
        print(f"Creating data.yaml at {data_yaml}")
        yaml_content = f"""train: {DATASET_DIR / 'train' / 'images'}
val: {DATASET_DIR / 'valid' / 'images'}
test: {DATASET_DIR / 'test' / 'images'}

nc: 1
names: ['waldo']
"""
        with open(data_yaml, "w") as f:
            f.write(yaml_content)

    # Train on full images
    model = YOLO("yolov8s.pt")

    print("\nTraining on full images (this may take a while)...")
    model.train(
        data=str(data_yaml),
        epochs=100,
        batch=8,
        imgsz=1024,  # Larger size for full images
        patience=20,
        device="mps",
        project=str(BASE_DIR / "runs_fullimage"),
        name="waldo_fullimage",
        exist_ok=True,
        verbose=True,

        # Same augmentation settings as tiled training
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.3,
        degrees=5.0,
        translate=0.1,
        scale=0.3,
        flipud=0.0,
        fliplr=0.5,
        mosaic=0.5,
        mixup=0.0,
    )

    # Load best model and evaluate
    best_model_path = BASE_DIR / "runs_fullimage" / "waldo_fullimage" / "weights" / "best.pt"
    model = YOLO(best_model_path)

    results = evaluate_model(model, "fullimage_yolov8s", conf_threshold=0.1)

    # Save results
    with open(OUTPUT_DIR / "fullimage_results.json", "w") as f:
        json.dump(results, f, indent=2)

    return results


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrained", action="store_true", help="Evaluate pretrained only")
    parser.add_argument("--fullimage", action="store_true", help="Train and evaluate full image")
    parser.add_argument("--all", action="store_true", help="Run all baselines")
    args = parser.parse_args()

    if args.pretrained or args.all:
        evaluate_pretrained()

    if args.fullimage or args.all:
        train_and_evaluate_full_image()

    if not (args.pretrained or args.fullimage or args.all):
        print("Please specify --pretrained, --fullimage, or --all")


if __name__ == "__main__":
    main()
