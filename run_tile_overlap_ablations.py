"""
Tile Size and Overlap Ablation Studies

Runs:
1. Tile size ablation: 256, 384, 512, 640, 768 (requires training each)
2. Overlap ablation: 0%, 12.5%, 25%, 37.5%, 50% (inference only)

Results and models are saved for later upload to HuggingFace.
"""

import json
import time
import shutil
import subprocess
from pathlib import Path
from datetime import datetime

from ultralytics import YOLO
from PIL import Image

BASE_DIR = Path(__file__).parent
RESULTS_DIR = BASE_DIR / "ablation_results"
MODELS_DIR = BASE_DIR / "ablation_models"  # For HuggingFace upload
RESULTS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

DATASET_DIR = BASE_DIR / "waldo_dataset"


def run_command(cmd: list, description: str) -> bool:
    """Run a command and return success status."""
    print(f"\n  Running: {description}")
    print(f"  Command: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  ERROR: {result.stderr[:500]}")
        return False
    return True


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


def generate_tile_grid(img_width: int, img_height: int, tile_size: int, overlap: float) -> list:
    """Generate tile positions for an image."""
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

    # Corner
    if img_width > tile_size and img_height > tile_size:
        corner = (img_width - tile_size, img_height - tile_size)
        if corner not in tiles:
            tiles.append(corner)

    return tiles


def run_tiled_inference(image_path: Path, model, tile_size: int, overlap: float, conf: float = 0.1):
    """Run tiled inference on an image."""
    img = Image.open(image_path).convert('RGB')
    img_width, img_height = img.size

    tiles = generate_tile_grid(img_width, img_height, tile_size, overlap)
    all_detections = []

    for tile_x, tile_y in tiles:
        tile = img.crop((tile_x, tile_y, tile_x + tile_size, tile_y + tile_size))

        results = model.predict(tile, conf=conf, verbose=False, imgsz=tile_size)

        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                confidence = float(box.conf[0])

                all_detections.append({
                    "x1": float(tile_x + x1),
                    "y1": float(tile_y + y1),
                    "x2": float(tile_x + x2),
                    "y2": float(tile_y + y2),
                    "confidence": confidence
                })

    # Simple NMS
    if not all_detections:
        return []

    all_detections = sorted(all_detections, key=lambda d: d["confidence"], reverse=True)
    keep = []

    while all_detections:
        best = all_detections.pop(0)
        keep.append(best)
        all_detections = [d for d in all_detections if compute_iou(best, d) < 0.5]

    return keep[:10]


def evaluate_model(model, tile_size: int, overlap: float, model_name: str) -> dict:
    """Evaluate a model with given tile_size and overlap."""

    results = []
    total_time = 0
    detected_count = 0
    total_iou = 0

    # Collect all images
    image_label_pairs = []
    for split in ["train", "valid", "test"]:
        img_dir = DATASET_DIR / split / "images"
        label_dir = DATASET_DIR / split / "labels"
        if img_dir.exists():
            for img_path in sorted(img_dir.glob("*.jpg")):
                label_path = label_dir / (img_path.stem + ".txt")
                image_label_pairs.append((img_path, label_path, split))

    print(f"  Evaluating on {len(image_label_pairs)} images...")

    for img_path, label_path, split in image_label_pairs:
        with Image.open(img_path) as img:
            img_width, img_height = img.size

        start_time = time.time()
        detections = run_tiled_inference(img_path, model, tile_size, overlap)
        inference_time = time.time() - start_time
        total_time += inference_time

        ground_truth = load_ground_truth(label_path, img_width, img_height)

        best_iou = 0
        if detections and ground_truth:
            for det in detections:
                for gt in ground_truth:
                    iou = compute_iou(det, gt)
                    best_iou = max(best_iou, iou)

        detected = bool(best_iou >= 0.5)
        if detected:
            detected_count += 1
        total_iou += best_iou

        results.append({
            "image": img_path.name,
            "split": split,
            "best_iou": float(best_iou),
            "detected": detected,
            "inference_time": round(inference_time, 3),
            "num_predictions": len(detections)
        })

    n_total = len(results)
    detection_rate = detected_count / n_total if n_total > 0 else 0
    avg_iou = total_iou / n_total if n_total > 0 else 0
    avg_time = total_time / n_total if n_total > 0 else 0

    return {
        "model_name": model_name,
        "tile_size": tile_size,
        "overlap": overlap,
        "total_images": n_total,
        "detected": detected_count,
        "detection_rate": round(detection_rate, 4),
        "avg_iou": round(avg_iou, 4),
        "avg_time_seconds": round(avg_time, 3),
        "per_image": results
    }


def run_tile_size_ablation():
    """Ablation 1: Effect of Tile Size"""
    print("\n" + "="*70)
    print("ABLATION 1: TILE SIZE")
    print("="*70)

    tile_sizes = [256, 384, 512, 640, 768]
    all_results = {}

    for tile_size in tile_sizes:
        print(f"\n{'='*70}")
        print(f"TILE SIZE: {tile_size}")
        print(f"{'='*70}")

        exp_start = time.time()

        # Step 1: Generate tiled dataset using subprocess
        print(f"\n[1/3] Generating tiled dataset with tile_size={tile_size}...")
        tiled_output_dir = BASE_DIR / f"waldo_tiled_{tile_size}"

        # Modify tile_dataset.py's output dir via a temp script
        gen_script = f'''
import sys
sys.path.insert(0, "{BASE_DIR}")
import tile_dataset

# Override globals
tile_dataset.OUTPUT_DIR = tile_dataset.Path("{tiled_output_dir}")
tile_dataset.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

config = tile_dataset.TileConfig(
    tile_size={tile_size},
    overlap=0.25,
    min_box_visible=0.3,
    neg_ratio=3,
    val_split=0.2
)
tile_dataset.generate_tiled_dataset(config)
'''
        exec(gen_script)

        # Step 2: Train model
        print(f"\n[2/3] Training YOLOv8s on {tile_size}x{tile_size} tiles...")
        model = YOLO("yolov8s.pt")

        model.train(
            data=str(tiled_output_dir / "data.yaml"),
            epochs=100,
            batch=8,
            imgsz=tile_size,
            patience=20,
            device="mps",
            project=str(RESULTS_DIR / "tile_size_models"),
            name=f"tile_{tile_size}",
            exist_ok=True,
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
            verbose=True
        )

        # Step 3: Evaluate
        print(f"\n[3/3] Evaluating with tiled inference...")
        best_model_path = RESULTS_DIR / "tile_size_models" / f"tile_{tile_size}" / "weights" / "best.pt"
        eval_model = YOLO(best_model_path)

        eval_results = evaluate_model(eval_model, tile_size, 0.25, f"tile_{tile_size}")

        exp_time = time.time() - exp_start
        eval_results["experiment_time_minutes"] = round(exp_time / 60, 1)

        all_results[tile_size] = eval_results

        # Copy best model for HuggingFace
        hf_model_path = MODELS_DIR / f"waldo_yolov8s_tile{tile_size}.pt"
        shutil.copy(best_model_path, hf_model_path)
        print(f"  Model saved to: {hf_model_path}")

        # Save intermediate results
        with open(RESULTS_DIR / "tile_size_ablation_results.json", "w") as f:
            json.dump(all_results, f, indent=2)

        print(f"\n  Results for tile_size={tile_size}:")
        print(f"    Detection Rate: {eval_results['detected']}/{eval_results['total_images']} ({eval_results['detection_rate']*100:.1f}%)")
        print(f"    Average IoU: {eval_results['avg_iou']:.4f}")
        print(f"    Avg Time/Image: {eval_results['avg_time_seconds']:.3f}s")

    # Summary table
    print("\n" + "="*70)
    print("TILE SIZE ABLATION SUMMARY")
    print("="*70)
    print(f"{'Tile Size':<12} {'Detection Rate':<18} {'Avg IoU':<12} {'Time/Image':<12}")
    print("-"*54)
    for ts in tile_sizes:
        r = all_results[ts]
        print(f"{ts:<12} {r['detection_rate']*100:>6.1f}% ({r['detected']}/{r['total_images']})   {r['avg_iou']:<12.4f} {r['avg_time_seconds']:<12.3f}s")

    return all_results


def run_overlap_ablation():
    """Ablation 2: Effect of Overlap (inference only with existing model)"""
    print("\n" + "="*70)
    print("ABLATION 2: OVERLAP PERCENTAGE")
    print("="*70)

    model_path = BASE_DIR / "runs_tiled" / "waldo_tiled" / "weights" / "best.pt"
    if not model_path.exists():
        print(f"ERROR: Model not found at {model_path}")
        return None

    model = YOLO(model_path)

    overlaps = [0.0, 0.125, 0.25, 0.375, 0.5]
    all_results = {}

    for overlap in overlaps:
        print(f"\n{'='*70}")
        print(f"OVERLAP: {overlap*100:.1f}%")
        print(f"{'='*70}")

        eval_results = evaluate_model(model, 512, overlap, f"overlap_{int(overlap*100)}")
        all_results[str(overlap)] = eval_results

        print(f"\n  Results for overlap={overlap*100:.1f}%:")
        print(f"    Detection Rate: {eval_results['detected']}/{eval_results['total_images']} ({eval_results['detection_rate']*100:.1f}%)")
        print(f"    Average IoU: {eval_results['avg_iou']:.4f}")
        print(f"    Avg Time/Image: {eval_results['avg_time_seconds']:.3f}s")

    with open(RESULTS_DIR / "overlap_ablation_results.json", "w") as f:
        json.dump(all_results, f, indent=2)

    # Summary table
    print("\n" + "="*70)
    print("OVERLAP ABLATION SUMMARY")
    print("="*70)
    print(f"{'Overlap':<12} {'Detection Rate':<18} {'Avg IoU':<12} {'Time/Image':<12}")
    print("-"*54)
    for ov in overlaps:
        r = all_results[str(ov)]
        print(f"{ov*100:>5.1f}%      {r['detection_rate']*100:>6.1f}% ({r['detected']}/{r['total_images']})   {r['avg_iou']:<12.4f} {r['avg_time_seconds']:<12.3f}s")

    return all_results


def main():
    print("="*70)
    print("WALDO DETECTION ABLATION STUDIES")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70)

    start_time = time.time()

    # Run ablations
    tile_results = run_tile_size_ablation()
    overlap_results = run_overlap_ablation()

    total_time = time.time() - start_time

    # Final summary
    print("\n" + "="*70)
    print("ALL ABLATIONS COMPLETE")
    print("="*70)
    print(f"Total time: {total_time/3600:.1f} hours")
    print(f"\nResults saved to: {RESULTS_DIR}")
    print(f"Models saved to: {MODELS_DIR}")

    # Create summary
    summary = {
        "completed": datetime.now().isoformat(),
        "total_time_hours": round(total_time/3600, 2),
        "tile_size_ablation": {
            str(ts): {
                "detection_rate": tile_results[ts]["detection_rate"],
                "avg_iou": tile_results[ts]["avg_iou"],
                "avg_time": tile_results[ts]["avg_time_seconds"]
            }
            for ts in tile_results
        },
        "overlap_ablation": {
            ov: {
                "detection_rate": overlap_results[ov]["detection_rate"],
                "avg_iou": overlap_results[ov]["avg_iou"],
                "avg_time": overlap_results[ov]["avg_time_seconds"]
            }
            for ov in overlap_results
        }
    }

    with open(RESULTS_DIR / "ablation_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSummary saved to: {RESULTS_DIR / 'ablation_summary.json'}")


if __name__ == "__main__":
    main()
