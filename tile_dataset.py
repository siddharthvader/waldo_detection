"""
Tile Dataset Generator for Where's Waldo

Generates overlapping tiles from full-page images for training YOLO
on small objects. Handles:
- Tile extraction with configurable size and overlap
- Ground truth box conversion to tile-local coordinates
- Hard negative tile generation
- Train/val split by original page (no leakage)
- Optional copy-paste augmentation

Usage:
    python tile_dataset.py --tile-size 1024 --overlap 0.25 --neg-ratio 3

"""

import os
import random
import shutil
from pathlib import Path
from dataclasses import dataclass
from typing import Optional
import argparse

import numpy as np
from PIL import Image, ImageFilter

# Configuration
BASE_DIR = Path(__file__).parent
SOURCE_DIR = BASE_DIR / "waldo_dataset"
OUTPUT_DIR = BASE_DIR / "waldo_tiled_dataset"


@dataclass
class TileConfig:
    tile_size: int = 512           # Tile dimensions (square) - 512 keeps Waldo ~7% of tile
    overlap: float = 0.25          # Overlap ratio between tiles
    min_box_visible: float = 0.30  # Minimum visible area to keep box
    neg_ratio: int = 3             # Negative tiles per positive tile
    val_split: float = 0.2         # Fraction of pages for validation
    edge_threshold: int = 50       # Edge density threshold for "busy" regions
    seed: int = 42


def load_yolo_labels(label_path: Path) -> list[tuple]:
    """Load YOLO format labels: class_id, x_center, y_center, width, height (normalized)."""
    boxes = []
    if label_path.exists():
        with open(label_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls_id = int(parts[0])
                    x_center = float(parts[1])
                    y_center = float(parts[2])
                    width = float(parts[3])
                    height = float(parts[4])
                    boxes.append((cls_id, x_center, y_center, width, height))
    return boxes


def save_yolo_labels(label_path: Path, boxes: list[tuple]):
    """Save YOLO format labels."""
    label_path.parent.mkdir(parents=True, exist_ok=True)
    with open(label_path, 'w') as f:
        for box in boxes:
            cls_id, x_center, y_center, width, height = box
            f.write(f"{cls_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")


def box_to_pixels(box: tuple, img_width: int, img_height: int) -> tuple:
    """Convert normalized YOLO box to pixel coordinates (x1, y1, x2, y2)."""
    cls_id, x_center, y_center, width, height = box
    x1 = (x_center - width / 2) * img_width
    y1 = (y_center - height / 2) * img_height
    x2 = (x_center + width / 2) * img_width
    y2 = (y_center + height / 2) * img_height
    return cls_id, x1, y1, x2, y2


def box_to_normalized(cls_id: int, x1: float, y1: float, x2: float, y2: float,
                      tile_size: int) -> tuple:
    """Convert pixel coordinates to normalized YOLO format for a tile."""
    x_center = (x1 + x2) / 2 / tile_size
    y_center = (y1 + y2) / 2 / tile_size
    width = (x2 - x1) / tile_size
    height = (y2 - y1) / tile_size
    return (cls_id, x_center, y_center, width, height)


def compute_box_intersection(box_pixels: tuple, tile_x: int, tile_y: int,
                              tile_size: int) -> Optional[tuple]:
    """
    Compute intersection of a box with a tile.
    Returns clipped box in tile-local pixel coordinates, or None if no intersection.
    """
    cls_id, x1, y1, x2, y2 = box_pixels

    # Tile bounds
    tx1, ty1 = tile_x, tile_y
    tx2, ty2 = tile_x + tile_size, tile_y + tile_size

    # Compute intersection
    ix1 = max(x1, tx1)
    iy1 = max(y1, ty1)
    ix2 = min(x2, tx2)
    iy2 = min(y2, ty2)

    # Check if valid intersection
    if ix1 >= ix2 or iy1 >= iy2:
        return None

    # Convert to tile-local coordinates
    local_x1 = ix1 - tile_x
    local_y1 = iy1 - tile_y
    local_x2 = ix2 - tile_x
    local_y2 = iy2 - tile_y

    return (cls_id, local_x1, local_y1, local_x2, local_y2)


def compute_visible_ratio(original_box: tuple, clipped_box: tuple) -> float:
    """Compute what fraction of the original box is visible in the clipped version."""
    _, ox1, oy1, ox2, oy2 = original_box
    _, cx1, cy1, cx2, cy2 = clipped_box

    original_area = (ox2 - ox1) * (oy2 - oy1)
    clipped_area = (cx2 - cx1) * (cy2 - cy1)

    if original_area <= 0:
        return 0
    return clipped_area / original_area


def compute_edge_density(img: Image.Image) -> float:
    """Compute edge density of an image region (higher = busier)."""
    gray = img.convert('L')
    edges = gray.filter(ImageFilter.FIND_EDGES)
    return np.array(edges).mean()


def extract_tiles_from_image(
    img_path: Path,
    label_path: Path,
    config: TileConfig
) -> tuple[list, list]:
    """
    Extract tiles from a single image.

    Returns:
        positive_tiles: List of (tile_img, tile_boxes, tile_info)
        negative_tiles: List of (tile_img, tile_info)
    """
    img = Image.open(img_path).convert('RGB')
    img_width, img_height = img.size

    # Load ground truth boxes
    boxes = load_yolo_labels(label_path)
    boxes_pixels = [box_to_pixels(b, img_width, img_height) for b in boxes]

    # Calculate stride
    stride = int(config.tile_size * (1 - config.overlap))

    # Generate tile grid
    positive_tiles = []
    negative_candidates = []

    tile_idx = 0
    for y in range(0, img_height - config.tile_size + 1, stride):
        for x in range(0, img_width - config.tile_size + 1, stride):
            # Extract tile
            tile = img.crop((x, y, x + config.tile_size, y + config.tile_size))

            # Check which boxes intersect this tile
            tile_boxes = []
            for box_px in boxes_pixels:
                clipped = compute_box_intersection(box_px, x, y, config.tile_size)
                if clipped is not None:
                    visible_ratio = compute_visible_ratio(box_px, clipped)
                    if visible_ratio >= config.min_box_visible:
                        # Convert to normalized coordinates
                        norm_box = box_to_normalized(
                            clipped[0], clipped[1], clipped[2], clipped[3], clipped[4],
                            config.tile_size
                        )
                        tile_boxes.append(norm_box)

            tile_info = {
                'source_image': img_path.name,
                'tile_x': x,
                'tile_y': y,
                'tile_idx': tile_idx
            }

            if tile_boxes:
                # Positive tile (contains Waldo)
                positive_tiles.append((tile, tile_boxes, tile_info))
            else:
                # Negative candidate
                edge_density = compute_edge_density(tile)
                negative_candidates.append((tile, tile_info, edge_density))

            tile_idx += 1

    # Also add edge tiles that might be missed
    # Right edge
    if img_width > config.tile_size:
        x = img_width - config.tile_size
        for y in range(0, img_height - config.tile_size + 1, stride):
            tile = img.crop((x, y, x + config.tile_size, y + config.tile_size))
            tile_boxes = []
            for box_px in boxes_pixels:
                clipped = compute_box_intersection(box_px, x, y, config.tile_size)
                if clipped is not None:
                    visible_ratio = compute_visible_ratio(box_px, clipped)
                    if visible_ratio >= config.min_box_visible:
                        norm_box = box_to_normalized(
                            clipped[0], clipped[1], clipped[2], clipped[3], clipped[4],
                            config.tile_size
                        )
                        tile_boxes.append(norm_box)

            tile_info = {'source_image': img_path.name, 'tile_x': x, 'tile_y': y, 'tile_idx': tile_idx}
            if tile_boxes:
                positive_tiles.append((tile, tile_boxes, tile_info))
            else:
                edge_density = compute_edge_density(tile)
                negative_candidates.append((tile, tile_info, edge_density))
            tile_idx += 1

    # Bottom edge
    if img_height > config.tile_size:
        y = img_height - config.tile_size
        for x in range(0, img_width - config.tile_size + 1, stride):
            tile = img.crop((x, y, x + config.tile_size, y + config.tile_size))
            tile_boxes = []
            for box_px in boxes_pixels:
                clipped = compute_box_intersection(box_px, x, y, config.tile_size)
                if clipped is not None:
                    visible_ratio = compute_visible_ratio(box_px, clipped)
                    if visible_ratio >= config.min_box_visible:
                        norm_box = box_to_normalized(
                            clipped[0], clipped[1], clipped[2], clipped[3], clipped[4],
                            config.tile_size
                        )
                        tile_boxes.append(norm_box)

            tile_info = {'source_image': img_path.name, 'tile_x': x, 'tile_y': y, 'tile_idx': tile_idx}
            if tile_boxes:
                positive_tiles.append((tile, tile_boxes, tile_info))
            else:
                edge_density = compute_edge_density(tile)
                negative_candidates.append((tile, tile_info, edge_density))
            tile_idx += 1

    # Select hard negatives (prefer busy regions)
    num_negatives = len(positive_tiles) * config.neg_ratio

    # Sort by edge density (descending) and take top candidates
    negative_candidates.sort(key=lambda x: x[2], reverse=True)

    # Mix: 70% high-density, 30% random
    n_high_density = int(num_negatives * 0.7)
    n_random = num_negatives - n_high_density

    selected_negatives = []
    if negative_candidates:
        # High density ones
        selected_negatives.extend(negative_candidates[:n_high_density])
        # Random ones from remainder
        remainder = negative_candidates[n_high_density:]
        if remainder:
            random.shuffle(remainder)
            selected_negatives.extend(remainder[:n_random])

    negative_tiles = [(t[0], t[1]) for t in selected_negatives]

    return positive_tiles, negative_tiles


def generate_tiled_dataset(config: TileConfig):
    """Generate the complete tiled dataset from source images."""
    random.seed(config.seed)
    np.random.seed(config.seed)

    # Collect all source images
    source_images = []
    for split in ['train', 'valid', 'test']:
        img_dir = SOURCE_DIR / split / 'images'
        label_dir = SOURCE_DIR / split / 'labels'
        if img_dir.exists():
            for img_path in img_dir.glob('*.jpg'):
                label_path = label_dir / (img_path.stem + '.txt')
                source_images.append((img_path, label_path, split))

    print(f"Found {len(source_images)} source images")

    # Shuffle and split pages into train/val
    random.shuffle(source_images)
    n_val = max(1, int(len(source_images) * config.val_split))
    val_pages = source_images[:n_val]
    train_pages = source_images[n_val:]

    print(f"Train pages: {len(train_pages)}, Val pages: {len(val_pages)}")

    # Create output directories
    output_train_img = OUTPUT_DIR / 'train' / 'images'
    output_train_lbl = OUTPUT_DIR / 'train' / 'labels'
    output_val_img = OUTPUT_DIR / 'valid' / 'images'
    output_val_lbl = OUTPUT_DIR / 'valid' / 'labels'

    for d in [output_train_img, output_train_lbl, output_val_img, output_val_lbl]:
        d.mkdir(parents=True, exist_ok=True)

    # Process each split
    stats = {'train': {'positive': 0, 'negative': 0}, 'valid': {'positive': 0, 'negative': 0}}

    for split_name, pages, img_dir, lbl_dir in [
        ('train', train_pages, output_train_img, output_train_lbl),
        ('valid', val_pages, output_val_img, output_val_lbl)
    ]:
        tile_counter = 0

        for img_path, label_path, orig_split in pages:
            print(f"Processing {img_path.name} -> {split_name}")

            positive_tiles, negative_tiles = extract_tiles_from_image(
                img_path, label_path, config
            )

            # Save positive tiles
            for tile_img, tile_boxes, tile_info in positive_tiles:
                tile_name = f"{img_path.stem}_tile{tile_counter:04d}"
                tile_img.save(img_dir / f"{tile_name}.jpg", quality=95)
                save_yolo_labels(lbl_dir / f"{tile_name}.txt", tile_boxes)
                tile_counter += 1
                stats[split_name]['positive'] += 1

            # Save negative tiles (empty label files)
            for tile_img, tile_info in negative_tiles:
                tile_name = f"{img_path.stem}_tile{tile_counter:04d}_neg"
                tile_img.save(img_dir / f"{tile_name}.jpg", quality=95)
                save_yolo_labels(lbl_dir / f"{tile_name}.txt", [])  # Empty labels
                tile_counter += 1
                stats[split_name]['negative'] += 1

    # Create data.yaml
    data_yaml = f"""# Waldo Tiled Dataset
# Generated with tile_size={config.tile_size}, overlap={config.overlap}

path: {OUTPUT_DIR}
train: train/images
val: valid/images

nc: 1
names: ['waldo']
"""

    with open(OUTPUT_DIR / 'data.yaml', 'w') as f:
        f.write(data_yaml)

    # Print summary
    print("\n" + "=" * 60)
    print("TILED DATASET GENERATION COMPLETE")
    print("=" * 60)
    print(f"\nConfiguration:")
    print(f"  Tile size: {config.tile_size}x{config.tile_size}")
    print(f"  Overlap: {config.overlap * 100:.0f}%")
    print(f"  Min box visible: {config.min_box_visible * 100:.0f}%")
    print(f"  Negative ratio: {config.neg_ratio}:1")
    print(f"\nDataset statistics:")
    print(f"  Train: {stats['train']['positive']} positive, {stats['train']['negative']} negative")
    print(f"  Valid: {stats['valid']['positive']} positive, {stats['valid']['negative']} negative")
    print(f"\nOutput: {OUTPUT_DIR}")
    print(f"Config: {OUTPUT_DIR / 'data.yaml'}")

    return stats


# ============================================================================
# Copy-Paste Augmentation
# ============================================================================

def extract_waldo_crops(config: TileConfig) -> list[tuple]:
    """Extract Waldo crops from all labeled images."""
    crops = []

    for split in ['train', 'valid', 'test']:
        img_dir = SOURCE_DIR / split / 'images'
        label_dir = SOURCE_DIR / split / 'labels'

        if not img_dir.exists():
            continue

        for img_path in img_dir.glob('*.jpg'):
            label_path = label_dir / (img_path.stem + '.txt')
            boxes = load_yolo_labels(label_path)

            if not boxes:
                continue

            img = Image.open(img_path).convert('RGB')
            img_w, img_h = img.size

            for box in boxes:
                cls_id, x_center, y_center, width, height = box

                # Convert to pixels with some padding
                pad = 0.1  # 10% padding
                x1 = int((x_center - width / 2 - width * pad) * img_w)
                y1 = int((y_center - height / 2 - height * pad) * img_h)
                x2 = int((x_center + width / 2 + width * pad) * img_w)
                y2 = int((y_center + height / 2 + height * pad) * img_h)

                # Clip to image bounds
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(img_w, x2)
                y2 = min(img_h, y2)

                if x2 > x1 and y2 > y1:
                    crop = img.crop((x1, y1, x2, y2))
                    crops.append((crop, img_path.stem))

    print(f"Extracted {len(crops)} Waldo crops")
    return crops


def apply_paste_augmentation(
    crop: Image.Image,
    target_tile: Image.Image,
    config: TileConfig
) -> tuple[Image.Image, tuple]:
    """
    Paste a Waldo crop onto a negative tile with augmentation.

    Returns:
        augmented_tile: PIL Image
        box: YOLO format box (cls_id, x_center, y_center, width, height)
    """
    tile_size = config.tile_size
    crop_w, crop_h = crop.size

    # Random scale (0.5x to 1.5x)
    scale = random.uniform(0.5, 1.5)
    new_w = int(crop_w * scale)
    new_h = int(crop_h * scale)

    # Ensure crop fits in tile
    max_size = int(tile_size * 0.3)  # Max 30% of tile
    if new_w > max_size or new_h > max_size:
        ratio = min(max_size / new_w, max_size / new_h)
        new_w = int(new_w * ratio)
        new_h = int(new_h * ratio)

    new_w = max(10, new_w)
    new_h = max(10, new_h)

    crop_resized = crop.resize((new_w, new_h), Image.BILINEAR)

    # Random rotation (-15 to 15 degrees)
    angle = random.uniform(-15, 15)
    crop_rotated = crop_resized.rotate(angle, expand=True, fillcolor=(128, 128, 128))
    rot_w, rot_h = crop_rotated.size

    # Random position
    max_x = tile_size - rot_w
    max_y = tile_size - rot_h
    if max_x <= 0 or max_y <= 0:
        # Crop too large, resize down
        ratio = min((tile_size - 10) / rot_w, (tile_size - 10) / rot_h)
        rot_w = int(rot_w * ratio)
        rot_h = int(rot_h * ratio)
        crop_rotated = crop_rotated.resize((rot_w, rot_h), Image.BILINEAR)
        max_x = tile_size - rot_w
        max_y = tile_size - rot_h

    paste_x = random.randint(0, max(0, max_x))
    paste_y = random.randint(0, max(0, max_y))

    # Create augmented tile
    augmented = target_tile.copy()

    # Optional: slight blur on the crop edges for blending
    if random.random() < 0.5:
        crop_rotated = crop_rotated.filter(ImageFilter.GaussianBlur(radius=0.5))

    # Paste (simple paste, could use alpha blending for better results)
    augmented.paste(crop_rotated, (paste_x, paste_y))

    # Optional: add noise
    if random.random() < 0.3:
        arr = np.array(augmented, dtype=np.float32)
        noise = np.random.normal(0, 5, arr.shape)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        augmented = Image.fromarray(arr)

    # Compute box
    x_center = (paste_x + rot_w / 2) / tile_size
    y_center = (paste_y + rot_h / 2) / tile_size
    width = rot_w / tile_size
    height = rot_h / tile_size

    box = (0, x_center, y_center, width, height)

    return augmented, box


def generate_copypaste_tiles(config: TileConfig, num_tiles: int = 500):
    """Generate additional positive tiles using copy-paste augmentation."""
    print("\n" + "=" * 60)
    print("GENERATING COPY-PASTE AUGMENTED TILES")
    print("=" * 60)

    # Extract Waldo crops
    crops = extract_waldo_crops(config)
    if not crops:
        print("No Waldo crops found!")
        return

    # Get negative tiles from training set
    neg_img_dir = OUTPUT_DIR / 'train' / 'images'
    neg_tiles = [p for p in neg_img_dir.glob('*_neg.jpg')]
    print(f"Found {len(neg_tiles)} negative tiles for backgrounds")

    if not neg_tiles:
        print("No negative tiles found! Run generate_tiled_dataset first.")
        return

    # Output directory for augmented tiles
    aug_img_dir = OUTPUT_DIR / 'train' / 'images'
    aug_lbl_dir = OUTPUT_DIR / 'train' / 'labels'

    generated = 0
    for i in range(num_tiles):
        # Random crop and background
        crop, crop_source = random.choice(crops)
        bg_path = random.choice(neg_tiles)
        bg_tile = Image.open(bg_path).convert('RGB')

        # Apply augmentation
        aug_tile, box = apply_paste_augmentation(crop, bg_tile, config)

        # Save
        tile_name = f"copypaste_{i:04d}"
        aug_tile.save(aug_img_dir / f"{tile_name}.jpg", quality=95)
        save_yolo_labels(aug_lbl_dir / f"{tile_name}.txt", [box])
        generated += 1

        if (i + 1) % 100 == 0:
            print(f"Generated {i + 1}/{num_tiles} augmented tiles")

    print(f"\nGenerated {generated} copy-paste augmented tiles")


def main():
    parser = argparse.ArgumentParser(description="Generate tiled dataset for Waldo detection")
    parser.add_argument("--tile-size", type=int, default=512, help="Tile size in pixels (512 recommended for Waldo)")
    parser.add_argument("--overlap", type=float, default=0.25, help="Overlap ratio (0-1)")
    parser.add_argument("--min-visible", type=float, default=0.30, help="Min box visible ratio")
    parser.add_argument("--neg-ratio", type=int, default=3, help="Negative:Positive tile ratio")
    parser.add_argument("--val-split", type=float, default=0.2, help="Validation split ratio")
    parser.add_argument("--copypaste", type=int, default=0, help="Number of copy-paste augmented tiles (0 to skip)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    args = parser.parse_args()

    config = TileConfig(
        tile_size=args.tile_size,
        overlap=args.overlap,
        min_box_visible=args.min_visible,
        neg_ratio=args.neg_ratio,
        val_split=args.val_split,
        seed=args.seed
    )

    # Clean output directory if exists
    if OUTPUT_DIR.exists():
        print(f"Removing existing output directory: {OUTPUT_DIR}")
        shutil.rmtree(OUTPUT_DIR)

    # Generate tiled dataset
    generate_tiled_dataset(config)

    # Optional copy-paste augmentation
    if args.copypaste > 0:
        generate_copypaste_tiles(config, args.copypaste)


if __name__ == "__main__":
    main()
