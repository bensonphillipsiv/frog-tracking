"""Prepare dataset for YOLO training by splitting into train/val sets.

Usage:
    python prepare_dataset.py --val-split 0.2
"""

import argparse
import random
import shutil
from pathlib import Path


def prepare_dataset(data_dir: str, val_split: float = 0.2, seed: int = 42):
    """Split labeled data into train and val sets.

    Expects:
        data_dir/images/*.jpg
        data_dir/labels/*.txt (YOLO format)

    Creates:
        data_dir/train/images/
        data_dir/train/labels/
        data_dir/val/images/
        data_dir/val/labels/
    """
    data_dir = Path(data_dir)
    images_dir = data_dir / "images"
    labels_dir = data_dir / "labels"

    if not images_dir.exists():
        raise ValueError(f"Images directory not found: {images_dir}")

    # Find all labeled images (images that have corresponding label files)
    image_files = list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png"))
    labeled_images = []

    for img_path in image_files:
        label_path = labels_dir / f"{img_path.stem}.txt"
        if label_path.exists():
            labeled_images.append(img_path)

    if not labeled_images:
        print("No labeled images found. Label your images first.")
        print(f"Expected: images in {images_dir}")
        print(f"Expected: YOLO labels in {labels_dir}")
        return

    print(f"Found {len(labeled_images)} labeled images")

    # Shuffle and split
    random.seed(seed)
    random.shuffle(labeled_images)
    split_idx = int(len(labeled_images) * (1 - val_split))
    train_images = labeled_images[:split_idx]
    val_images = labeled_images[split_idx:]

    print(f"Train: {len(train_images)}, Val: {len(val_images)}")

    # Create directories
    for split, images in [("train", train_images), ("val", val_images)]:
        split_img_dir = data_dir / split / "images"
        split_lbl_dir = data_dir / split / "labels"
        split_img_dir.mkdir(parents=True, exist_ok=True)
        split_lbl_dir.mkdir(parents=True, exist_ok=True)

        for img_path in images:
            label_path = labels_dir / f"{img_path.stem}.txt"
            shutil.copy(img_path, split_img_dir / img_path.name)
            shutil.copy(label_path, split_lbl_dir / label_path.name)

    print(f"Dataset prepared in {data_dir}/train and {data_dir}/val")

    # Update data.yaml paths
    data_yaml = data_dir.parent / "data.yaml"
    if data_yaml.exists():
        content = data_yaml.read_text()
        content = content.replace("train: images", "train: train/images")
        content = content.replace("val: images", "val: val/images")
        data_yaml.write_text(content)
        print(f"Updated {data_yaml}")


def main():
    parser = argparse.ArgumentParser(description="Prepare dataset for YOLO training")
    parser.add_argument("--data-dir", "-d", default="../data", help="Data directory")
    parser.add_argument("--val-split", "-v", type=float, default=0.2, help="Validation split ratio")
    args = parser.parse_args()

    prepare_dataset(args.data_dir, args.val_split)


if __name__ == "__main__":
    main()
