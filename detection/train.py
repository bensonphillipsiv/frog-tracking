"""Train YOLOv8 frog detector.

Usage:
    python train.py
    python train.py --epochs 200 --model yolov8s.pt
"""

import argparse
from pathlib import Path
from ultralytics import YOLO


def train(
    data_yaml: str = "data.yaml",
    model: str = "yolov8n.pt",
    epochs: int = 100,
    imgsz: int = 640,
    batch: int = 16,
    device: str = "",  # auto-detect
):
    """Train YOLOv8 model for frog detection.

    Args:
        data_yaml: Path to dataset configuration
        model: Pretrained model to start from (yolov8n/s/m/l/x)
        epochs: Number of training epochs
        imgsz: Input image size
        batch: Batch size
        device: Device to train on (cuda, mps, cpu, or auto)
    """
    data_path = Path(data_yaml).resolve()
    if not data_path.exists():
        raise ValueError(f"Data config not found: {data_path}")

    print(f"Training frog detector")
    print(f"  Model: {model}")
    print(f"  Data: {data_path}")
    print(f"  Epochs: {epochs}")

    # Load pretrained model
    yolo = YOLO(model)

    # Train
    results = yolo.train(
        data=str(data_path),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device if device else None,
        project="models",
        name="frog_detector",
        exist_ok=True,
        pretrained=True,
        verbose=True,
    )

    # Best model saved to models/frog_detector/weights/best.pt
    best_model = Path("models/frog_detector/weights/best.pt")
    print(f"\nTraining complete!")
    print(f"Best model: {best_model}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Train YOLOv8 frog detector")
    parser.add_argument("--data", default="data.yaml", help="Dataset config path")
    parser.add_argument("--model", default="yolov8n.pt", help="Pretrained model")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--device", default="", help="Device (cuda, mps, cpu)")
    args = parser.parse_args()

    train(
        data_yaml=args.data,
        model=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
    )


if __name__ == "__main__":
    main()
