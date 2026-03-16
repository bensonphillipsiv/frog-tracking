"""Test trained frog detector on images or video.

Usage:
    python test_detector.py ../models/frog_detector/weights/best.pt image.jpg
    python test_detector.py ../models/frog_detector/weights/best.pt video.mp4 --save
"""

import argparse
from pathlib import Path
from ultralytics import YOLO


def test_detector(model_path: str, source: str, save: bool = False, conf: float = 0.5):
    """Run inference with trained detector.

    Args:
        model_path: Path to trained model weights
        source: Image, video, or directory to run inference on
        save: Save annotated results
        conf: Confidence threshold
    """
    model_path = Path(model_path)
    if not model_path.exists():
        raise ValueError(f"Model not found: {model_path}")

    model = YOLO(str(model_path))

    results = model.predict(
        source=source,
        conf=conf,
        save=save,
        show=True,  # Display results
    )

    # Print detection summary
    for result in results:
        boxes = result.boxes
        print(f"\n{result.path}")
        print(f"  Detected {len(boxes)} frog(s)")
        for box in boxes:
            conf = box.conf.item()
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            print(f"    - frog @ ({x1:.0f}, {y1:.0f}) to ({x2:.0f}, {y2:.0f}), conf: {conf:.2f}")


def main():
    parser = argparse.ArgumentParser(description="Test frog detector")
    parser.add_argument("model", help="Path to trained model weights")
    parser.add_argument("source", help="Image, video, or directory")
    parser.add_argument("--save", action="store_true", help="Save annotated results")
    parser.add_argument("--conf", type=float, default=0.5, help="Confidence threshold")
    args = parser.parse_args()

    test_detector(args.model, args.source, args.save, args.conf)


if __name__ == "__main__":
    main()
