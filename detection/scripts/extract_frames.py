"""Extract frames from video for labeling.

Usage:
    python extract_frames.py input_video.mp4 --output ../data/images --interval 30
"""

import argparse
import cv2
from pathlib import Path


def extract_frames(video_path: str, output_dir: str, interval: int = 30) -> int:
    """Extract frames from video at specified interval.

    Args:
        video_path: Path to input video file
        output_dir: Directory to save extracted frames
        interval: Extract every Nth frame (default: 30, ~1 per second at 30fps)

    Returns:
        Number of frames extracted
    """
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video: {video_path.name}")
    print(f"FPS: {fps:.1f}, Total frames: {total_frames}")
    print(f"Extracting every {interval} frames (~{fps/interval:.1f} per second)")

    frame_count = 0
    saved_count = 0
    video_name = video_path.stem

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % interval == 0:
            output_path = output_dir / f"{video_name}_{frame_count:06d}.jpg"
            cv2.imwrite(str(output_path), frame)
            saved_count += 1

        frame_count += 1

    cap.release()
    print(f"Extracted {saved_count} frames to {output_dir}")
    return saved_count


def main():
    parser = argparse.ArgumentParser(description="Extract frames from video for labeling")
    parser.add_argument("video", help="Path to input video file")
    parser.add_argument("--output", "-o", default="../data/images", help="Output directory")
    parser.add_argument("--interval", "-i", type=int, default=30, help="Extract every Nth frame")
    args = parser.parse_args()

    extract_frames(args.video, args.output, args.interval)


if __name__ == "__main__":
    main()
