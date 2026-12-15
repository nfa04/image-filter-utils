import argparse
from pathlib import Path
import shutil
import cv2
import numpy as np
from PIL import Image
import pillow_heif

pillow_heif.register_heif_opener()

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic", ".heif"}
VIDEO_EXTENSIONS = {".mp4", ".mov"}

# Presets: (dark_pixel_value, min_dark_ratio)
AGGRESSION_PRESETS = {
    "low": (18, 0.93),     # Conservative: only near-pure-black snaps (default)
    "medium": (30, 0.85),  # Moderate: previous default
    "high": (45, 0.78),    # Aggressive: catches dim lighting and large text blocks
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Move mostly-black image and video snaps into a separate subfolder."
    )
    parser.add_argument(
        "-s", "--source",
        type=Path,
        default=Path("./snaps"),
        help="Folder containing your snaps (default: ./snaps)",
    )
    parser.add_argument(
        "-d", "--dest",
        type=Path,
        default=None,
        help="Destination folder for detected dark files (default: <source>/detected_dark)",
    )
    parser.add_argument(
        "-a", "--aggression",
        choices=["low", "medium", "high"],
        default="low",
        help="How aggressively to flag dark snaps: low, medium, or high (default: low)",
    )
    parser.add_argument(
        "-t", "--threshold",
        type=int,
        default=None,
        help="Override pixel darkness cutoff from 0 (pure black) to 255 (white)",
    )
    parser.add_argument(
        "-r", "--ratio",
        type=float,
        default=None,
        help="Override minimum dark pixel ratio (e.g., 0.92 or 92 for 92%%)",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=8,
        help="Number of evenly spaced frames checked per video (default: 8)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview which files would be moved without actually moving them",
    )
    return parser.parse_args()


def is_image_mostly_black(image_path: Path, dark_thresh: int, min_ratio: float) -> tuple[bool, float]:
    with Image.open(image_path) as img:
        gray = img.convert("L")
        gray.thumbnail((512, 512))
        pixels = np.asarray(gray)

    dark_ratio = float(np.mean(pixels < dark_thresh))
    return dark_ratio >= min_ratio, dark_ratio


def is_video_mostly_black(
    video_path: Path, dark_thresh: int, min_ratio: float, num_samples: int = 8
) -> tuple[bool, float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Could not open video file")

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            raise ValueError("Video has no readable frames")

        sample_count = min(num_samples, total_frames)
        frame_indices = np.linspace(0, total_frames - 1, num=sample_count, dtype=int)

        ratios: list[float] = []
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            max_dim = max(gray.shape)
            if max_dim > 512:
                scale = 512 / max_dim
                gray = cv2.resize(
                    gray,
                    (int(gray.shape[1] * scale), int(gray.shape[0] * scale)),
                    interpolation=cv2.INTER_AREA,
                )
            ratios.append(float(np.mean(gray < dark_thresh)))

        if not ratios:
            raise ValueError("No video frames could be decoded")

        avg_dark_ratio = float(np.mean(ratios))
        return avg_dark_ratio >= min_ratio, avg_dark_ratio
    finally:
        cap.release()


def get_unique_destination(dest_dir: Path, filename: str) -> Path:
    target = dest_dir / filename
    if not target.exists():
        return target

    stem = Path(filename).stem
    suffix = Path(filename).suffix
    counter = 1
    while True:
        candidate = dest_dir / f"{stem}_{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def main() -> None:
    args = parse_args()

    source_dir: Path = args.source
    if not source_dir.is_dir():
        print(f"[ERROR] Source directory does not exist: {source_dir}")
        return

    dest_dir: Path = args.dest if args.dest is not None else source_dir / "detected_dark"

    preset_thresh, preset_ratio = AGGRESSION_PRESETS[args.aggression]
    dark_thresh = args.threshold if args.threshold is not None else preset_thresh

    if args.ratio is not None:
        # Allow passing either 0.92 or 92
        min_ratio = args.ratio / 100.0 if args.ratio > 1.0 else args.ratio
    else:
        min_ratio = preset_ratio

    print(
        f"Scanning '{source_dir}' -> '{dest_dir}' "
        f"(aggression={args.aggression}, threshold<{dark_thresh}, min_ratio>={min_ratio:.0%})\n"
    )

    if not args.dry_run:
        dest_dir.mkdir(parents=True, exist_ok=True)

    moved_count = 0
    for file_path in source_dir.iterdir():
        if not file_path.is_file():
            continue

        ext = file_path.suffix.lower()
        if ext not in IMAGE_EXTENSIONS and ext not in VIDEO_EXTENSIONS:
            continue

        try:
            if ext in IMAGE_EXTENSIONS:
                is_dark, ratio = is_image_mostly_black(file_path, dark_thresh, min_ratio)
                media_type = "IMG"
            else:
                is_dark, ratio = is_video_mostly_black(file_path, dark_thresh, min_ratio, args.samples)
                media_type = "VID"

            if is_dark:
                moved_count += 1
                if args.dry_run:
                    print(f"[FLAGGED:{media_type}] {file_path.name} ({ratio:.1%} dark)")
                else:
                    target_path = get_unique_destination(dest_dir, file_path.name)
                    shutil.move(str(file_path), str(target_path))
                    print(f"[MOVED:{media_type}] {file_path.name} ({ratio:.1%} dark)")
        except Exception as e:
            print(f"[ERROR] Could not process {file_path.name}: {e}")

    if args.dry_run:
        print(f"\nDry run complete. {moved_count} files would be moved.")
    else:
        print(f"\nDone. Moved {moved_count} files to '{dest_dir}'.")


if __name__ == "__main__":
    main()
