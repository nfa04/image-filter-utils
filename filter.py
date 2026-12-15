import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
import threading
import cv2
import numpy as np
from PIL import Image
import pillow_heif

pillow_heif.register_heif_opener()

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic", ".heif"}
VIDEO_EXTENSIONS = {".mp4", ".mov"}
ALL_FILTERS = ["dark", "white", "solid", "screenshots", "blurry", "low-res", "duplicates"]

# Precomputed 8-bit popcount lookup table for ultra-fast vectorized Hamming distance
POPCOUNT_TABLE = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

# Normalized (shorter_side, longer_side) pixel resolutions for iOS and Android devices
PHONE_RESOLUTIONS = {
    # iPhone
    (640, 1136),   # SE (1st gen) / 5s
    (750, 1334),   # 6 / 7 / 8 / SE (2nd & 3rd gen)
    (828, 1792),   # XR / 11
    (1080, 1920),  # 6+ / 7+ / 8+ & standard 1080p Android
    (1080, 2340),  # 12 mini / 13 mini & Android FHD+
    (1125, 2436),  # X / XS / 11 Pro
    (1170, 2532),  # 12 / 12 Pro / 13 / 13 Pro / 14
    (1179, 2556),  # 14 Pro / 15 / 15 Pro / 16
    (1206, 2622),  # 16 Pro / 17 / 17 Pro
    (1242, 2208),  # Plus models (render resolution)
    (1242, 2688),  # XS Max / 11 Pro Max
    (1260, 2736),  # 17 Air
    (1284, 2778),  # 12 Pro Max / 13 Pro Max / 14 Plus
    (1290, 2796),  # 14 Pro Max / 15 Plus / 15 Pro Max / 16 Plus
    (1320, 2868),  # 16 Pro Max / 17 Pro Max
    # Android (Pixel, Samsung Galaxy, OnePlus, etc.)
    (720, 1280),
    (720, 1520),
    (720, 1560),
    (720, 1600),
    (720, 1612),
    (720, 1640),
    (1080, 2160),
    (1080, 2220),
    (1080, 2240),
    (1080, 2280),
    (1080, 2316),
    (1080, 2376),
    (1080, 2400),
    (1080, 2408),
    (1080, 2412),
    (1080, 2424),
    (1080, 2460),
    (1080, 2520),
    (1080, 2640),  # Galaxy Z Flip
    (1220, 2712),
    (1260, 2800),
    (1280, 2856),  # Pixel 9 Pro / 10 Pro
    (1344, 2992),  # Pixel 8 Pro / 9 Pro XL / 10 Pro XL
    (1440, 2560),
    (1440, 2880),
    (1440, 2960),
    (1440, 3040),
    (1440, 3088),
    (1440, 3120),
    (1440, 3168),
    (1440, 3200),
}

# Presets per aggression level: low (conservative), medium (balanced), high (broad)
PRESETS = {
    "low": {
        "dark_thresh": 18,
        "white_thresh": 237,
        "pixel_ratio": 0.93,
        "solid_spread": 10.0,
        "ui_peak_ratio": 0.20,
        "require_exact_res": True,
        "blur_cutoff": 25.0,
        "min_dim": 400,
        "max_hash_dist": 2,   # Exact duplicates & re-saved copies (0-2 bit difference)
    },
    "medium": {
        "dark_thresh": 30,
        "white_thresh": 225,
        "pixel_ratio": 0.85,
        "solid_spread": 20.0,
        "ui_peak_ratio": 0.10,
        "require_exact_res": False,
        "blur_cutoff": 55.0,
        "min_dim": 600,
        "max_hash_dist": 5,   # Near-identical burst photos & minor crops (<=5 bits)
    },
    "high": {
        "dark_thresh": 45,
        "white_thresh": 210,
        "pixel_ratio": 0.78,
        "solid_spread": 32.0,
        "ui_peak_ratio": 0.05,
        "require_exact_res": False,
        "blur_cutoff": 95.0,
        "min_dim": 800,
        "max_hash_dist": 9,   # Broader burst sequences & visually similar shots (<=9 bits)
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="High-speed batch filter for large image and video archives."
    )
    parser.add_argument(
        "-m", "--mode",
        nargs="+",
        choices=ALL_FILTERS + ["all"],
        default=["dark"],
        help="Filters: dark, white, solid, screenshots, blurry, low-res, duplicates, or all",
    )
    parser.add_argument(
        "-s", "--source",
        type=Path,
        default=Path("./snaps"),
        help="Folder containing your media (default: ./snaps)",
    )
    parser.add_argument(
        "-d", "--dest",
        type=Path,
        default=None,
        help="Base output folder (default: <source>/detected_<filter>)",
    )
    parser.add_argument(
        "-R", "--recursive",
        action="store_true",
        help="Scan all nested subfolders inside --source",
    )
    parser.add_argument(
        "-a", "--aggression",
        choices=["low", "medium", "high"],
        default="low",
        help="Sensitivity preset: low, medium, or high (default: low)",
    )
    parser.add_argument(
        "-w", "--workers",
        type=int,
        default=8,
        help="Parallel worker threads for scanning large folders (default: 8)",
    )
    parser.add_argument(
        "-t", "--threshold",
        type=int,
        default=None,
        help="Override brightness cutoff (0-255) for dark (<) or white (>) mode",
    )
    parser.add_argument(
        "-r", "--ratio",
        type=float,
        default=None,
        help="Override dark/white pixel ratio (e.g., 0.92 or 92 for 92%%)",
    )
    parser.add_argument(
        "--hash-dist",
        type=int,
        default=None,
        help="Override max dHash Hamming distance (0-64) for duplicates mode (0 = exact only)",
    )
    parser.add_argument(
        "--ui-peak",
        type=float,
        default=None,
        help="Override UI histogram spike prominence ratio for screenshots mode",
    )
    parser.add_argument(
        "--blur-cutoff",
        type=float,
        default=None,
        help="Override sharpness cutoff for blurry mode (lower = only flag worse blur)",
    )
    parser.add_argument(
        "--solid-spread",
        type=float,
        default=None,
        help="Override max color spread for solid-background mode (lower = stricter)",
    )
    parser.add_argument(
        "--min-dim",
        type=int,
        default=None,
        help="Override minimum longest-side pixel dimension for low-res mode",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=6,
        help="Evenly spaced frames checked per video (default: 6)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview matches without moving any files",
    )
    parser.add_argument(
        "--undo",
        action="store_true",
        help="Restore all files moved during the last run using move_log.json",
    )
    return parser.parse_args()


def compute_dhash(gray: np.ndarray) -> int:
    """Compute a 64-bit perceptual difference hash (dHash) from a grayscale array."""
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    packed = np.packbits(diff.ravel()).view(np.uint64)[0]
    return int(packed)


def compute_ui_peak_prominence(hist: list[int]) -> float:
    """Measure sharp, isolated histogram spikes characteristic of flat digital UI surfaces."""
    total_pixels = sum(hist)
    if total_pixels == 0:
        return 0.0

    prominences: list[float] = []
    for i in range(256):
        left = hist[i - 1] if i > 0 else 0
        right = hist[i + 1] if i < 255 else 0
        prom = hist[i] - 0.5 * (left + right)
        if prom > 0:
            prominences.append(prom)

    top5_prominence = sum(sorted(prominences, reverse=True)[:5])
    return top5_prominence / total_pixels


def check_screenshot(
    orig_w: int, orig_h: int, hist: list[int], cfg: dict
) -> tuple[bool, str]:
    short_side, long_side = min(orig_w, orig_h), max(orig_w, orig_h)
    if short_side == 0:
        return False, ""

    exact_res = (short_side, long_side) in PHONE_RESOLUTIONS
    aspect = long_side / short_side
    phone_aspect = 1.75 <= aspect <= 2.35

    if cfg["require_exact_res"] and not exact_res:
        return False, ""
    if not exact_res and not phone_aspect:
        return False, ""

    peak_prom = compute_ui_peak_prominence(hist)
    required_prom = cfg["ui_peak_ratio"] if exact_res else cfg["ui_peak_ratio"] * 2.5

    if peak_prom >= required_prom:
        res_tag = "exact res" if exact_res else "phone aspect"
        return True, f"{orig_w}x{orig_h} ({res_tag}, {peak_prom:.1%} UI spike)"

    return False, ""


def analyze_frame(
    rgb: np.ndarray,
    orig_w: int,
    orig_h: int,
    single_filters: list[str],
    cfg: dict,
    hist: list[int] | None = None,
    need_hash: bool = False,
) -> tuple[str | None, str, int | None]:
    """Evaluate single-file filters and optionally compute 64-bit dHash."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    dhash = compute_dhash(gray) if need_hash else None

    if "low-res" in single_filters:
        if max(orig_w, orig_h) < cfg["min_dim"]:
            return "low-res", f"{orig_w}x{orig_h}px", dhash

    if "dark" in single_filters:
        dark_ratio = float(np.mean(gray < cfg["dark_thresh"]))
        if dark_ratio >= cfg["pixel_ratio"]:
            return "dark", f"{dark_ratio:.1%} dark", dhash

    if "white" in single_filters:
        white_ratio = float(np.mean(gray > cfg["white_thresh"]))
        if white_ratio >= cfg["pixel_ratio"]:
            return "white", f"{white_ratio:.1%} white", dhash

    if "solid" in single_filters:
        p10, p75 = np.percentile(rgb, [10, 75], axis=(0, 1))
        max_channel_spread = float(np.max(p75 - p10))
        if max_channel_spread <= cfg["solid_spread"]:
            return "solid", f"color spread {max_channel_spread:.1f}", dhash

    if "screenshots" in single_filters and hist is not None:
        is_ss, detail = check_screenshot(orig_w, orig_h, hist, cfg)
        if is_ss:
            return "screenshots", detail, dhash

    if "blurry" in single_filters:
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if sharpness < cfg["blur_cutoff"]:
            return "blurry", f"sharpness {sharpness:.1f}", dhash

    return None, "", dhash


def inspect_image(
    image_path: Path, single_filters: list[str], cfg: dict, need_hash: bool
) -> tuple[str | None, str, int | None, int]:
    with Image.open(image_path) as img:
        orig_w, orig_h = img.size
        pixel_area = orig_w * orig_h

        if single_filters == ["low-res"] and not need_hash:
            label, detail, dhash = analyze_frame(
                np.zeros((1, 1, 3), dtype=np.uint8), orig_w, orig_h, single_filters, cfg
            )
            return label, detail, dhash, pixel_area

        hist = img.convert("L").histogram() if "screenshots" in single_filters else None

        rgb_img = img.convert("RGB")
        rgb_img.thumbnail((512, 512))
        rgb = np.asarray(rgb_img)

    label, detail, dhash = analyze_frame(
        rgb, orig_w, orig_h, single_filters, cfg, hist=hist, need_hash=need_hash
    )
    return label, detail, dhash, pixel_area


def inspect_video(
    video_path: Path, single_filters: list[str], cfg: dict, num_samples: int, need_hash: bool
) -> tuple[str | None, str, int | None, int]:
    video_filters = [f for f in single_filters if f != "screenshots"]
    if not video_filters and not need_hash:
        return None, "", None, 0

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Could not open video")

    try:
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        pixel_area = orig_w * orig_h

        if video_filters == ["low-res"] and not need_hash and max(orig_w, orig_h) < cfg["min_dim"]:
            return "low-res", f"{orig_w}x{orig_h}px", None, pixel_area

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            raise ValueError("No readable frames")

        sample_count = min(num_samples, total_frames)
        indices = np.linspace(0, total_frames - 1, num=sample_count, dtype=int)

        votes: dict[str, list[str]] = {}
        frame_hashes: list[int] = []
        decoded = 0

        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue

            decoded += 1
            h, w = bgr.shape[:2]
            if max(w, h) > 512:
                scale = 512 / max(w, h)
                bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            label, detail, dhash = analyze_frame(
                rgb, orig_w, orig_h, video_filters, cfg, need_hash=need_hash
            )
            if dhash is not None:
                frame_hashes.append(dhash)
            if label:
                votes.setdefault(label, []).append(detail)

        if decoded == 0:
            raise ValueError("Could not decode frames")

        rep_hash = frame_hashes[len(frame_hashes) // 2] if frame_hashes else None

        for f_name in video_filters:
            hits = votes.get(f_name, [])
            if len(hits) >= max(1, int(decoded * 0.75)):
                return f_name, hits[0], rep_hash, pixel_area

        return None, "", rep_hash, pixel_area
    finally:
        cap.release()


def inspect_file(
    file_path: Path, single_filters: list[str], cfg: dict, num_samples: int, need_hash: bool
) -> tuple[Path, str, str | None, str, int | None, int, int, str | None]:
    ext = file_path.suffix.lower()
    try:
        file_size = file_path.stat().st_size
        if ext in IMAGE_EXTENSIONS:
            label, detail, dhash, area = inspect_image(file_path, single_filters, cfg, need_hash)
            return file_path, "IMG", label, detail, dhash, area, file_size, None
        else:
            label, detail, dhash, area = inspect_video(
                file_path, single_filters, cfg, num_samples, need_hash
            )
            return file_path, "VID", label, detail, dhash, area, file_size, None
    except Exception as exc:
        return file_path, "ERR", None, "", None, 0, 0, str(exc)


def find_duplicate_matches(
    candidates: list[dict], max_dist: int
) -> list[tuple[dict, dict, int]]:
    """
    Group items by perceptual dHash (within max_dist Hamming bits) using vectorized NumPy
    operations, keep the highest-resolution / largest item per cluster, and return
    (duplicate_item, kept_item, hamming_distance) pairs to move.
    """
    if len(candidates) < 2:
        return []

    # Map unique uint64 hashes to candidate indices
    hash_to_indices: dict[int, list[int]] = {}
    for idx, item in enumerate(candidates):
        hash_to_indices.setdefault(item["dhash"], []).append(idx)

    unique_hashes = list(hash_to_indices.keys())
    num_unique = len(unique_hashes)

    # Disjoint-set (Union-Find) over unique hashes
    parent = list(range(num_unique))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # Track minimum Hamming distance to the cluster representative for reporting
    min_dist_to_match: dict[int, int] = {h: 0 for h in unique_hashes}

    if max_dist > 0 and num_unique > 1:
        hash_arr = np.array(unique_hashes, dtype=np.uint64)
        for i in range(num_unique - 1):
            tail = hash_arr[i + 1 :]
            xor = tail ^ hash_arr[i]
            dists = POPCOUNT_TABLE[xor.view(np.uint8)].reshape(-1, 8).sum(axis=1)
            matches = np.nonzero(dists <= max_dist)[0]
            for offset in matches:
                j = i + 1 + int(offset)
                union(i, j)
                d = int(dists[offset])
                h_j = unique_hashes[j]
                if h_j not in min_dist_to_match or d < min_dist_to_match[h_j]:
                    min_dist_to_match[h_j] = d

    # Group candidate indices by connected component
    clusters: dict[int, list[int]] = {}
    for u_idx, h_val in enumerate(unique_hashes):
        root = find(u_idx)
        clusters.setdefault(root, []).extend(hash_to_indices[h_val])

    to_move: list[tuple[dict, dict, int]] = []
    for member_indices in clusters.values():
        if len(member_indices) < 2:
            continue

        # Keep the largest resolution, then largest byte size, then earliest path
        members = [candidates[i] for i in member_indices]
        members.sort(key=lambda m: (-m["area"], -m["size"], str(m["path"])))
        keeper = members[0]

        for dup in members[1:]:
            if dup["dhash"] == keeper["dhash"]:
                dist = 0
            else:
                xor_val = np.array([dup["dhash"] ^ keeper["dhash"]], dtype=np.uint64)
                dist = int(POPCOUNT_TABLE[xor_val.view(np.uint8)].sum())
                if dist > max_dist:
                    dist = min_dist_to_match.get(dup["dhash"], max_dist)
            to_move.append((dup, keeper, dist))

    return to_move


def get_unique_destination(dest_dir: Path, filename: str) -> Path:
    target = dest_dir / filename
    if not target.exists():
        return target
    stem, suffix = Path(filename).stem, Path(filename).suffix
    counter = 1
    while True:
        candidate = dest_dir / f"{stem}_{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def undo_last_run(source_dir: Path) -> None:
    log_path = source_dir / "move_log.json"
    if not log_path.exists():
        print(f"[ERROR] No move_log.json found in '{source_dir}'. Nothing to undo.")
        return

    entries = json.loads(log_path.read_text(encoding="utf-8"))
    restored = 0
    for item in reversed(entries):
        src = Path(item["moved_to"])
        orig = Path(item["original"])
        if src.exists():
            orig.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(orig))
            restored += 1

    log_path.unlink()
    print(f"Undo complete. Restored {restored} files to their original locations.")


def collect_media_files(source_dir: Path, recursive: bool, excluded_roots: set[Path]) -> list[Path]:
    iterator = source_dir.rglob("*") if recursive else source_dir.iterdir()
    files: list[Path] = []
    resolved_excludes = {p.resolve() for p in excluded_roots}

    for p in iterator:
        if not p.is_file():
            continue
        if p.suffix.lower() not in IMAGE_EXTENSIONS and p.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        resolved_parents = {parent.resolve() for parent in p.parents}
        if resolved_parents & resolved_excludes:
            continue
        if any(part.startswith("detected_") for part in p.relative_to(source_dir).parts[:-1]):
            continue
        files.append(p)

    return files


def main() -> None:
    args = parse_args()
    source_dir: Path = args.source

    if args.undo:
        undo_last_run(source_dir)
        return

    if not source_dir.is_dir():
        print(f"[ERROR] Source folder not found: {source_dir}")
        return

    active_filters = ALL_FILTERS if "all" in args.mode else list(dict.fromkeys(args.mode))
    single_filters = [f for f in active_filters if f != "duplicates"]
    run_duplicates = "duplicates" in active_filters

    cfg = dict(PRESETS[args.aggression])

    if args.threshold is not None:
        cfg["dark_thresh"] = args.threshold
        cfg["white_thresh"] = args.threshold
    if args.ratio is not None:
        cfg["pixel_ratio"] = args.ratio / 100.0 if args.ratio > 1.0 else args.ratio
    if args.hash_dist is not None:
        cfg["max_hash_dist"] = max(0, min(64, args.hash_dist))
    if args.ui_peak is not None:
        cfg["ui_peak_ratio"] = args.ui_peak / 100.0 if args.ui_peak > 1.0 else args.ui_peak
    if args.blur_cutoff is not None:
        cfg["blur_cutoff"] = args.blur_cutoff
    if args.solid_spread is not None:
        cfg["solid_spread"] = args.solid_spread
    if args.min_dim is not None:
        cfg["min_dim"] = args.min_dim

    dest_map = {
        f: (args.dest / f"detected_{f}" if args.dest else source_dir / f"detected_{f}")
        for f in active_filters
    }

    files = collect_media_files(source_dir, args.recursive, set(dest_map.values()))
    total = len(files)
    print(
        f"Found {total} media files in '{source_dir}' "
        f"[filters={','.join(active_filters)} | aggression={args.aggression} | workers={args.workers}]\n"
    )
    if total == 0:
        return

    move_lock = threading.Lock()
    move_records: list[dict[str, str]] = []
    counts_by_filter = {f: 0 for f in active_filters}
    hash_pools: dict[str, list[dict]] = {"IMG": [], "VID": []}
    errors = 0

    def execute_move(file_path: Path, media_type: str, filter_name: str, detail: str, prefix: str = "") -> None:
        with move_lock:
            counts_by_filter[filter_name] += 1
            tag = f"{media_type}:{filter_name.upper()}"
            if args.dry_run:
                print(f"{prefix}[FLAGGED:{tag}] {file_path.name} ({detail})")
            else:
                target_dir = dest_map[filter_name]
                target_dir.mkdir(parents=True, exist_ok=True)
                target_path = get_unique_destination(target_dir, file_path.name)
                shutil.move(str(file_path), str(target_path))
                move_records.append(
                    {"original": str(file_path.resolve()), "moved_to": str(target_path.resolve())}
                )
                print(f"{prefix}[MOVED:{tag}] {file_path.name} ({detail})")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(inspect_file, f, single_filters, cfg, args.samples, run_duplicates)
            for f in files
        ]

        for idx, future in enumerate(as_completed(futures), start=1):
            file_path, media_type, matched_filter, detail, dhash, area, file_size, err = future.result()

            if err:
                errors += 1
                print(f"[{idx}/{total}] [ERROR] {file_path.name}: {err}")
                continue

            if matched_filter:
                execute_move(file_path, media_type, matched_filter, detail, prefix=f"[{idx}/{total}] ")
            elif run_duplicates and dhash is not None:
                hash_pools[media_type].append(
                    {
                        "path": file_path,
                        "media_type": media_type,
                        "dhash": dhash,
                        "area": area,
                        "size": file_size,
                    }
                )

    if run_duplicates:
        print(f"\nClustering perceptual hashes (max Hamming distance <= {cfg['max_hash_dist']})...")
        for media_type in ("IMG", "VID"):
            dup_pairs = find_duplicate_matches(hash_pools[media_type], cfg["max_hash_dist"])
            for dup_item, keeper_item, dist in dup_pairs:
                similarity_note = (
                    f"exact match of {keeper_item['path'].name}"
                    if dist == 0
                    else f"diff {dist}/64 bits, similar to {keeper_item['path'].name}"
                )
                execute_move(dup_item["path"], media_type, "duplicates", similarity_note)

    if not args.dry_run and move_records:
        log_path = source_dir / "move_log.json"
        existing = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else []
        existing.extend(move_records)
        log_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")

    action_word = "Would move" if args.dry_run else "Moved"
    breakdown = ", ".join(f"{k}: {v}" for k, v in counts_by_filter.items())
    print(f"\nDone. {action_word} {sum(counts_by_filter.values())} of {total} files ({breakdown}). Errors: {errors}.")


if __name__ == "__main__":
    main()