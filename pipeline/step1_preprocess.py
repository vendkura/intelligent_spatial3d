"""
Step 1: Image preprocessing.

Accepts a directory of images (JPG/PNG) or a video file.
Validates images, optionally extracts video frames, and writes a manifest.

Usage:
    python -m pipeline.step1_preprocess --input data/input/my_scene/ --scene-name my_scene
    python -m pipeline.step1_preprocess --input video.mp4 --scene-name my_scene
"""

import argparse
import json
import logging
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

try:
    import ffmpeg
    HAS_FFMPEG = True
except ImportError:
    HAS_FFMPEG = False

from pipeline.config import INPUT_DIR, DEFAULT_MAX_RESOLUTION, DEFAULT_MIN_RESOLUTION, DEFAULT_VIDEO_FPS

log = logging.getLogger(__name__)

VALID_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def preprocess_images(
    input_path: str,
    output_dir: str,
    scene_name: str,
    max_resolution: int = DEFAULT_MAX_RESOLUTION,
    min_resolution: int = DEFAULT_MIN_RESOLUTION,
    video_fps: float = DEFAULT_VIDEO_FPS,
    remove_duplicates: bool = False,
) -> dict:
    """
    Validate and prepare images for the pipeline.

    Returns a manifest dict:
    {
        "scene_name": str,
        "output_dir": str,
        "num_images": int,
        "images": [{"filename": str, "width": int, "height": int}],
        "skipped": int,
        "source": "images" | "video"
    }
    """
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if input_path.is_file() and input_path.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"}:
        log.info("Input is a video file — extracting frames at %.1f fps", video_fps)
        raw_images = _extract_video_frames(input_path, output_dir, video_fps)
        source = "video"
    elif input_path.is_dir():
        raw_images = _collect_images(input_path)
        source = "images"
    else:
        raise ValueError(f"Input must be a directory of images or a video file. Got: {input_path}")

    if not raw_images:
        raise RuntimeError(f"No images found in {input_path}")

    log.info("Found %d candidate images", len(raw_images))

    valid_images = []
    skipped = 0

    for img_path in tqdm(raw_images, desc="Validating images"):
        result = _validate_and_copy(img_path, output_dir, max_resolution, min_resolution, source == "video")
        if result:
            valid_images.append(result)
        else:
            skipped += 1

    if remove_duplicates:
        before = len(valid_images)
        valid_images = _remove_duplicates(valid_images, output_dir)
        removed = before - len(valid_images)
        log.info("Removed %d duplicate images", removed)

    if not valid_images:
        raise RuntimeError("No valid images remain after validation. Check resolution and readability.")

    manifest = {
        "scene_name": scene_name,
        "output_dir": str(output_dir),
        "num_images": len(valid_images),
        "images": valid_images,
        "skipped": skipped,
        "source": source,
    }

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    log.info("Manifest written to %s", manifest_path)
    log.info("Ready: %d images, skipped: %d", len(valid_images), skipped)

    return manifest


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _collect_images(directory: Path) -> list[Path]:
    images = []
    for p in sorted(directory.iterdir()):
        if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTS:
            images.append(p)
    return images


def _extract_video_frames(
    video_path: Path,
    output_dir: Path,
    fps: float,
) -> list[Path]:
    """Extract frames from a video using ffmpeg-python."""
    if not HAS_FFMPEG:
        raise RuntimeError(
            "ffmpeg-python is not installed. Run: pip install ffmpeg-python\n"
            "Also ensure ffmpeg binary is on PATH."
        )

    frames_dir = output_dir
    frames_dir.mkdir(parents=True, exist_ok=True)

    out_pattern = str(frames_dir / "frame_%04d.jpg")
    log.info("Extracting frames to %s at %s fps", frames_dir, fps)

    (
        ffmpeg
        .input(str(video_path))
        .filter("fps", fps=fps)
        .output(out_pattern, qscale=2)
        .overwrite_output()
        .run(quiet=True)
    )

    return sorted(frames_dir.glob("frame_*.jpg"))


def _validate_and_copy(
    img_path: Path,
    output_dir: Path,
    max_resolution: int,
    min_resolution: int,
    already_in_output: bool,
) -> dict | None:
    """
    Validate a single image. Resize if needed. Copy to output_dir.
    Returns image metadata dict or None if invalid.
    """
    img = cv2.imread(str(img_path))
    if img is None:
        log.warning("Cannot read image (skipping): %s", img_path)
        return None

    h, w = img.shape[:2]
    shortest = min(h, w)
    longest = max(h, w)

    if shortest < min_resolution:
        log.warning("Image too small (%dx%d, min %dpx shortest side), skipping: %s", w, h, min_resolution, img_path.name)
        return None

    dest_path = output_dir / img_path.name

    if longest > max_resolution:
        scale = max_resolution / longest
        new_w = int(w * scale)
        new_h = int(h * scale)
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        w, h = new_w, new_h
        cv2.imwrite(str(dest_path), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        log.debug("Resized %s → %dx%d", img_path.name, w, h)
    elif not already_in_output and dest_path != img_path:
        shutil.copy2(img_path, dest_path)

    return {"filename": img_path.name, "width": w, "height": h}


def _image_phash(img_path: Path, hash_size: int = 8) -> np.ndarray:
    """Compute a perceptual hash (pHash) for duplicate detection."""
    img = Image.open(img_path).convert("L").resize(
        (hash_size * 4, hash_size * 4), Image.LANCZOS
    )
    img_small = img.resize((hash_size, hash_size), Image.LANCZOS)
    pixels = np.array(img_small, dtype=float)
    mean = pixels.mean()
    return pixels > mean


def _remove_duplicates(images: list[dict], output_dir: Path, threshold: int = 10) -> list[dict]:
    """
    Remove near-duplicate images using perceptual hashing.
    threshold: max Hamming distance to consider two images duplicates.
    """
    hashes = []
    kept = []

    for meta in tqdm(images, desc="Deduplicating"):
        p = output_dir / meta["filename"]
        h = _image_phash(p)
        is_dup = False
        for existing_hash in hashes:
            distance = np.sum(h != existing_hash)
            if distance <= threshold:
                is_dup = True
                break
        if not is_dup:
            hashes.append(h)
            kept.append(meta)
        else:
            p.unlink(missing_ok=True)
            log.debug("Removed duplicate: %s", meta["filename"])

    return kept


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _parse_args():
    parser = argparse.ArgumentParser(description="Step 1: Preprocess images")
    parser.add_argument("--input", required=True, help="Path to image directory or video file")
    parser.add_argument("--output", default=None, help="Output directory (default: data/input/<scene-name>/)")
    parser.add_argument("--scene-name", default=None, help="Scene identifier (default: input directory name)")
    parser.add_argument("--max-resolution", type=int, default=DEFAULT_MAX_RESOLUTION)
    parser.add_argument("--min-resolution", type=int, default=DEFAULT_MIN_RESOLUTION)
    parser.add_argument("--video-fps", type=float, default=DEFAULT_VIDEO_FPS)
    parser.add_argument("--remove-duplicates", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    input_path = Path(args.input)
    scene_name = args.scene_name or input_path.stem
    output_dir = Path(args.output) if args.output else INPUT_DIR / scene_name

    manifest = preprocess_images(
        input_path=input_path,
        output_dir=output_dir,
        scene_name=scene_name,
        max_resolution=args.max_resolution,
        min_resolution=args.min_resolution,
        video_fps=args.video_fps,
        remove_duplicates=args.remove_duplicates,
    )

    print(f"\nDone. {manifest['num_images']} images ready in {manifest['output_dir']}")
    print(f"Skipped: {manifest['skipped']}")
    print(f"Manifest: {Path(manifest['output_dir']) / 'manifest.json'}")
