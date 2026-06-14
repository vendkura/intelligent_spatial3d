"""
Download the Mip-NeRF 360 'room' scene and copy its images into data/input/room/.

The full 360_v2.zip is ~4 GB but we stream it and extract only the room/ folder,
so disk usage is just the scene itself (~200 MB).

Usage:
    python scripts/download_sample_data.py
    python scripts/download_sample_data.py --scene kitchen
    python scripts/download_sample_data.py --list
"""

import argparse
import io
import shutil
import sys
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

PART1_URL = "http://storage.googleapis.com/gresearch/refraw360/360_v2.zip"
PART2_URL = "https://storage.googleapis.com/gresearch/refraw360/360_extra_scenes.zip"

# Which zip contains which scene
SCENE_SOURCES = {
    "room":     PART1_URL,
    "kitchen":  PART1_URL,
    "counter":  PART1_URL,
    "bonsai":   PART1_URL,
    "garden":   PART1_URL,
    "bicycle":  PART1_URL,
    "stump":    PART1_URL,
    "flowers":  PART2_URL,
    "treehill": PART2_URL,
}

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_INPUT = PROJECT_ROOT / "data" / "input"


def list_scenes():
    print("Available scenes:")
    for name, source in SCENE_SOURCES.items():
        tag = "part1" if source == PART1_URL else "part2"
        print(f"  {name:<12} ({tag})")


def download_scene(scene: str, force: bool = False) -> Path:
    if scene not in SCENE_SOURCES:
        print(f"Unknown scene '{scene}'. Run with --list to see options.")
        sys.exit(1)

    out_dir = DATA_INPUT / scene
    if out_dir.exists() and any(out_dir.iterdir()) and not force:
        print(f"Scene already exists at {out_dir}  (use --force to re-download)")
        return out_dir

    url = SCENE_SOURCES[scene]
    print(f"Downloading {scene} from {url}")
    print("(Streaming zip — only extracting the requested scene)\n")

    # Stream the zip into memory in chunks, writing to a temp buffer
    # We use a streaming approach: download chunk by chunk, feed to ZipFile
    # Python's zipfile requires seekable data, so we buffer to a BytesIO.
    # To avoid loading the full 4 GB, we use a smarter approach:
    # download with stream=True and write to a temp file on E: (same drive as project).

    tmp_zip = PROJECT_ROOT / f"_tmp_{scene}_download.zip"

    try:
        _stream_download(url, tmp_zip)
        _extract_scene(tmp_zip, scene, out_dir)
    finally:
        if tmp_zip.exists():
            tmp_zip.unlink()

    return out_dir


def _stream_download(url: str, dest: Path) -> None:
    """Stream a URL to a local file with a progress bar."""
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        desc = dest.name[:40]

        with open(dest, "wb") as f, tqdm(
            total=total,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=desc,
        ) as bar:
            for chunk in r.iter_content(chunk_size=1024 * 1024):  # 1 MB chunks
                f.write(chunk)
                bar.update(len(chunk))


def _extract_scene(zip_path: Path, scene: str, out_dir: Path) -> None:
    """Extract only the images for the given scene from the zip."""
    print(f"\nExtracting '{scene}' images...")
    out_dir.mkdir(parents=True, exist_ok=True)

    image_count = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        all_names = zf.namelist()

        # Find entries that look like images inside the scene folder
        # Mip-NeRF 360 structure: <scene>/images/ and <scene>/images_4/ etc.
        # We want the full-resolution images: <scene>/images/*.jpg
        target_prefix = None
        for name in all_names:
            parts = Path(name).parts
            if len(parts) >= 3 and parts[0] == scene and parts[1] == "images":
                target_prefix = f"{scene}/images/"
                break

        if target_prefix is None:
            # Try with a nested structure like 360_v2/room/images/
            for name in all_names:
                parts = Path(name).parts
                if len(parts) >= 4 and parts[1] == scene and parts[2] == "images":
                    target_prefix = f"{parts[0]}/{scene}/images/"
                    break

        if target_prefix is None:
            print(f"Could not find '{scene}/images/' inside the zip.")
            print("Zip top-level entries (first 20):")
            for n in all_names[:20]:
                print(f"  {n}")
            raise RuntimeError(f"Scene '{scene}' not found in zip.")

        print(f"Extracting from: {target_prefix}")

        for name in tqdm([n for n in all_names if n.startswith(target_prefix) and not n.endswith("/")]):
            filename = Path(name).name
            if not filename:
                continue
            dest_file = out_dir / filename
            with zf.open(name) as src, open(dest_file, "wb") as dst:
                shutil.copyfileobj(src, dst)
            image_count += 1

    print(f"\nExtracted {image_count} images to {out_dir}")

    if image_count == 0:
        raise RuntimeError("No images were extracted. Check the zip structure.")

    # Write a quick manifest note so step1 knows this came pre-validated
    (out_dir / "_source.txt").write_text(
        f"Mip-NeRF 360 scene: {scene}\nSource: {SCENE_SOURCES[scene]}\n"
    )


def main():
    parser = argparse.ArgumentParser(description="Download a Mip-NeRF 360 scene")
    parser.add_argument("--scene", default="room", help="Scene name (default: room)")
    parser.add_argument("--list", action="store_true", help="List available scenes")
    parser.add_argument("--force", action="store_true", help="Re-download even if exists")
    args = parser.parse_args()

    if args.list:
        list_scenes()
        return

    out_dir = download_scene(args.scene, force=args.force)
    print(f"\nDone. Images in: {out_dir}")
    print(f"\nNext step:")
    print(f"  python -m pipeline.step1_preprocess --input {out_dir} --scene-name {args.scene}")


if __name__ == "__main__":
    main()
