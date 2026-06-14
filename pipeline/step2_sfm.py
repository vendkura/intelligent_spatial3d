"""
Step 2: Structure-from-Motion (camera pose estimation).

Runs COLMAP on a directory of images, then converts the result to cameras.json
(OpenGL convention, world-from-camera 4x4 matrices).

Usage:
    python -m pipeline.step2_sfm --input data/input/sample_scene/ --output data/poses/
    python -m pipeline.step2_sfm --input data/input/sample_scene/ --output data/poses/ --method hloc
"""

import argparse
import logging
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pycolmap

from pipeline.config import POSES_DIR
from pipeline.utils.camera_utils import cam_from_world_to_transform_matrix
from pipeline.utils.io_utils import write_json, write_ply_points

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_sfm(
    image_dir: str,
    output_dir: str,
    method: str = "colmap",
    camera_model: str = "PINHOLE",
    exhaustive_matching: bool = True,
    gpu_index: int = 0,
) -> dict:
    """
    Estimate camera poses via SfM.

    Returns:
    {
        "poses_file":         path to cameras.json,
        "sparse_points_file": path to sparse_points.ply,
        "num_registered":     int,
        "num_points":         int,
        "num_input_images":   int,
    }
    """
    image_dir = Path(image_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if method == "colmap":
        recon = _run_colmap(image_dir, output_dir, camera_model, exhaustive_matching, gpu_index)
    elif method == "hloc":
        recon = _run_hloc(image_dir, output_dir, gpu_index)
    else:
        raise ValueError(f"Unknown SfM method: {method}. Choose 'colmap' or 'hloc'.")

    poses_file = output_dir / "cameras.json"
    sparse_ply = output_dir / "sparse_points.ply"

    cameras_json = _reconstruction_to_cameras_json(recon)
    write_json(poses_file, cameras_json)
    log.info("Wrote %s", poses_file)

    _export_sparse_points(recon, sparse_ply)
    log.info("Wrote %s", sparse_ply)

    num_registered = len(recon.images)
    num_points = len(recon.points3D)
    num_input = len(list(image_dir.glob("*.jpg")) + list(image_dir.glob("*.png")))

    if num_registered < 0.7 * num_input:
        log.warning(
            "Only %d / %d images registered (%.0f%%). "
            "Check image overlap — consecutive shots need ~60%% overlap.",
            num_registered, num_input, 100 * num_registered / max(num_input, 1)
        )

    log.info("Registered %d / %d images, %d 3D points", num_registered, num_input, num_points)

    return {
        "poses_file": str(poses_file),
        "sparse_points_file": str(sparse_ply),
        "num_registered": num_registered,
        "num_points": num_points,
        "num_input_images": num_input,
    }


# ---------------------------------------------------------------------------
# COLMAP backend
# ---------------------------------------------------------------------------

def _run_colmap(
    image_dir: Path,
    output_dir: Path,
    camera_model: str,
    exhaustive_matching: bool,
    gpu_index: int,
) -> pycolmap.Reconstruction:
    db_path = output_dir / "colmap_db" / "database.db"
    sparse_dir = output_dir / "colmap_db" / "sparse"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    sparse_dir.mkdir(parents=True, exist_ok=True)

    # Feature extraction
    # Note: COLMAP 4.x uses GPU automatically — use_gpu/gpu_index flags were removed
    log.info("COLMAP: extracting features...")
    _colmap_cmd([
        "feature_extractor",
        "--database_path", str(db_path),
        "--image_path", str(image_dir),
        "--ImageReader.camera_model", camera_model,
        "--ImageReader.single_camera", "1",
    ])

    # Matching
    matcher = "exhaustive_matcher" if exhaustive_matching else "sequential_matcher"
    log.info("COLMAP: matching features (%s)...", matcher)
    _colmap_cmd([
        matcher,
        "--database_path", str(db_path),
    ])

    # Incremental mapping
    log.info("COLMAP: running incremental mapper...")
    _colmap_cmd([
        "mapper",
        "--database_path", str(db_path),
        "--image_path", str(image_dir),
        "--output_path", str(sparse_dir),
    ])

    # Load the best reconstruction (model 0)
    model_dir = sparse_dir / "0"
    if not model_dir.exists():
        raise RuntimeError(
            "COLMAP mapper produced no reconstruction. "
            "Ensure images have sufficient overlap (~60%%) and distinct texture."
        )

    return pycolmap.Reconstruction(str(model_dir))


def _resolve_colmap_exe() -> str:
    """
    Find the colmap executable.
    Checks PATH first, then falls back to the known Windows install location.
    """
    # shutil.which respects the current process PATH
    found = shutil.which("colmap")
    if found:
        return found

    # Hard fallback for Windows where subprocess may not inherit session PATH
    fallback = Path("E:/PROGRAMS/COLMAP/bin/colmap.exe")
    if fallback.exists():
        return str(fallback)

    raise RuntimeError(
        "colmap executable not found. "
        "Ensure COLMAP is installed and E:\\PROGRAMS\\COLMAP\\bin is on your PATH."
    )


def _colmap_cmd(args: list[str]) -> None:
    """Run a COLMAP sub-command, streaming output to the logger."""
    colmap_exe = _resolve_colmap_exe()
    cmd = [colmap_exe] + args
    log.debug("Running: %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.stdout:
        for line in result.stdout.splitlines():
            log.debug("[colmap] %s", line)
    if result.returncode != 0:
        log.error("COLMAP stderr:\n%s", result.stderr)
        raise RuntimeError(f"COLMAP command failed (exit {result.returncode}): {' '.join(args[:2])}")


# ---------------------------------------------------------------------------
# hloc backend
# ---------------------------------------------------------------------------

def _run_hloc(image_dir: Path, output_dir: Path, gpu_index: int) -> pycolmap.Reconstruction:
    try:
        from hloc import extract_features, match_features, reconstruction
        from hloc.utils.base_model import dynamic_load
    except ImportError:
        raise ImportError(
            "hloc is not installed. Run:\n"
            "  pip install git+https://github.com/cvg/Hierarchical-Localization.git"
        )

    sfm_dir = output_dir / "hloc_sfm"
    sfm_dir.mkdir(parents=True, exist_ok=True)

    pairs_file = sfm_dir / "pairs.txt"
    features_file = sfm_dir / "features.h5"
    matches_file = sfm_dir / "matches.h5"

    feature_conf = extract_features.confs["superpoint_aachen"]
    matcher_conf = match_features.confs["superglue"]

    log.info("hloc: extracting SuperPoint features...")
    extract_features.main(feature_conf, image_dir, feature_path=features_file)

    log.info("hloc: generating image pairs...")
    from hloc.pairs_from_exhaustive import main as pairs_from_exhaustive
    pairs_from_exhaustive(pairs_file, image_list=list(image_dir.glob("*.jpg")))

    log.info("hloc: matching with SuperGlue...")
    match_features.main(matcher_conf, pairs_file, features=features_file, matches=matches_file)

    log.info("hloc: running incremental SfM...")
    recon = reconstruction.main(
        sfm_dir=sfm_dir,
        image_dir=image_dir,
        pairs=pairs_file,
        features=features_file,
        matches=matches_file,
    )

    return recon


# ---------------------------------------------------------------------------
# Output conversion
# ---------------------------------------------------------------------------

def _reconstruction_to_cameras_json(recon: pycolmap.Reconstruction) -> dict:
    """Convert a pycolmap Reconstruction to the cameras.json schema."""

    # Use the first camera's intrinsics (assumes single_camera=1)
    cam = next(iter(recon.cameras.values()))

    # pycolmap 0.4+ uses .params; order depends on model
    # For PINHOLE: [fx, fy, cx, cy]
    params = cam.params
    if cam.model.name == "PINHOLE":
        fx, fy, cx, cy = params[0], params[1], params[2], params[3]
    elif cam.model.name in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
        f = params[0]
        fx = fy = f
        cx, cy = params[1], params[2]
    else:
        # Generic fallback — focal length is first param
        fx = fy = params[0]
        cx, cy = cam.width / 2.0, cam.height / 2.0

    intrinsics = {
        "width": cam.width,
        "height": cam.height,
        "fx": float(fx),
        "fy": float(fy),
        "cx": float(cx),
        "cy": float(cy),
    }

    frames = []
    for image_id in sorted(recon.images.keys()):
        image = recon.images[image_id]
        pose = image.cam_from_world()                  # call as method in pycolmap 0.4+
        R = pose.rotation.matrix()                    # 3x3, cam-from-world
        t = pose.translation                          # (3,)
        T = cam_from_world_to_transform_matrix(R, t)  # 4x4, world-from-cam

        frames.append({
            "image_name": image.name,
            "transform_matrix": T.tolist(),
            "colmap_image_id": image_id,
        })

    return {
        "camera_model": cam.model.name,
        "intrinsics": intrinsics,
        "frames": frames,
    }


def _export_sparse_points(recon: pycolmap.Reconstruction, output_path: Path) -> None:
    """Export the sparse 3D point cloud as a PLY file."""
    pts, colors = [], []
    for pt in recon.points3D.values():
        pts.append(pt.xyz)
        colors.append(pt.color)

    if not pts:
        log.warning("No 3D points to export.")
        return

    write_ply_points(output_path, np.array(pts), np.array(colors))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args():
    parser = argparse.ArgumentParser(description="Step 2: Structure-from-Motion")
    parser.add_argument("--input", required=True, help="Directory of preprocessed images")
    parser.add_argument("--output", default=str(POSES_DIR), help="Output directory for poses")
    parser.add_argument("--method", default="colmap", choices=["colmap", "hloc"])
    parser.add_argument("--camera-model", default="PINHOLE")
    parser.add_argument("--sequential", action="store_true", help="Use sequential (not exhaustive) matching")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    result = run_sfm(
        image_dir=args.input,
        output_dir=args.output,
        method=args.method,
        camera_model=args.camera_model,
        exhaustive_matching=not args.sequential,
        gpu_index=args.gpu,
    )

    print(f"\nDone.")
    print(f"  Registered : {result['num_registered']} / {result['num_input_images']} images")
    print(f"  3D points  : {result['num_points']}")
    print(f"  Poses file : {result['poses_file']}")
    print(f"  Sparse PLY : {result['sparse_points_file']}")
