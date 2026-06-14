"""
Step 3b: 3D Semantic Fusion.

Projects 2D detections into 3D space using camera poses and sparse point cloud depth,
clusters multi-view observations, and writes spatial_index.json.

Usage:
    python -m pipeline.step3b_fusion \
        --cameras data/poses/cameras.json \
        --semantics data/semantic_2d \
        --sparse data/poses/sparse_points.ply \
        --output data/output/spatial_index.json
"""

import argparse
import json
import logging
from pathlib import Path
from collections import defaultdict

import numpy as np
from scipy.spatial import KDTree

from pipeline.config import OUTPUT_DIR, POSES_DIR, SEMANTIC_2D_DIR
from pipeline.utils.camera_utils import pixel_to_ray, triangulate_point, find_depth_along_ray
from pipeline.utils.io_utils import read_json, write_json

log = logging.getLogger(__name__)

OBJECT_CATEGORIES = {
    "door": "architectural", "window": "architectural", "wall": "architectural",
    "floor": "architectural", "ceiling": "architectural", "stairs": "architectural",
    "chair": "furniture", "table": "furniture", "desk": "furniture",
    "sofa": "furniture", "bed": "furniture", "shelf": "furniture",
    "cabinet": "furniture",
    "monitor": "equipment", "lamp": "equipment", "oven": "equipment",
    "refrigerator": "equipment", "sink": "equipment", "toilet": "equipment",
    "plant": "decor",
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def fuse_semantics(
    cameras_json: str,
    semantic_dir: str,
    sparse_ply: str,
    output_path: str,
    min_views: int = 2,
    clustering_eps: float = 0.5,
    relationship_radius: float = 3.0,
) -> dict:
    """
    Fuse 2D detections into 3D positions and write spatial_index.json.

    Returns the spatial_index dict.
    """
    cameras_json = Path(cameras_json)
    semantic_dir = Path(semantic_dir)
    sparse_ply   = Path(sparse_ply)
    output_path  = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Load inputs
    log.info("Loading camera poses...")
    cameras = read_json(cameras_json)
    intrinsics = cameras["intrinsics"]
    frames_by_name = {f["image_name"]: f for f in cameras["frames"]}
    log.info("  %d camera frames loaded", len(frames_by_name))

    log.info("Loading sparse point cloud...")
    sparse_points = _load_ply_points(sparse_ply)
    log.info("  %d sparse points loaded", len(sparse_points))

    log.info("Loading semantic annotations...")
    sem_files = sorted(semantic_dir.glob("*.json"))
    sem_files = [f for f in sem_files if f.name != "summary.json"]
    log.info("  %d annotation files found", len(sem_files))

    # Group all detections by label
    # label → list of (pixel, intrinsics, extrinsics, confidence, image_name, det_id)
    detections_by_label: dict[str, list] = defaultdict(list)

    for sem_file in sem_files:
        ann = read_json(sem_file)
        image_name = ann["image_name"]

        if image_name not in frames_by_name:
            log.debug("No camera pose for %s, skipping", image_name)
            continue

        extrinsics = np.array(frames_by_name[image_name]["transform_matrix"])

        for det in ann["detections"]:
            pixel = np.array(det["centroid_2d"])
            detections_by_label[det["label"]].append({
                "pixel":      pixel,
                "intrinsics": intrinsics,
                "extrinsics": extrinsics,
                "confidence": det["confidence"],
                "image_name": image_name,
                "det_id":     det["id"],
            })

    log.info("Labels found: %s", sorted(detections_by_label.keys()))

    # Lift each detection to 3D
    all_observations: dict[str, list] = {}   # label → list of 3D points
    for label, dets in detections_by_label.items():
        pts_3d = _lift_detections_to_3d(dets, sparse_points, intrinsics)
        if pts_3d:
            all_observations[label] = pts_3d
            log.debug("  %s: %d 3D observations from %d detections", label, len(pts_3d), len(dets))

    # Cluster observations into objects
    objects = []
    obj_counter = 1

    for label, observations in all_observations.items():
        clusters = _dbscan_cluster(observations, eps=clustering_eps, min_samples=min_views)
        log.debug("  %s: %d clusters from %d observations", label, len(clusters), len(observations))

        for cluster in clusters:
            pts   = np.array([o["point_3d"] for o in cluster])
            confs = np.array([o["confidence"] for o in cluster])

            centroid  = pts.mean(axis=0)
            mean_conf = float(confs.mean())
            num_views = len(set(o["image_name"] for o in cluster))

            objects.append({
                "id":          f"obj_{obj_counter:03d}",
                "label":       label,
                "category":    OBJECT_CATEGORIES.get(label, "other"),
                "position_3d": [round(float(x), 4) for x in centroid],
                "confidence":  round(mean_conf, 4),
                "num_views":   num_views,
                "source_detections": [
                    {"image": o["image_name"], "detection_id": o["det_id"]}
                    for o in cluster
                ],
                "estimated_size": None,
            })
            obj_counter += 1

    log.info("Total objects after clustering: %d", len(objects))

    # Spatial relationships
    relationships = _build_relationships(objects, radius=relationship_radius)
    log.info("Spatial relationships: %d pairs within %.1fm", len(relationships), relationship_radius)

    # Scene bounds
    if objects:
        all_positions = np.array([o["position_3d"] for o in objects])
        scene_min = all_positions.min(axis=0).tolist()
        scene_max = all_positions.max(axis=0).tolist()
    else:
        scene_min = [0, 0, 0]
        scene_max = [0, 0, 0]

    # Category stats
    cat_counts: dict[str, int] = defaultdict(int)
    for obj in objects:
        cat_counts[obj["category"]] += 1

    spatial_index = {
        "scene_id":    cameras_json.parent.name,
        "scene_bounds": {
            "min": [round(x, 3) for x in scene_min],
            "max": [round(x, 3) for x in scene_max],
        },
        "coordinate_system": "opengl_y_up",
        "objects":    objects,
        "spatial_relationships": relationships,
        "statistics": {
            "total_objects":        len(objects),
            "total_images_processed": len(sem_files),
            "categories":           dict(cat_counts),
        },
    }

    write_json(output_path, spatial_index)
    log.info("spatial_index.json written to %s", output_path)

    return spatial_index


# ---------------------------------------------------------------------------
# 3D lifting
# ---------------------------------------------------------------------------

def _lift_detections_to_3d(
    dets: list[dict],
    sparse_points: np.ndarray,
    intrinsics: dict,
) -> list[dict]:
    """
    For each detection, cast a ray and find the 3D point.

    Strategy (in order of preference):
    1. Multi-view triangulation if the same label appears in 3+ images
    2. Ray-sparse-point intersection (KD-tree)
    3. Fallback: place point at median scene depth along the ray
    """
    results = []

    # Try triangulation first (most accurate)
    if len(dets) >= 3:
        obs = [(d["pixel"], d["intrinsics"], d["extrinsics"]) for d in dets]
        # Triangulate all pairs, keep inliers
        tri_points = _triangulate_all_pairs(obs)
        if tri_points:
            for i, pt in enumerate(tri_points):
                det = dets[i % len(dets)]
                results.append({
                    "point_3d":  pt,
                    "confidence": det["confidence"],
                    "image_name": det["image_name"],
                    "det_id":    det["det_id"],
                    "method":    "triangulation",
                })
            return results

    # Fall back to ray-point intersection per detection
    for det in dets:
        ray_origin, ray_dir = pixel_to_ray(
            det["pixel"], det["intrinsics"], det["extrinsics"]
        )

        depth = find_depth_along_ray(ray_origin, ray_dir, sparse_points, search_radius=0.8)

        if depth is None:
            # Last resort: use median scene depth
            depth = _median_scene_depth(sparse_points, ray_origin)

        if depth is not None:
            pt_3d = ray_origin + depth * ray_dir
            results.append({
                "point_3d":   pt_3d,
                "confidence": det["confidence"],
                "image_name": det["image_name"],
                "det_id":     det["det_id"],
                "method":     "ray_intersection",
            })

    return results


def _triangulate_all_pairs(observations: list[tuple]) -> list[np.ndarray]:
    """
    Triangulate 3D points from all consecutive triplets of observations.
    Returns valid 3D points (in front of all cameras).
    """
    from pipeline.utils.camera_utils import triangulate_point

    results = []
    n = len(observations)

    for i in range(n - 2):
        triple = observations[i:i+3]
        pt = triangulate_point(triple)
        if pt is None:
            continue

        # Sanity check: point should be in front of all cameras (positive depth)
        valid = True
        for pixel, intr, extr in triple:
            # Transform point to camera space
            R_cw = extr[:3, :3].T
            t_cw = -R_cw @ extr[:3, 3]
            pt_cam = R_cw @ pt + t_cw
            if pt_cam[2] >= 0:   # OpenGL: camera looks along -Z, so depth is negative
                valid = False
                break

        if valid and np.linalg.norm(pt) < 100:  # Sanity: within 100m of origin
            results.append(pt)

    return results


def _median_scene_depth(sparse_points: np.ndarray, camera_pos: np.ndarray) -> float | None:
    """Estimate a reasonable depth as the median distance from this camera to all sparse points."""
    if len(sparse_points) == 0:
        return None
    dists = np.linalg.norm(sparse_points - camera_pos, axis=1)
    return float(np.median(dists))


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------

def _dbscan_cluster(observations: list[dict], eps: float, min_samples: int) -> list[list[dict]]:
    """
    Simple DBSCAN clustering on 3D points.
    Returns list of clusters, each cluster is a list of observation dicts.
    """
    if not observations:
        return []

    points = np.array([o["point_3d"] for o in observations])
    n = len(points)

    if n < min_samples:
        return []

    # Build neighbor graph
    tree = KDTree(points)
    neighbors = tree.query_ball_point(points, r=eps)

    labels = np.full(n, -1, dtype=int)
    cluster_id = 0

    for i in range(n):
        if labels[i] != -1:
            continue
        if len(neighbors[i]) < min_samples:
            continue

        # BFS expand cluster
        labels[i] = cluster_id
        queue = list(neighbors[i])
        while queue:
            j = queue.pop()
            if labels[j] == -1:
                labels[j] = cluster_id
                if len(neighbors[j]) >= min_samples:
                    queue.extend(neighbors[j])
        cluster_id += 1

    clusters = []
    for cid in range(cluster_id):
        idx = np.where(labels == cid)[0]
        clusters.append([observations[i] for i in idx])

    return clusters


# ---------------------------------------------------------------------------
# Spatial relationships
# ---------------------------------------------------------------------------

def _build_relationships(objects: list[dict], radius: float) -> list[dict]:
    """Find all pairs of objects within `radius` meters of each other."""
    if len(objects) < 2:
        return []

    positions = np.array([o["position_3d"] for o in objects])
    tree = KDTree(positions)

    relationships = []
    seen = set()

    for i, obj in enumerate(objects):
        indices = tree.query_ball_point(positions[i], r=radius)
        for j in indices:
            if j == i:
                continue
            pair = tuple(sorted([i, j]))
            if pair in seen:
                continue
            seen.add(pair)
            dist = float(np.linalg.norm(positions[i] - positions[j]))
            relationships.append({
                "subject":         objects[i]["id"],
                "relation":        "near",
                "object":          objects[j]["id"],
                "distance_meters": round(dist, 3),
            })

    return relationships


# ---------------------------------------------------------------------------
# PLY loader (points only)
# ---------------------------------------------------------------------------

def _load_ply_points(ply_path: Path) -> np.ndarray:
    """Read XYZ positions from an ASCII PLY file. Returns Nx3 array."""
    points = []
    in_data = False

    with open(ply_path, "r") as f:
        for line in f:
            line = line.strip()
            if line == "end_header":
                in_data = True
                continue
            if not in_data:
                continue
            parts = line.split()
            if len(parts) >= 3:
                try:
                    points.append([float(parts[0]), float(parts[1]), float(parts[2])])
                except ValueError:
                    continue

    return np.array(points, dtype=np.float32) if points else np.zeros((0, 3), dtype=np.float32)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args():
    parser = argparse.ArgumentParser(description="Step 3b: 3D Semantic Fusion")
    parser.add_argument("--cameras",   default=str(POSES_DIR / "cameras.json"))
    parser.add_argument("--semantics", default=str(SEMANTIC_2D_DIR))
    parser.add_argument("--sparse",    default=str(POSES_DIR / "sparse_points.ply"))
    parser.add_argument("--output",    default=str(OUTPUT_DIR / "spatial_index.json"))
    parser.add_argument("--min-views", type=int,   default=2)
    parser.add_argument("--eps",       type=float, default=0.5,
                        help="DBSCAN clustering radius in meters")
    parser.add_argument("--radius",    type=float, default=3.0,
                        help="Max distance for 'near' spatial relationship")
    parser.add_argument("--verbose",   action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    result = fuse_semantics(
        cameras_json=args.cameras,
        semantic_dir=args.semantics,
        sparse_ply=args.sparse,
        output_path=args.output,
        min_views=args.min_views,
        clustering_eps=args.eps,
        relationship_radius=args.radius,
    )

    print(f"\nDone.")
    print(f"  Objects tagged  : {result['statistics']['total_objects']}")
    print(f"  Categories      : {result['statistics']['categories']}")
    print(f"  Relationships   : {len(result['spatial_relationships'])}")
    print(f"  Output          : {args.output}")
