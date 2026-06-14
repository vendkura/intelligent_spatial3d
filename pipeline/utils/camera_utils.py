"""
Camera math utilities: coordinate transforms, ray casting, triangulation.
All downstream modules assume OpenGL convention (right-handed, Y-up, camera looks along -Z).
"""

import numpy as np
from scipy.spatial import KDTree


def cam_from_world_to_transform_matrix(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """
    Convert COLMAP cam_from_world (R, t) to a 4x4 world-from-camera matrix
    (OpenGL convention).

    COLMAP stores cam_from_world: X_cam = R @ X_world + t
    We want world_from_cam:       X_world = R.T @ X_cam - R.T @ t
    """
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R.T
    T[:3, 3] = -R.T @ t
    return T


def pixel_to_ray(
    pixel: np.ndarray,
    intrinsics: dict,
    extrinsics: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Unproject a 2D pixel to a 3D ray in world coordinates.

    Returns (ray_origin, ray_direction) both as shape (3,) float64.
    ray_direction is unit length.
    """
    fx, fy = intrinsics["fx"], intrinsics["fy"]
    cx, cy = intrinsics["cx"], intrinsics["cy"]

    # Pixel → normalised camera coords (OpenGL: camera looks along -Z)
    x_cam = (pixel[0] - cx) / fx
    y_cam = -(pixel[1] - cy) / fy   # flip Y for OpenGL
    dir_cam = np.array([x_cam, y_cam, -1.0], dtype=np.float64)

    R_wc = extrinsics[:3, :3]
    ray_origin = extrinsics[:3, 3].copy()
    ray_direction = R_wc @ dir_cam
    ray_direction /= np.linalg.norm(ray_direction)

    return ray_origin, ray_direction


def triangulate_point(observations: list[tuple]) -> np.ndarray | None:
    """
    Multi-view triangulation via DLT (Direct Linear Transform).

    observations: list of (pixel, intrinsics, extrinsics) where
        pixel      : (2,) array [u, v]
        intrinsics : dict with fx, fy, cx, cy
        extrinsics : (4, 4) world-from-camera matrix

    Returns (3,) world point, or None if degenerate.
    """
    A_rows = []
    for pixel, intr, extr in observations:
        # Build 3x4 projection matrix P = K @ [R|t] (cam-from-world)
        K = np.array([
            [intr["fx"], 0,          intr["cx"]],
            [0,          intr["fy"], intr["cy"]],
            [0,          0,          1         ],
        ], dtype=np.float64)
        # extr is world-from-cam; invert to get cam-from-world
        R_cw = extr[:3, :3].T
        t_cw = -R_cw @ extr[:3, 3]
        Rt = np.hstack([R_cw, t_cw[:, None]])   # 3x4
        P = K @ Rt                               # 3x4

        u, v = float(pixel[0]), float(pixel[1])
        A_rows.append(u * P[2] - P[0])
        A_rows.append(v * P[2] - P[1])

    A = np.stack(A_rows)                         # (2N, 4)
    _, _, Vt = np.linalg.svd(A)
    X = Vt[-1]                                   # homogeneous solution
    if abs(X[3]) < 1e-10:
        return None
    return (X[:3] / X[3]).astype(np.float64)


def find_depth_along_ray(
    ray_origin: np.ndarray,
    ray_direction: np.ndarray,
    point_cloud: np.ndarray,
    search_radius: float = 0.5,
) -> float | None:
    """
    Find depth of the nearest point cloud point to the ray.
    Uses KD-tree for efficiency.
    Returns scalar depth (distance along ray), or None if nothing nearby.
    """
    if len(point_cloud) == 0:
        return None

    tree = KDTree(point_cloud)

    # Sample points along the ray (coarse then refine)
    depths = np.linspace(0.1, 20.0, 400)
    samples = ray_origin + depths[:, None] * ray_direction

    dists, _ = tree.query(samples, k=1)
    best_idx = int(np.argmin(dists))

    if dists[best_idx] > search_radius:
        return None

    return float(depths[best_idx])
