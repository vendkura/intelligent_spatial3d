"""
File I/O utilities: JSON, PLY reading/writing.
"""

import json
from pathlib import Path

import numpy as np


def read_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def write_json(path: str | Path, data: dict, indent: int = 2) -> None:
    Path(path).write_text(json.dumps(data, indent=indent))


def write_ply_points(path: str | Path, points: np.ndarray, colors: np.ndarray | None = None) -> None:
    """
    Write an Nx3 point cloud (and optional Nx3 uint8 colors) as an ASCII PLY file.
    """
    path = Path(path)
    n = len(points)
    has_color = colors is not None and len(colors) == n

    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {n}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        if has_color:
            f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for i in range(n):
            line = f"{points[i,0]:.6f} {points[i,1]:.6f} {points[i,2]:.6f}"
            if has_color:
                r, g, b = int(colors[i, 0]), int(colors[i, 1]), int(colors[i, 2])
                line += f" {r} {g} {b}"
            f.write(line + "\n")
