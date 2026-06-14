from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pathlib import Path
import json
import os

router = APIRouter()

DATA_OUTPUT = Path(os.getenv("SCENE_DATA_DIR", "data")) / "output"


def _scene_file(scene_id: str, filename: str) -> Path:
    p = DATA_OUTPUT / filename
    if not p.exists():
        raise HTTPException(status_code=404, detail=f"{filename} not found for scene '{scene_id}'")
    return p


@router.get("/scene/{scene_id}/metadata")
def get_metadata(scene_id: str):
    """Return scene metadata if available, else synthesise from spatial_index."""
    meta_path = DATA_OUTPUT / "scene_metadata.json"
    if meta_path.exists():
        return JSONResponse(json.loads(meta_path.read_text()))

    # Synthesise minimal metadata from spatial_index
    index_path = DATA_OUTPUT / "spatial_index.json"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="No scene data found")

    index = json.loads(index_path.read_text())
    return {
        "scene_id":         scene_id,
        "num_tagged_objects": index["statistics"]["total_objects"],
        "categories":       index["statistics"]["categories"],
        "scene_bounds":     index["scene_bounds"],
        "splat_available":  (DATA_OUTPUT / "scene_compressed.ply").exists(),
    }


@router.get("/scene/{scene_id}/splat")
def get_splat(scene_id: str):
    """
    Serve the compressed Gaussian Splat .ply file.
    Supports HTTP Range requests for progressive loading.
    """
    # Prefer compressed version, fall back to full
    ply_path = DATA_OUTPUT / "scene_compressed.ply"
    if not ply_path.exists():
        ply_path = DATA_OUTPUT / "scene.ply"
    if not ply_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Splat file not found. Run step3_splat.py first."
        )

    return FileResponse(
        str(ply_path),
        media_type="application/octet-stream",
        headers={
            "Accept-Ranges":              "bytes",
            "Content-Disposition":        f"inline; filename={scene_id}.ply",
            "Access-Control-Allow-Origin": "*",
        },
    )
