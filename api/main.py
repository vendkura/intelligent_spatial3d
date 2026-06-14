"""
SpatialDemo FastAPI backend.

Start with:
    uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import scene, objects, ask
from api.services.spatial_index import load_index

load_dotenv()

app = FastAPI(
    title="SpatialDemo API",
    description="Queryable 3D scene API — semantic search over Gaussian Splat scenes.",
    version="0.1.0",
)

# CORS — open for dev, restrict in production
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routes
app.include_router(scene.router,   prefix="/api")
app.include_router(objects.router, prefix="/api")
app.include_router(ask.router,     prefix="/api")


@app.on_event("startup")
def startup():
    """Load the spatial index into memory once at startup."""
    index_path = Path(os.getenv("SCENE_DATA_DIR", "data")) / "output" / "spatial_index.json"
    if index_path.exists():
        idx = load_index(index_path)
        print(f"[startup] Loaded spatial index: {idx.statistics['total_objects']} objects")
    else:
        print(f"[startup] WARNING: spatial_index.json not found at {index_path}")
        print("[startup] Run pipeline.step3b_fusion first.")


@app.get("/")
def root():
    return {
        "name":    "SpatialDemo API",
        "version": "0.1.0",
        "docs":    "/docs",
        "endpoints": [
            "GET  /api/scene/{scene_id}/metadata",
            "GET  /api/scene/{scene_id}/splat",
            "GET  /api/scene/{scene_id}/objects",
            "GET  /api/scene/{scene_id}/objects/{object_id}",
            "POST /api/scene/{scene_id}/ask",
        ],
    }
