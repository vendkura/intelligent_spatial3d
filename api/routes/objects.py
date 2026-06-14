from fastapi import APIRouter, HTTPException, Query
from typing import Optional
from api.services.spatial_index import get_index

router = APIRouter()


@router.get("/scene/{scene_id}/objects")
def list_objects(
    scene_id: str,
    label:          Optional[str]   = Query(None, description="Filter by label, e.g. 'chair'"),
    category:       Optional[str]   = Query(None, description="Filter by category, e.g. 'furniture'"),
    near:           Optional[str]   = Query(None, description="Object ID to find neighbours of"),
    radius:         float           = Query(2.0,  description="Search radius in metres for 'near'"),
    min_confidence: Optional[float] = Query(None, description="Minimum confidence score"),
):
    """Return all tagged objects, with optional filters."""
    index = get_index()
    results = index.filter(
        label=label,
        category=category,
        min_confidence=min_confidence,
        near_id=near,
        radius=radius,
    )
    return {"scene_id": scene_id, "count": len(results), "objects": results}


@router.get("/scene/{scene_id}/objects/{object_id}")
def get_object(scene_id: str, object_id: str):
    """Return a single object with its spatial relationships."""
    index = get_index()
    obj = index.get_by_id(object_id)
    if not obj:
        raise HTTPException(status_code=404, detail=f"Object '{object_id}' not found")

    relationships = index.get_relationships_for(object_id)
    return {
        **obj,
        "spatial_relationships": relationships,
    }
