"""
Loads and queries the spatial_index.json in memory.
Acts as the single source of truth for all object/scene queries.
"""

import json
import math
from pathlib import Path
from functools import lru_cache


class SpatialIndex:
    def __init__(self, index_path: Path):
        raw = json.loads(index_path.read_text())
        self.scene_id            = raw["scene_id"]
        self.scene_bounds        = raw["scene_bounds"]
        self.coordinate_system   = raw["coordinate_system"]
        self.objects: list[dict] = raw["objects"]
        self.relationships       = raw["spatial_relationships"]
        self.statistics          = raw["statistics"]

        # Fast lookup maps
        self._by_id    = {o["id"]: o for o in self.objects}
        self._by_label = {}
        for o in self.objects:
            self._by_label.setdefault(o["label"], []).append(o)

    # ------------------------------------------------------------------
    # Query methods
    # ------------------------------------------------------------------

    def get_all(self) -> list[dict]:
        return self.objects

    def get_by_id(self, object_id: str) -> dict | None:
        return self._by_id.get(object_id)

    def filter(
        self,
        label: str | None = None,
        category: str | None = None,
        min_confidence: float | None = None,
        near_id: str | None = None,
        radius: float = 2.0,
    ) -> list[dict]:
        results = self.objects

        if label:
            results = [o for o in results if o["label"] == label]

        if category:
            results = [o for o in results if o["category"] == category]

        if min_confidence is not None:
            results = [o for o in results if o["confidence"] >= min_confidence]

        if near_id:
            anchor = self._by_id.get(near_id)
            if anchor:
                results = [
                    o for o in results
                    if o["id"] != near_id
                    and _dist(o["position_3d"], anchor["position_3d"]) <= radius
                ]

        return results

    def get_relationships_for(self, object_id: str) -> list[dict]:
        return [
            r for r in self.relationships
            if r["subject"] == object_id or r["object"] == object_id
        ]

    def as_llm_context(self) -> dict:
        """Compact representation for the LLM — avoids sending source_detections noise."""
        return {
            "scene_id": self.scene_id,
            "objects": [
                {
                    "id":          o["id"],
                    "label":       o["label"],
                    "category":    o["category"],
                    "position_3d": o["position_3d"],
                    "confidence":  o["confidence"],
                    "num_views":   o["num_views"],
                }
                for o in self.objects
            ],
            "spatial_relationships": self.relationships,
            "statistics": self.statistics,
        }


# ------------------------------------------------------------------
# Module-level singleton (loaded once at startup)
# ------------------------------------------------------------------

_index: SpatialIndex | None = None


def load_index(path: str | Path) -> SpatialIndex:
    global _index
    _index = SpatialIndex(Path(path))
    return _index


def get_index() -> SpatialIndex:
    if _index is None:
        raise RuntimeError("Spatial index not loaded. Call load_index() first.")
    return _index


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _dist(a: list[float], b: list[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
