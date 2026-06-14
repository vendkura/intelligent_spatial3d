from pydantic import BaseModel
from typing import Optional


class AskRequest(BaseModel):
    question: str
    context: Optional[str] = None


class AskResponse(BaseModel):
    answer: str
    referenced_objects: list[str]
    query_type: str


class ObjectSummary(BaseModel):
    id: str
    label: str
    category: str
    position_3d: list[float]
    confidence: float
    num_views: int


class SpatialRelationship(BaseModel):
    subject: str
    relation: str
    object: str
    distance_meters: float
