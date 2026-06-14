from fastapi import APIRouter, HTTPException
from api.schemas import AskRequest, AskResponse
from api.services.spatial_index import get_index
from api.services.llm_bridge import answer_spatial_query

router = APIRouter()


@router.post("/scene/{scene_id}/ask", response_model=AskResponse)
async def ask(scene_id: str, body: AskRequest):
    """Answer a natural language spatial question about the scene."""
    if not body.question.strip():
        raise HTTPException(status_code=422, detail="Question cannot be empty")

    index = get_index()
    context = index.as_llm_context()
    context["scene_id"] = scene_id  # use URL scene_id in case it differs

    result = await answer_spatial_query(
        question=body.question,
        scene_context=context,
    )

    return AskResponse(
        answer=result.get("answer", ""),
        referenced_objects=result.get("referenced_objects", []),
        query_type=result.get("query_type", "general"),
    )
