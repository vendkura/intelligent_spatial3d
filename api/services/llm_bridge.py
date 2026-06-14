"""
LLM bridge: translates natural language spatial questions into answers
using Google Gemini (google-genai SDK) and the spatial index as context.
"""

import json
import os
from google import genai
from google.genai import types


SYSTEM_PROMPT = """You are a spatial AI assistant with access to a 3D scene of tagged objects.
Each object has: id, label, 3D position (meters), category, confidence.

Rules:
- Only mention objects that exist in the data
- Include distances from spatial_relationships when relevant
- Keep answers concise (2-4 sentences max)

You MUST output ONLY a raw JSON object — no markdown, no code fences, no extra text.
Use exactly this structure:
{"answer": "...", "referenced_objects": ["obj_001", "obj_002"], "query_type": "spatial_proximity|object_identification|counting|measurement|general"}

IMPORTANT: referenced_objects must list every obj_id you mention in the answer. Never leave it empty."""


async def answer_spatial_query(
    question: str,
    scene_context: dict,
) -> dict:
    """
    Send a spatial question + scene data to Gemini and return a structured answer.
    """
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    user_message = f"""Scene: {scene_context['scene_id']}

Objects in scene:
{json.dumps(scene_context['objects'], indent=2)}

Spatial relationships (objects within 3m of each other):
{json.dumps(scene_context['spatial_relationships'], indent=2)}

Question: {question}"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=user_message,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            max_output_tokens=2048,
            temperature=0.2,
            response_mime_type="application/json",
        ),
    )

    raw = response.text.strip()

    try:
        parsed = json.loads(raw)
        # Deduplicate answer if Gemini repeated it
        answer = parsed.get("answer", "")
        half = len(answer) // 2
        if half > 20 and answer[:half] == answer[half:]:
            parsed["answer"] = answer[:half]
        return parsed
    except json.JSONDecodeError:
        return {
            "answer": raw,
            "referenced_objects": [],
            "query_type": "general",
        }
