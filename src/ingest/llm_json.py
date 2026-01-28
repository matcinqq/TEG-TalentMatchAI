from __future__ import annotations

import json
import re
from typing import Any, Dict, Type, TypeVar

from pydantic import BaseModel, ValidationError

from src.ingest.azure_chat import AzureChatClient

T = TypeVar("T", bound=BaseModel)


_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)


def _extract_json_object(text: str) -> Dict[str, Any]:
    text = text.strip()
    # if it's already pure JSON
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    m = _JSON_OBJ_RE.search(text)
    if not m:
        raise ValueError("LLM output does not contain a JSON object.")
    candidate = m.group(0)
    return json.loads(candidate)


def llm_extract_to_model(
    chat: AzureChatClient,
    *,
    system: str,
    user: str,
    model_cls: Type[T],
) -> T:
    raw = chat.chat(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
    )
    obj = _extract_json_object(raw)
    try:
        return model_cls.model_validate(obj)
    except ValidationError as e:
        # Include truncated raw for easier debugging
        raise ValueError(f"Validation failed: {e}\n\nRaw LLM output (truncated):\n{raw[:1500]}") from e
