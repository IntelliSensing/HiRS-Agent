"""OpenAI-compatible chat model construction for local inference servers."""

from __future__ import annotations

import os
from typing import Literal

from langchain_openai import ChatOpenAI

from hirs_agent.settings import Settings


_overrides: dict[str, object] = {}


def set_llm_override(role: Literal["supervisor", "worker"], llm: object | None) -> None:
    """Inject a test double for one role; production callers need not use this."""
    if llm is None:
        _overrides.pop(role, None)
    else:
        _overrides[role] = llm


def get_chat_model(settings: Settings, role: Literal["supervisor", "worker"]):
    if role in _overrides:
        return _overrides[role]
    endpoint = settings.runtime.get("endpoint", {})
    generation = settings.runtime.get("generation", {}).get(role, {})
    api_key = os.getenv(endpoint.get("api_key_env", "OPENAI_API_KEY"), "EMPTY")
    return ChatOpenAI(
        base_url=endpoint["base_url"],
        api_key=api_key,
        model=settings.endpoint_model_name(),
        temperature=generation.get("temperature", 0.0),
        max_tokens=generation.get("max_tokens"),
        timeout=endpoint.get("timeout_seconds", 180),
    )
