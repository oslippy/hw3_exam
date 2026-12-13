"""Створення LLM (NVIDIA AI Endpoints). Для тестів і демо замість ChatNVIDIA передається мок."""

import time
from typing import Any

from langchain_nvidia_ai_endpoints import ChatNVIDIA
from pydantic import BaseModel

import config


def create_llm(model: str | None = None) -> ChatNVIDIA:
    return ChatNVIDIA(
        model=model or config.LLM_MODEL,
        temperature=config.LLM_TEMPERATURE,
        seed=config.LLM_SEED,
        max_tokens=config.LLM_MAX_TOKENS,
    )


def model_name(llm: Any) -> str:
    return getattr(llm, "model", None) or getattr(llm, "_llm_type", type(llm).__name__)


def invoke_structured(llm: Any, schema: type[BaseModel], messages: list) -> BaseModel | None:
    """ChatNVIDIA повертає None, якщо відповідь не розібралась за схемою, тож пробуємо кілька разів."""
    runnable = llm.with_structured_output(schema)
    for attempt in range(1, config.LLM_ATTEMPTS + 1):
        try:
            result = runnable.invoke(messages)
        except Exception:
            if attempt == config.LLM_ATTEMPTS:
                raise
            time.sleep(2 * attempt)
            continue
        if result is not None:
            return result
    return None
