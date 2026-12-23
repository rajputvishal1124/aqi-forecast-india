"""Tiny client for any OpenAI-compatible chat API (Groq, OpenRouter, Mistral,
Gemini's OpenAI endpoint, a local Ollama...). Supports tool calling.

Kept as a plain function so tests can swap in a fake LLM.
"""
from __future__ import annotations

from typing import Callable

import httpx

from . import config

ChatFn = Callable[[list[dict], list[dict] | None], dict]


def is_configured() -> bool:
    return bool(config.LLM_API_KEY)


def chat(messages: list[dict], tools: list[dict] | None = None, temperature: float = 0.2) -> dict:
    """Returns the assistant message dict: {"role", "content", "tool_calls"?}."""
    if not is_configured():
        raise RuntimeError("LLM_API_KEY is not set")
    body = {"model": config.LLM_MODEL, "messages": messages, "temperature": temperature}
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"
    r = httpx.post(
        f"{config.LLM_BASE_URL.rstrip('/')}/chat/completions",
        headers={"Authorization": f"Bearer {config.LLM_API_KEY}"},
        json=body,
        timeout=60,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]
