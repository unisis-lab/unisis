"""Minimal OpenAI-compatible chat client for JSON-structured agent outputs."""

from __future__ import annotations

import json
import re
from typing import Any, Sequence

from openai import OpenAI

from unisis.utils.llm_config import LLMConfig


def _strip_markdown_json_fence(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        lines = t.splitlines()
        if len(lines) >= 2 and lines[0].startswith("```"):
            inner = "\n".join(lines[1:])
            if inner.rstrip().endswith("```"):
                inner = inner.rstrip()[:-3]
            return inner.strip()
    return t


def parse_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from model output; tolerates ```json fences."""
    raw = _strip_markdown_json_fence(text)
    try:
        out = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{[\s\S]*\}\s*$", raw)
        if not m:
            raise
        out = json.loads(m.group(0))
    if not isinstance(out, dict):
        raise ValueError("Expected JSON object at top level")
    return out


def chat_completion_raw(
    *,
    config: LLMConfig,
    system: str,
    user: str,
    temperature: float = 0.2,
) -> str:
    """Raw assistant text (before JSON parse)."""
    client = OpenAI(api_key=config.api_key, base_url=config.base_url, timeout=config.timeout_s)
    resp = client.chat.completions.create(
        model=config.model,
        temperature=temperature,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    return (resp.choices[0].message.content or "").strip()


def chat_completion_json(
    *,
    config: LLMConfig,
    system: str,
    user: str,
    temperature: float = 0.2,
) -> dict[str, Any]:
    """Single chat completion; response parsed as JSON object."""
    return parse_json_object(
        chat_completion_raw(config=config, system=system, user=user, temperature=temperature)
    )


def chat_completion_text(
    *,
    config: LLMConfig,
    messages: Sequence[dict[str, str]],
    temperature: float = 0.2,
) -> str:
    client = OpenAI(api_key=config.api_key, base_url=config.base_url, timeout=config.timeout_s)
    resp = client.chat.completions.create(
        model=config.model,
        temperature=temperature,
        messages=list(messages),
    )
    return (resp.choices[0].message.content or "").strip()
