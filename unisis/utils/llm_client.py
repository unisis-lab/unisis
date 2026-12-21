"""Minimal OpenAI-compatible chat client for JSON-structured agent outputs."""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from collections.abc import Callable
from copy import deepcopy
from typing import Any, Sequence

from unisis.utils.llm_config import LLMConfig

logger = logging.getLogger(__name__)


def _client_options(config: LLMConfig) -> dict[str, Any]:
    options = {
        "api_key": config.api_key,
        "base_url": config.base_url,
        "timeout": config.timeout_s,
    }
    if config.max_retries is not None:
        options["max_retries"] = config.max_retries
    return options


def _create_openai_client(config: LLMConfig) -> Any:
    from openai import OpenAI

    return OpenAI(**_client_options(config))


def _completion_options(config: LLMConfig) -> dict[str, Any]:
    options = {}
    if config.max_tokens is not None:
        options["max_tokens"] = config.max_tokens
    if config.extra_body is not None:
        options["extra_body"] = deepcopy(config.extra_body)
    return options


def completion_usage_dict(usage: Any) -> dict[str, Any]:
    """Return the provider's token-usage payload as a JSON-safe dictionary."""
    if usage is None:
        return {}
    if isinstance(usage, dict):
        return dict(usage)
    model_dump = getattr(usage, "model_dump", None)
    if callable(model_dump):
        return dict(model_dump(mode="json", exclude_none=True))
    return {
        key: value
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        if (value := getattr(usage, key, None)) is not None
    }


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
    """Parse a JSON object from model output; tolerates ```json fences and trailing text."""
    raw = _strip_markdown_json_fence(text)
    try:
        out = json.loads(raw)
    except json.JSONDecodeError:
        brace = raw.find("{")
        if brace < 0:
            raise
        decoder = json.JSONDecoder()
        out, _ = decoder.raw_decode(raw, brace)
    if not isinstance(out, dict):
        raise ValueError("Expected JSON object at top level")
    return out


def _chat_completion_raw_blocking(
    *,
    config: LLMConfig,
    system: str,
    user: str,
    history: Sequence[dict[str, str]] | None = None,
    temperature: float = 0.2,
    on_token: Callable[[str], None] | None = None,
    on_usage: Callable[[dict[str, Any]], None] | None = None,
) -> str:
    messages = [{"role": "system", "content": system}]
    if history:
        messages.extend(
            {"role": str(message["role"]), "content": str(message["content"])}
            for message in history
        )
    messages.append({"role": "user", "content": user})
    with _create_openai_client(config) as client:
        if on_token is not None:
            with client.chat.completions.create(
                model=config.model,
                temperature=temperature,
                messages=messages,
                stream=True,
                stream_options={"include_usage": True},
                **_completion_options(config),
            ) as stream:
                parts: list[str] = []
                for chunk in stream:
                    usage = completion_usage_dict(getattr(chunk, "usage", None))
                    if usage and on_usage is not None:
                        on_usage(usage)
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta.content or ""
                    if not delta:
                        continue
                    parts.append(delta)
                    on_token(delta)
                return "".join(parts).strip()

        resp = client.chat.completions.create(
            model=config.model,
            temperature=temperature,
            messages=messages,
            **_completion_options(config),
        )
        usage = completion_usage_dict(getattr(resp, "usage", None))
        if usage and on_usage is not None:
            on_usage(usage)
        if not resp.choices:
            raise RuntimeError("LLM response contained no choices")
        return (resp.choices[0].message.content or "").strip()


def chat_completion_raw(
    *,
    config: LLMConfig,
    system: str,
    user: str,
    history: Sequence[dict[str, str]] | None = None,
    temperature: float = 0.2,
    on_token: Callable[[str], None] | None = None,
    on_usage: Callable[[dict[str, Any]], None] | None = None,
    ui_pump: Callable[[], None] | None = None,
    ui_pump_interval_s: float = 0.016,
) -> str:
    """Raw assistant text (before JSON parse). Streams tokens when ``on_token`` is set.

    When ``ui_pump`` is set, the HTTP call runs on a worker thread while the caller
    pumps the interactive viewer on the main thread (avoids UI freeze during LLM wait).
    """
    if ui_pump is None:
        return _chat_completion_raw_blocking(
            config=config,
            system=system,
            user=user,
            history=history,
            temperature=temperature,
            on_token=on_token,
            on_usage=on_usage,
        )

    result: list[str] = []
    error: list[BaseException] = []
    token_queue: queue.Queue[str | None] = queue.Queue()
    usage_queue: queue.Queue[dict[str, Any]] = queue.Queue()
    done = threading.Event()

    def _worker_on_token(token: str) -> None:
        if on_token is not None:
            token_queue.put(token)

    def _worker_on_usage(usage: dict[str, Any]) -> None:
        if on_usage is not None:
            usage_queue.put(usage)

    def _worker() -> None:
        try:
            result.append(
                _chat_completion_raw_blocking(
                    config=config,
                    system=system,
                    user=user,
                    history=history,
                    temperature=temperature,
                    on_token=_worker_on_token if on_token is not None else None,
                    on_usage=_worker_on_usage if on_usage is not None else None,
                )
            )
        except BaseException as exc:
            error.append(exc)
        finally:
            token_queue.put(None)
            done.set()

    worker = threading.Thread(target=_worker, daemon=True)
    worker.start()
    interval = max(0.001, float(ui_pump_interval_s))
    while not done.is_set() or not token_queue.empty() or not usage_queue.empty():
        while True:
            try:
                token = token_queue.get_nowait()
            except queue.Empty:
                break
            if token is None:
                break
            if on_token is not None:
                on_token(token)
        while True:
            try:
                usage = usage_queue.get_nowait()
            except queue.Empty:
                break
            if on_usage is not None:
                on_usage(usage)
        try:
            ui_pump()
        except Exception as exc:
            logger.debug("LLM client ui_pump error ignored: %s", exc)
        if not done.is_set():
            time.sleep(interval)
    worker.join()
    if error:
        raise error[0]
    return result[0]


def chat_completion_json(
    *,
    config: LLMConfig,
    system: str,
    user: str,
    temperature: float = 0.2,
) -> dict[str, Any]:
    """Single chat completion; response parsed as JSON object."""
    return parse_json_object(
        chat_completion_raw(
            config=config, system=system, user=user, temperature=temperature
        )
    )


def chat_completion_text(
    *,
    config: LLMConfig,
    messages: Sequence[dict[str, str]],
    temperature: float = 0.2,
) -> str:
    with _create_openai_client(config) as client:
        resp = client.chat.completions.create(
            model=config.model,
            temperature=temperature,
            messages=list(messages),
            **_completion_options(config),
        )
        if not resp.choices:
            raise RuntimeError("LLM response contained no choices")
        return (resp.choices[0].message.content or "").strip()
