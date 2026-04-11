from __future__ import annotations

import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from openai import OpenAI

try:
    from .config import LLMSimConfig
except ImportError:
    repo_root = Path(__file__).resolve().parents[3]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from unisis.synthesis.llm_sim.config import LLMSimConfig


@dataclass(slots=True)
class Message:
    role: str
    content: str


@dataclass(slots=True)
class QueryResult:
    text: str
    request: dict[str, Any]
    response: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class OpenAIClient:
    """Thin OpenAI SDK wrapper with optional message history."""

    def __init__(
        self,
        *,
        config: LLMSimConfig | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        keep_history: bool = True,
    ) -> None:

        resolved_config = config or LLMSimConfig.from_env()
        self.model = model or resolved_config.model
        self.api_mode = resolved_config.api_mode
        self.keep_history = keep_history
        self.history: list[Message] = []
        client_kwargs: dict[str, Any] = {
            "api_key": api_key or resolved_config.api_key,
        }

        resolved_base_url = base_url or resolved_config.base_url
        resolved_timeout = timeout if timeout is not None else resolved_config.timeout
        resolved_max_retries = (
            max_retries if max_retries is not None else resolved_config.max_retries
        )

        if resolved_base_url is not None:
            client_kwargs["base_url"] = resolved_base_url
        if resolved_timeout is not None:
            client_kwargs["timeout"] = resolved_timeout
        if resolved_max_retries is not None:
            client_kwargs["max_retries"] = resolved_max_retries

        self._client = OpenAI(**client_kwargs)

    def clear_history(self) -> None:
        self.history.clear()

    def add_message(self, role: str, content: str) -> None:
        self.history.append(Message(role=role, content=content))

    def query(
        self,
        *,
        system: str,
        user_prompt: str,
        model: str | None = None,
        temperature: float = 0.2,
        response_format: dict[str, Any] | None = None,
        use_history: bool = True,
        remember: bool = True,
    ) -> str:
        result = self.query_with_details(
            system=system,
            user_prompt=user_prompt,
            model=model,
            temperature=temperature,
            response_format=response_format,
            use_history=use_history,
            remember=remember,
        )
        return result.text

    def query_with_details(
        self,
        *,
        system: str,
        user_prompt: str,
        model: str | None = None,
        temperature: float = 0.2,
        response_format: dict[str, Any] | None = None,
        use_history: bool = True,
        remember: bool = True,
    ) -> QueryResult:
        active_model = model or self.model
        if not active_model:
            raise ValueError(
                "No OpenAI model configured. Pass `model=` to OpenAIClient.query, "
                "set it on OpenAIClient(...), or set OPENAI_MODEL."
            )

        messages: list[dict[str, str]] = []
        if use_history and self.keep_history:
            messages.extend(
                {"role": message.role, "content": message.content}
                for message in self.history
            )
        messages.append({"role": "user", "content": user_prompt})
        request_payload = {
            "api_mode": self.api_mode,
            "model": active_model,
            "system": system,
            "messages": messages,
            "temperature": temperature,
            "response_format": response_format,
            "use_history": use_history,
        }
        output_text, response_payload = self._query_sdk(
            system=system,
            messages=messages,
            model=active_model,
            temperature=temperature,
            response_format=response_format,
        )

        if remember and self.keep_history:
            self.history.append(Message(role="user", content=user_prompt))
            self.history.append(Message(role="assistant", content=output_text))

        return QueryResult(
            text=output_text,
            request=request_payload,
            response=response_payload,
        )

    def _query_sdk(
        self,
        *,
        system: str,
        messages: list[dict[str, str]],
        model: str,
        temperature: float,
        response_format: dict[str, Any] | None,
    ) -> tuple[str, dict[str, Any]]:
        if self.api_mode == "responses":
            response = self._client.responses.create(
                model=model,
                instructions=system,
                input=messages,
                temperature=temperature,
                text={"format": response_format} if response_format else None,
            )
            return response.output_text, _serialize_response(response)

        if self.api_mode == "chat_completions":
            chat_messages = [{"role": "system", "content": system}, *messages]
            response = self._client.chat.completions.create(
                model=model,
                messages=chat_messages,
                temperature=temperature,
                response_format=response_format,
            )
            content = response.choices[0].message.content
            if content is None:
                raise ValueError("Chat completion returned empty content.")
            return content, _serialize_response(response)

        raise ValueError(
            f"Unsupported api_mode '{self.api_mode}'. "
            "Use 'responses' or 'chat_completions'."
        )


if __name__ == "__main__":
    client = OpenAIClient()
    result = client.query(
        system="You are a helpful assistant. Return a short JSON object only.",
        user_prompt='{"task":"say hello","language":"zh"}',
        response_format={"type": "json_object"},
        remember=False,
        use_history=False,
    )
    print(result)


def _serialize_response(response: Any) -> dict[str, Any]:
    if hasattr(response, "model_dump"):
        return response.model_dump()
    if isinstance(response, dict):
        return response
    return {"repr": repr(response)}
