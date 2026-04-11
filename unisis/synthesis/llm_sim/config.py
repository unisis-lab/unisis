from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _load_dotenv(dotenv_path: Path) -> None:
    if not dotenv_path.exists():
        return

    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def _find_repo_dotenv() -> Path | None:
    current = Path(__file__).resolve()
    for parent in current.parents:
        candidate = parent / ".env"
        if candidate.exists():
            return candidate
    return None


@dataclass(slots=True)
class LLMSimConfig:
    """Runtime config for llm_sim model access."""

    model: str = "gpt-4o-mini"
    api_mode: str = "responses"
    api_key: str | None = None
    base_url: str | None = None
    timeout: float | None = None
    max_retries: int | None = None

    @classmethod
    def from_env(cls) -> "LLMSimConfig":
        dotenv_path = _find_repo_dotenv()
        if dotenv_path is not None:
            _load_dotenv(dotenv_path)

        timeout = os.environ.get("LLM_SIM_TIMEOUT")
        max_retries = os.environ.get("LLM_SIM_MAX_RETRIES")
        return cls(
            model=os.environ.get("LLM_SIM_MODEL", "gpt-4o-mini"),
            api_mode=os.environ.get("LLM_SIM_API_MODE", "responses"),
            api_key=os.environ.get("LLM_SIM_API_KEY")
            or os.environ.get("OPENAI_API_KEY"),
            base_url=os.environ.get("LLM_SIM_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL"),
            timeout=float(timeout) if timeout else None,
            max_retries=int(max_retries) if max_retries else None,
        )
