"""LLM configuration (OpenAI-compatible servers).

Security rule: never commit real API keys. For local testing, users can create
`unisis/ai.yaml` (gitignored) and put `ai.base_url` / `ai.api_key` there.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import yaml  # type: ignore
except Exception:  # pragma: no cover
    yaml = None

_ENV_KEY = "UNISIS_LLM_API_KEY"
_ENV_BASE = "UNISIS_LLM_BASE_URL"
_ENV_MODEL = "UNISIS_LLM_MODEL"
_ENV_TIMEOUT = "UNISIS_LLM_TIMEOUT_S"
_ENV_CFG = "UNISIS_AI_CONFIG"


def _expand_env_vars(v: Any) -> Any:
    if isinstance(v, str):
        return os.path.expandvars(v)
    return v


def _load_yaml_cfg(path: Path) -> dict[str, Any]:
    if yaml is None:
        raise RuntimeError("PyYAML is required")
    if not path.is_file():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        doc = yaml.safe_load(f)
    if not isinstance(doc, dict):
        return {}
    return doc


@dataclass(frozen=True, slots=True)
class LLMConfig:
    """Credentials and model id for chat completions."""

    api_key: str
    base_url: str
    model: str
    timeout_s: float = 120.0

    @classmethod
    def from_env(cls) -> "LLMConfig":
        """
        Resolution order:
        1) Environment variables UNISIS_LLM_*
        2) Local file `unisis/ai.yaml` (or path from UNISIS_AI_CONFIG)
        """
        key = os.environ.get(_ENV_KEY, "").strip()
        base = os.environ.get(_ENV_BASE, "").strip()
        model = os.environ.get(_ENV_MODEL, "").strip()
        timeout_s = os.environ.get(_ENV_TIMEOUT, "").strip()

        if key and base and model:
            timeout = float(timeout_s or "120")
            return cls(api_key=key, base_url=base, model=model, timeout_s=timeout)

        env_cfg = os.environ.get(_ENV_CFG, "").strip()
        if env_cfg:
            cfg_path = Path(env_cfg).expanduser().resolve()
        else:
            # Prefer `unisis/ai.yaml` next to the installed package (works regardless of CWD).
            pkg_unisis = Path(__file__).resolve().parents[1]
            pkg_cfg = pkg_unisis / "ai.yaml"
            cwd_cfg = (Path.cwd() / "unisis" / "ai.yaml").resolve()
            if pkg_cfg.is_file():
                cfg_path = pkg_cfg
            elif cwd_cfg.is_file():
                cfg_path = cwd_cfg
            else:
                cfg_path = pkg_cfg
        cfg = _load_yaml_cfg(cfg_path)
        ai = cfg.get("ai") if isinstance(cfg.get("ai"), dict) else {}
        llm = cfg.get("llm") if isinstance(cfg.get("llm"), dict) else {}

        # Prefer `ai:` (new) but allow older `llm:` example blocks.
        base2 = str(_expand_env_vars(ai.get("base_url") or llm.get("base_url") or "")).strip()
        key2 = str(_expand_env_vars(ai.get("api_key") or llm.get("api_key") or "")).strip()
        model2 = str(_expand_env_vars(ai.get("model") or llm.get("model") or "")).strip()
        timeout2 = str(_expand_env_vars(ai.get("timeout_s") or llm.get("timeout_s") or "")).strip()

        if not key2:
            raise RuntimeError(
                f"Missing API key. Set {_ENV_KEY} or create {cfg_path} with ai.api_key.\n"
                "Do NOT commit secrets to the repository."
            )
        if not base2:
            base2 = "https://api.openai.com/v1"
        if not model2:
            model2 = "gpt-4o-mini"
        timeout = float(timeout2 or timeout_s or "120")
        return cls(api_key=key2, base_url=base2, model=model2, timeout_s=timeout)
