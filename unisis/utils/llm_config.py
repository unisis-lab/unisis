"""LLM configuration (OpenAI-compatible servers).

Security rule: never commit real API keys. For local testing, users can create
`unisis/ai.yaml` (gitignored) and put `ai.base_url` / `ai.api_key` there.
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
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
_ENV_PROFILE = "UNISIS_LLM_PROFILE"
_ENV_FIELDS = {
    "api_key": _ENV_KEY,
    "base_url": _ENV_BASE,
    "model": _ENV_MODEL,
    "timeout_s": _ENV_TIMEOUT,
    "extra_body": "UNISIS_LLM_EXTRA_BODY",
    "max_tokens": "UNISIS_LLM_MAX_TOKENS",
    "max_retries": "UNISIS_LLM_MAX_RETRIES",
}
_REQUEST_FIELDS = {
    "model",
    "messages",
    "temperature",
    "stream",
    "stream_options",
    "max_tokens",
}
_VARIABLE = re.compile(r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))")


class LLMConfigError(ValueError):
    """Invalid local configuration; messages never include configured values."""


def _expand_env_vars(v: Any) -> Any:
    if isinstance(v, str):
        for match in _VARIABLE.finditer(v):
            if (match[1] or match[2]) not in os.environ:
                raise LLMConfigError(
                    "LLM configuration references an unset environment variable"
                )
        return os.path.expandvars(v)
    if isinstance(v, dict):
        return {key: _expand_env_vars(value) for key, value in v.items()}
    if isinstance(v, list):
        return [_expand_env_vars(value) for value in v]
    return v


def _load_yaml_cfg(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    if yaml is None:
        raise RuntimeError("PyYAML is required to read an LLM configuration file")
    try:
        with open(path, "r", encoding="utf-8") as f:
            doc = yaml.safe_load(f)
    except yaml.YAMLError:
        # Parser exceptions can include a source line containing a credential.
        raise LLMConfigError("Invalid YAML in the LLM configuration file") from None
    if doc is None:
        return {}
    if not isinstance(doc, dict):
        raise LLMConfigError("LLM configuration must be a mapping")
    return doc


def _mapping(value, name):
    if not isinstance(value, dict):
        raise LLMConfigError(f"{name} must be a mapping")
    return value


def _optional_integer(value, name, minimum):
    if value is None:
        return None
    if isinstance(value, str) and re.fullmatch(r"[0-9]+", value.strip()):
        value = int(value.strip())
    if type(value) is not int or value < minimum:
        raise LLMConfigError(f"{name} must be an integer >= {minimum}, or null")
    return value


def _json_object(value):
    if value is None:
        return None
    if not isinstance(value, dict):
        raise LLMConfigError("extra_body must be a JSON object or null")

    def check_keys(item):
        if isinstance(item, dict):
            if any(not isinstance(key, str) for key in item):
                raise LLMConfigError("extra_body JSON object keys must be strings")
            for child in item.values():
                check_keys(child)
        elif isinstance(item, list):
            for child in item:
                check_keys(child)

    check_keys(value)
    if _REQUEST_FIELDS.intersection(value):
        raise LLMConfigError(
            "extra_body cannot override model, messages, temperature, stream options or max_tokens"
        )
    try:
        # Validate JSON and detach nested values from the caller's mutable dict.
        return json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError, OverflowError):
        raise LLMConfigError("extra_body must contain finite JSON values") from None


@dataclass(frozen=True, slots=True)
class LLMConfig:
    """Credentials and model id for chat completions."""

    api_key: str = field(repr=False)
    base_url: str
    model: str
    timeout_s: float = 120.0
    extra_body: dict[str, Any] | None = field(default=None, repr=False, kw_only=True)
    max_tokens: int | None = field(default=None, kw_only=True)
    max_retries: int | None = field(default=None, kw_only=True)

    def __post_init__(self):
        for name in ("api_key", "base_url", "model"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                if name == "api_key":
                    raise LLMConfigError(
                        "api_key is required and cannot be empty; for an unauthenticated "
                        "server configure an explicit placeholder key"
                    )
                raise LLMConfigError(f"{name} must be a nonempty string")
            object.__setattr__(self, name, value.strip())
        try:
            timeout = float(self.timeout_s)
        except (TypeError, ValueError, OverflowError):
            raise LLMConfigError("timeout_s must be finite and positive") from None
        if (
            isinstance(self.timeout_s, bool)
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise LLMConfigError("timeout_s must be finite and positive")
        object.__setattr__(self, "timeout_s", timeout)
        object.__setattr__(
            self, "max_tokens", _optional_integer(self.max_tokens, "max_tokens", 1)
        )
        object.__setattr__(
            self, "max_retries", _optional_integer(self.max_retries, "max_retries", 0)
        )
        object.__setattr__(self, "extra_body", _json_object(self.extra_body))

    @classmethod
    def from_env(cls, profile: str | None = None) -> "LLMConfig":
        """
        Select explicit profile > UNISIS_LLM_PROFILE > ai.profile.

        Resolve each field: environment > selected ai.profiles entry > ai
        > defaults. Empty environment values are explicit invalid overrides;
        optional fields can be cleared with JSON null for extra_body, or YAML
        null in a profile. No credential is invented for unauthenticated servers.
        """
        env_cfg = os.environ.get(_ENV_CFG, "").strip()
        if env_cfg:
            cfg_path = Path(env_cfg).expanduser().resolve()
            if not cfg_path.is_file():
                raise LLMConfigError("UNISIS_AI_CONFIG must point to an existing file")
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
        ai = _mapping(cfg.get("ai", {}), "ai")
        profiles = _mapping(ai.get("profiles", {}), "ai.profiles")
        selected = (
            profile
            if profile is not None
            else os.environ.get(_ENV_PROFILE, ai.get("profile"))
        )
        if selected is not None:
            if not isinstance(selected, str) or not selected.strip():
                raise LLMConfigError("LLM profile must be a nonempty name")
            selected = selected.strip()
            if selected not in profiles:
                raise LLMConfigError(
                    "Selected LLM profile is not defined in ai.profiles"
                )
            chosen = _mapping(profiles[selected], "Selected LLM profile")
            if set(chosen) - _ENV_FIELDS.keys():
                raise LLMConfigError(
                    "Selected LLM profile contains unknown configuration fields"
                )
        else:
            chosen = {}
        values = {
            "api_key": "",
            "base_url": "https://api.openai.com/v1",
            "model": "gpt-4o-mini",
            "timeout_s": 120.0,
        }
        for source in (ai, chosen):
            values.update(
                {name: value for name, value in source.items() if name in _ENV_FIELDS}
            )
        for name, value in values.copy().items():
            if _ENV_FIELDS[name] not in os.environ:
                values[name] = _expand_env_vars(value)
        for name, variable in _ENV_FIELDS.items():
            if variable not in os.environ:
                continue
            value = os.environ[variable].strip()
            if name == "extra_body":
                try:
                    value = json.loads(value)
                except (ValueError, TypeError):
                    raise LLMConfigError(
                        "UNISIS_LLM_EXTRA_BODY must be a JSON object or null"
                    ) from None
            values[name] = value
        return cls(**values)
