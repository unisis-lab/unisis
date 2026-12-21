"""Smoke test: verify OpenAI-compatible LLM chat returns a non-empty reply."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace

from unisis.utils.llm_client import chat_completion_text
from unisis.utils.llm_config import LLMConfig, LLMConfigError


def run_smoke(
    *,
    profile: str | None = None,
    model: str | None = None,
    user_message: str = "Reply with exactly one word: OK",
) -> str:
    config = LLMConfig.from_env(profile=profile)
    if model:
        config = replace(config, model=model)
    reply = chat_completion_text(
        config=config,
        messages=[
            {"role": "system", "content": "You are a concise assistant."},
            {"role": "user", "content": user_message},
        ],
        temperature=0.0,
    )
    if not reply or not reply.strip():
        raise RuntimeError("LLM returned an empty reply")
    return reply.strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LLM connectivity smoke test")
    parser.add_argument("--profile", help="Select a named ai.profiles configuration")
    parser.add_argument(
        "--model",
        default=None,
        help="Override model id (default: from ai.yaml / env).",
    )
    parser.add_argument(
        "--message",
        default="Reply with exactly one word: OK",
        help="User message sent to the model.",
    )
    args = parser.parse_args(argv)

    try:
        config = LLMConfig.from_env(profile=args.profile)
        model = args.model or config.model
        print(f"[llm_smoke] model={model}")
        reply = run_smoke(
            profile=args.profile, model=args.model, user_message=args.message
        )
        print(f"[llm_smoke] reply={reply!r}")
        print("[llm_smoke] PASS")
        return 0
    except Exception as exc:
        # SDK errors can include server bodies or URLs containing credentials.
        detail = str(exc) if isinstance(exc, LLMConfigError) else type(exc).__name__
        status = getattr(exc, "status_code", None)
        if isinstance(status, int):
            detail += f" (HTTP {status})"
        print(f"[llm_smoke] FAIL: {detail}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
