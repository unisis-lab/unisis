"""Smoke test: verify OpenAI-compatible LLM chat returns a non-empty reply."""

from __future__ import annotations

import argparse
import sys

from unisis.utils.llm_client import chat_completion_text
from unisis.utils.llm_config import LLMConfig


def run_smoke(
    *,
    model: str | None = None,
    user_message: str = "Reply with exactly one word: OK",
) -> str:
    config = LLMConfig.from_env()
    if model:
        config = LLMConfig(
            api_key=config.api_key,
            base_url=config.base_url,
            model=model,
            timeout_s=config.timeout_s,
        )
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
        config = LLMConfig.from_env()
        model = args.model or config.model
        print(f"[llm_smoke] base_url={config.base_url}")
        print(f"[llm_smoke] model={model}")
        reply = run_smoke(model=args.model, user_message=args.message)
        print(f"[llm_smoke] reply={reply!r}")
        print("[llm_smoke] PASS")
        return 0
    except Exception as exc:
        print(f"[llm_smoke] FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
