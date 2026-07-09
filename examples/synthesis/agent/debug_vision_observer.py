"""Standalone debug script for the revise-time vision observer.

Usage:
  uv run python examples/synthesis/agent/debug_vision_observer.py \
    --manifest output/agent_vision/<run_id>/subtask_01_primitive_01_attempt_01/manifest.json

Requires vision LLM config:
  UNISIS_VISION_LLM_API_KEY
  UNISIS_VISION_LLM_MODEL
Optional:
  UNISIS_VISION_LLM_BASE_URL
  UNISIS_VISION_LLM_TIMEOUT_S
  UNISIS_VISION_LLM_MAX_IMAGES
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from unisis.synthesis.agent.vision import (
    VisionCaptureItem,
    VisionCaptureManifest,
    VisionLLMConfig,
    observe_primitive_check,
    observe_revise_vision,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Debug the vision observer with an existing capture manifest."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="Path to a revise-time vision capture manifest.json.",
    )
    parser.add_argument(
        "--mode",
        choices=("revise", "check"),
        default="revise",
        help="Vision observer prompt mode to test.",
    )
    parser.add_argument(
        "--llm-output-language",
        choices=("zh", "en"),
        default="en",
        help="Language for natural-language values in the vision observer JSON.",
    )
    parser.add_argument(
        "--primitive-json",
        default="",
        help=(
            "Optional primitive JSON object or JSON file path for --mode check. "
            'Example: \'{"tool":"grasp_object","params":{"object_name":"cup"}}\'.'
        ),
    )
    return parser.parse_args()


def _manifest_from_dict(data: dict[str, Any]) -> VisionCaptureManifest:
    captures = [
        VisionCaptureItem(**item)
        for item in data.get("captures", [])
        if isinstance(item, dict)
    ]
    fields = {
        key: value
        for key, value in data.items()
        if key not in {"captures"} and key in VisionCaptureManifest.__dataclass_fields__
    }
    return VisionCaptureManifest(captures=captures, **fields)


def load_manifest(path: Path) -> VisionCaptureManifest:
    manifest_path = path.expanduser().resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    with manifest_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Manifest must be a JSON object: {manifest_path}")
    return _manifest_from_dict(data)


def load_primitive_json(raw: str) -> dict[str, Any] | None:
    value = str(raw or "").strip()
    if not value:
        return None
    path = Path(value).expanduser()
    if path.is_file():
        with path.resolve().open("r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = json.loads(value)
    if not isinstance(data, dict):
        raise ValueError("Primitive JSON must be an object.")
    return data


def main() -> None:
    args = parse_args()
    manifest = load_manifest(args.manifest)
    cfg = VisionLLMConfig.from_env_optional()
    if cfg is None:
        raise RuntimeError(
            "Vision LLM is not configured. Set UNISIS_VISION_LLM_API_KEY and "
            "UNISIS_VISION_LLM_MODEL."
        )
    if args.mode == "check":
        result = observe_primitive_check(
            manifest,
            config=cfg,
            output_language=args.llm_output_language,
            primitive=load_primitive_json(args.primitive_json),
        )
    else:
        result = observe_revise_vision(
            manifest,
            config=cfg,
            output_language=args.llm_output_language,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
