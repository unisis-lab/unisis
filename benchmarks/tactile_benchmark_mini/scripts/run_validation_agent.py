#!/usr/bin/env python3
"""CLI: run ValidationScenarioAgent to draft a new bundle YAML (requires LLM env)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _project_root() -> Path:
    return Path(__file__).resolve().parents[3]


# Allow `python benchmarks/.../run_validation_agent.py` without prior `pip install -e .`
_ROOT = _project_root()
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def main() -> int:
    root = _project_root()
    bundles = root / "benchmarks" / "tactile_benchmark_mini" / "bundles"
    parser = argparse.ArgumentParser(
        description="Generate a new validation bundle via LLM (OpenAI-compatible API)."
    )
    parser.add_argument(
        "ontology",
        nargs="+",
        help="Ontology kinds, e.g. tilt over_squeeze or 倾斜 过度挤压",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output YAML path (default: bundles/<ONTOLOGY_SUBDIR>/<plan bundle_yaml_filename>; ONTOLOGY_SUBDIR = ontology tags in request order joined with +)",
    )
    parser.add_argument(
        "--extra",
        type=str,
        default="",
        help="Extra instruction forwarded to the model.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print each LLM round SYSTEM/USER/RAW to stderr (or set UNISIS_AGENT_VERBOSE=1).",
    )
    args = parser.parse_args()

    from unisis.utils.llm_config import LLMConfig
    from unisis.validation.agent import ValidationScenarioAgent

    try:
        cfg = LLMConfig.from_env()
    except RuntimeError as e:
        print(e, file=sys.stderr)
        print(
            "Example (DashScope OpenAI-compatible):\n"
            "  export UNISIS_LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1\n"
            "  export UNISIS_LLM_API_KEY=...\n"
            "  export UNISIS_LLM_MODEL=qwen-plus\n",
            file=sys.stderr,
        )
        return 1

    agent = ValidationScenarioAgent(bundles_dir=bundles, llm_config=cfg)
    path = agent.generate_bundle(
        list(args.ontology),
        output_path=args.out,
        extra_instruction=args.extra,
        verbose=args.verbose,
    )
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
