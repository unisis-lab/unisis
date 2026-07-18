"""
Paper experiment wrapper around run_agent.py.

Resolves --scene, maps outputs to {scene_dir}/agent/{run_id}/, then launches
run_agent.py with the derived paths. Revise-time vision capture and vision LLM
guidance are always enabled. All other flags are forwarded as-is.

Usage (from repo root):
  uv run python examples/synthesis/agent/run_paper_experiment.py \
    --scene output/new_generate_scene/004_living_room \
    -v
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

from unisis.utils.llm_config import LLMConfig

_REPO_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(_REPO_ROOT / ".env")

_DEFAULT_SCENES_ROOT = _REPO_ROOT / "output"
_RUN_AGENT = Path(__file__).resolve().parent / "run_agent.py"


def _run_id_token(value: object, *, fallback: str) -> str:
    token = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(value or "").strip())
    return token.strip("-_.").lower() or fallback


def _forwarded_value(extra_argv: list[str], option: str, default: str) -> str:
    value = default
    for index, token in enumerate(extra_argv):
        if token == option and index + 1 < len(extra_argv):
            value = extra_argv[index + 1]
        elif token.startswith(f"{option}="):
            value = token.split("=", 1)[1]
    return value


def build_experiment_run_id(extra_argv: list[str], *, variant: str = "full") -> str:
    variant_token = _run_id_token(variant, fallback="full")
    main_model = _run_id_token(LLMConfig.from_env().model, fallback="llm")
    vision_model = _run_id_token(
        os.environ.get("UNISIS_VISION_LLM_MODEL", ""),
        fallback="none",
    )
    subtask_retries = _run_id_token(
        _forwarded_value(extra_argv, "--max-subtask-retries", "10"),
        fallback="10",
    )
    primitive_retries = _run_id_token(
        _forwarded_value(extra_argv, "--max-primitive-retries", "20"),
        fallback="20",
    )
    seed = _run_id_token(
        _forwarded_value(extra_argv, "--seed", "default"),
        fallback="default",
    )
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    return (
        f"{variant_token}-{main_model}-{vision_model}-sr{subtask_retries}-"
        f"pr{primitive_retries}-s{seed}-t{timestamp}"
    )


def discover_scenes(scenes_root: Path) -> list[Path]:
    if not scenes_root.is_dir():
        return []
    scenes: list[Path] = []
    seen: set[Path] = set()
    for scene_yaml in sorted(scenes_root.rglob("scene.yaml")):
        scene_dir = scene_yaml.parent.resolve()
        if scene_dir not in seen:
            seen.add(scene_dir)
            scenes.append(scene_dir)
    return scenes


def resolve_scene_dir(scenes_root: Path, scene: str) -> Path:
    raw = scene.strip()
    if not raw:
        raise ValueError("Scene name or path must not be empty.")

    path = Path(raw).expanduser()
    if path.is_file():
        if path.name != "scene.yaml":
            raise FileNotFoundError(f"Expected scene.yaml, got: {path}")
        return path.parent.resolve()
    if path.is_dir() and (path / "scene.yaml").is_file():
        return path.resolve()
    if path.is_dir():
        raise FileNotFoundError(f"No scene.yaml in directory: {path}")

    direct = scenes_root / raw
    if direct.is_dir() and (direct / "scene.yaml").is_file():
        return direct.resolve()

    prefix_matches = [
        entry
        for entry in discover_scenes(scenes_root)
        if entry.name == raw or entry.name.startswith(f"{raw}_")
    ]
    if len(prefix_matches) == 1:
        return prefix_matches[0].resolve()
    if len(prefix_matches) > 1:
        names = ", ".join(entry.name for entry in prefix_matches)
        raise ValueError(f"Ambiguous scene {raw!r}; matches: {names}")

    raise FileNotFoundError(f"Scene not found: {raw!r} (searched under {scenes_root})")


def build_run_agent_argv(
    *,
    scene_yaml_path: Path,
    run_dir: Path,
    vision_parent: Path,
    run_id: str,
    add_floor: bool,
    extra_argv: list[str],
) -> list[str]:
    cmd = [
        sys.executable,
        str(_RUN_AGENT),
        "--scene-yaml",
        str(scene_yaml_path),
        "--report-output-dir",
        str(run_dir),
        "--script-output-dir",
        str(run_dir),
        "--vision-output-dir",
        str(vision_parent),
        "--llm-transcript-run-dir",
        str(run_dir / "llm_transcript"),
        "--enable-revise-visual-guidance",
        "--run-id",
        run_id,
        "--run-meta",
        str(run_dir / "run_meta.json"),
    ]
    if add_floor:
        cmd.append("--add-floor")
    cmd.extend(extra_argv)
    return cmd


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description=(
            "Paper wrapper: resolve --scene, place outputs under scene/agent/, "
            "then launch run_agent.py."
        )
    )
    parser.add_argument(
        "--scenes-root",
        type=Path,
        default=_DEFAULT_SCENES_ROOT,
        help=(
            "Root for short-name lookup (e.g. 004). Defaults to output/. "
            "Ignored when --scene is an existing path."
        ),
    )
    parser.add_argument(
        "--scene",
        required=True,
        help=(
            "Scene id or folder name (e.g. 004, 004_living_room) or path to "
            "scene directory / scene.yaml."
        ),
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Run directory name under scene/agent/. Defaults to experiment parameters.",
    )
    parser.add_argument(
        "--variant",
        default="full",
        help="Ablation label placed at the start of the generated run id.",
    )
    parser.add_argument(
        "--add-floor",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Forward --add-floor to run_agent.py (default: on).",
    )
    return parser.parse_known_args()


def main() -> None:
    args, extra_argv = parse_args()
    scenes_root = args.scenes_root.expanduser().resolve()

    scene_dir = resolve_scene_dir(scenes_root, args.scene)
    scene_yaml_path = scene_dir / "scene.yaml"
    run_id = args.run_id or build_experiment_run_id(
        extra_argv,
        variant=args.variant,
    )
    run_dir = scene_dir / "agent" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    vision_parent = scene_dir / "agent"

    cmd = build_run_agent_argv(
        scene_yaml_path=scene_yaml_path,
        run_dir=run_dir,
        vision_parent=vision_parent,
        run_id=run_id,
        add_floor=args.add_floor,
        extra_argv=extra_argv,
    )

    print(f"Scene dir:  {scene_dir}")
    print(f"Run dir:    {run_dir}")
    print("Launching:")
    print("  " + " \\\n  ".join(shlex.quote(part) for part in cmd))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
