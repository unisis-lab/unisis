from __future__ import annotations

import argparse
from pathlib import Path

from unisis.engine.config import Device
from unisis.synthesis.utils import BaseEnvConfig, UnisisBaseEnv

LIBERO_DIR = Path(__file__).resolve().parent
DEFAULT_STEPS = 1000


def discover_scene_yamls(root: Path, suite: str | None = None) -> list[Path]:
    search_root = root / suite if suite else root
    if not search_root.is_dir():
        raise FileNotFoundError(f"Libero scene directory not found: {search_root}")
    return sorted(search_root.rglob("*.yaml"))


def resolve_scene_paths(
    root: Path,
    *,
    suite: str | None,
    scene: str | None,
) -> list[Path]:
    if scene:
        scene_path = Path(scene).expanduser()
        if scene_path.is_file():
            return [scene_path.resolve()]
        if not scene_path.suffix:
            scene_path = scene_path.with_suffix(".yaml")

        candidates = sorted(root.rglob(scene_path.name))
        if not candidates:
            raise FileNotFoundError(f"No scene YAML matched {scene!r} under {root}")
        if len(candidates) > 1:
            joined = "\n".join(f"  - {path}" for path in candidates)
            raise RuntimeError(
                f"Scene name {scene!r} is ambiguous. Matching files:\n{joined}"
            )
        return [candidates[0].resolve()]

    scenes = discover_scene_yamls(root, suite=suite)
    if not scenes:
        suite_label = suite or "all suites"
        raise FileNotFoundError(
            f"No scene YAML files found for {suite_label} under {root}"
        )
    return scenes


def run_sim_steps(env: UnisisBaseEnv, num_steps: int) -> None:
    for _ in range(num_steps):
        env.step()


def preview_scene(scene_yaml: Path, steps: int) -> None:
    env = UnisisBaseEnv(
        BaseEnvConfig(
            device=Device.CPU,
            genesis_precision="32",
            show_viewer=True,
            auto_add_ground=False,
        )
    )
    try:
        env.load_scene_from_yaml(scene_yaml, auto_build=True)
        run_sim_steps(env, steps)
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preview Libero synthesis scene YAML files one by one."
    )
    parser.add_argument(
        "--libero-dir",
        type=str,
        default=str(LIBERO_DIR),
        help="Root directory containing Libero scene YAML files.",
    )
    parser.add_argument(
        "--suite",
        type=str,
        default="libero_10",
        help="Subdirectory under libero-dir to preview (default: libero_10).",
    )
    parser.add_argument(
        "--scene",
        type=str,
        default=None,
        help="Preview a single scene by path or YAML filename.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=DEFAULT_STEPS,
        help="Number of simulation steps to run for each scene (default: 1000).",
    )
    parser.add_argument(
        "--auto",
        action="store_true",
        help="Advance to the next scene without waiting for Enter.",
    )
    args = parser.parse_args()

    if args.steps <= 0:
        raise ValueError("--steps must be positive.")

    libero_dir = Path(args.libero_dir).expanduser().resolve()
    scene_paths = resolve_scene_paths(
        libero_dir,
        suite=None if args.scene else args.suite,
        scene=args.scene,
    )

    total = len(scene_paths)
    for index, scene_yaml in enumerate(scene_paths, start=1):
        rel_path = scene_yaml.relative_to(libero_dir)
        print(f"[{index}/{total}] Previewing {rel_path} ({args.steps} steps)")
        preview_scene(scene_yaml, args.steps)

        if index < total and not args.auto:
            input("Press Enter for the next scene, or Ctrl+C to quit...")


if __name__ == "__main__":
    main()
