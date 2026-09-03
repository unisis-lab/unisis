from __future__ import annotations

import argparse
from pathlib import Path

from unisis.engine.config import Device
from unisis.synthesis.utils import BaseEnvConfig, UnisisBaseEnv
from unisis.synthesis.utils.libero_goal_checker import (
    LiberoGoalChecker,
    check_libero_success,
)

DEFAULT_SCENE_YAML = (
    Path(__file__).resolve().parents[1]
    / "scene_yaml"
    / "libero"
    / "libero_goal"
    / "put_the_bowl_on_the_stove.yaml"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Example usage for the standalone LIBERO goal checker."
    )
    parser.add_argument(
        "scene_yaml",
        nargs="?",
        type=Path,
        default=DEFAULT_SCENE_YAML,
        help="LIBERO scene YAML path.",
    )
    parser.add_argument(
        "--check-initial-state",
        action="store_true",
        help="Build the scene and evaluate success on the current initial state.",
    )
    parser.add_argument(
        "--settle-steps",
        type=int,
        default=0,
        help="Optional env steps before evaluating success.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Genesis random seed. If omitted, Genesis uses its default RNG behavior.",
    )
    return parser.parse_args()


def build_env(scene_yaml: Path, *, seed: int | None) -> UnisisBaseEnv:
    env = UnisisBaseEnv(
        BaseEnvConfig(
            device=Device.CPU,
            genesis_precision="32",
            genesis_init_kwargs={"seed": seed} if seed is not None else {},
            show_viewer=False,
            enable_unity_sync=True,
            auto_add_ground=False,
        )
    )
    env.load_scene_from_yaml(scene_yaml, auto_build=True)
    return env


def main() -> None:
    args = parse_args()
    scene_yaml = args.scene_yaml.expanduser().resolve()

    checker = LiberoGoalChecker.from_scene_yaml(scene_yaml)
    print(f"Scene YAML: {scene_yaml}")
    print(f"Goal: {checker.problem.goal}")

    if not args.check_initial_state:
        print("Parsed checker only. Add --check-initial-state to evaluate an env.")
        return

    env = build_env(scene_yaml, seed=args.seed)
    try:
        if args.settle_steps > 0:
            env.step(args.settle_steps)

        result = checker.evaluate(env)
        print(f"Success: {result.success}")
        for predicate in result.predicate_results:
            print(f"- {predicate.expression}: {predicate.success}")

        # Convenience one-line API. This creates a checker internally.
        direct_success = check_libero_success(env, scene_yaml=scene_yaml)
        print(f"Direct check_libero_success: {direct_success}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
