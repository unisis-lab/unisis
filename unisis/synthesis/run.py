from __future__ import annotations

import argparse
import sys
from pathlib import Path

from unisis.synthesis.utils import BaseEnvConfig, GenesisFrankaAdapter, UnisisBaseEnv

try:
    from .llm_sim.runtime.function_runner import run_from_file
except ImportError:
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from unisis.synthesis.llm_sim.runtime.function_runner import run_from_file


class DemoEnv(UnisisBaseEnv):
    """Minimal demo env for executing example/generated subtask functions."""

    def __init__(self, *, show_viewer: bool = True) -> None:
        super().__init__(
            BaseEnvConfig(
                show_viewer=show_viewer,
                auto_add_ground=True,
            )
        )
        self.robot = None
        self.cube = None

    def setup_robots(self) -> None:
        self.robot = self.add_robot(
            {
                "type": "mjcf",
                "name": "franka",
                "file": "xml/franka_emika_panda/panda.xml",
                "position": [0.0, 0.0, 0.0],
            },
            adapter_cls=GenesisFrankaAdapter,
        )

    def setup_entities(self) -> None:
        self.cube = self.add_entity(
            {
                "type": "box",
                "name": "cube",
                "size": [0.05, 0.05, 0.05],
                "position": [0.5, 0.0, 0.025],
            }
        )


def _default_example_path() -> Path:
    return Path(__file__).resolve().parent / "llm_sim" / "examples" / "grasp_cube.py"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a demo env, load a subtask function, and execute it."
    )
    parser.add_argument(
        "--module-path",
        type=str,
        default=str(_default_example_path()),
        help="Path to the Python file containing the subtask function.",
    )
    parser.add_argument(
        "--function",
        type=str,
        default="run_subtask",
        help="Function name to load from the module.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without the Genesis viewer.",
    )
    parser.add_argument(
        "--pre-steps",
        type=int,
        default=300,
        help="Simulation steps before executing the subtask.",
    )
    parser.add_argument(
        "--post-steps",
        type=int,
        default=300,
        help="Simulation steps after executing the subtask.",
    )
    args = parser.parse_args()

    print(f"Running subtask function from: {args.module_path}")
    with DemoEnv(show_viewer=not args.headless) as env:
        run_from_file(
            env,
            args.module_path,
            function_name=args.function,
            pre_steps=args.pre_steps,
            post_steps=args.post_steps,
        )
    print("Runtime execution finished.")


if __name__ == "__main__":
    main()
