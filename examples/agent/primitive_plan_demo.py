"""Execute a declarative JSON primitive plan through Unisis's PrimitiveSpec dispatcher.

Validates every step against `unisis.synthesis.agent.tools.TOOL_NAMES`, loads
a declarative scene YAML into `UnisisBaseEnv`, executes each typed primitive via
`execute_primitive`, and verifies physical lift and lateral transport.

Usage:
    uv run python -m examples.agent.primitive_plan_demo
    uv run python -m examples.agent.primitive_plan_demo -v
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from unisis.engine.config import Device
from unisis.synthesis import BaseEnvConfig, UnisisBaseEnv, get_object_position
from unisis.synthesis.agent.tools import TOOL_NAMES, execute_primitive

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCENE = Path(__file__).resolve().parent / "tabletop_block.yaml"
DEFAULT_OUTPUT = Path("outputs/agent/primitive-plan-report.json")

DEFAULT_PLAN: list[dict[str, Any]] = [
    {"tool": "open_gripper", "params": {"settle_steps": 40}},
    {
        "tool": "grasp_object",
        "params": {
            "object_name": "target_cube",
            "grasp_engine": "world_center_up",
            "pregrasp_offset": 0.08,
            "world_top_inset": 0.02,
            "width_clearance": 0.008,
            "max_gripper_width": 0.08,
            "num_waypoints": 80,
        },
    },
    {
        "tool": "close_gripper",
        "params": {
            "pre_force_steps": 150,
            "post_force_steps": 60,
            "sustain_closed_steps": 80,
        },
    },
    {
        "tool": "move_relative_pose",
        "params": {
            "dx": 0.0,
            "dy": 0.12,
            "dz": 0.14,
            "grasped_object_name": "target_cube",
            "num_waypoints": 80,
        },
    },
    {"tool": "open_gripper", "params": {"settle_steps": 60}},
]


def validate_plan(plan: list[dict[str, Any]]) -> None:
    if not plan:
        raise ValueError("Primitive plan must not be empty")
    for idx, step in enumerate(plan):
        tool = step.get("tool")
        if tool not in TOOL_NAMES:
            raise ValueError(f"Step {idx} uses unknown tool {tool!r}; allowed: {TOOL_NAMES}")


def run(args: argparse.Namespace) -> dict[str, Any]:
    scene_yaml = Path(args.scene_yaml).expanduser().resolve()
    plan = (
        json.loads(Path(args.plan).read_text(encoding="utf-8"))
        if args.plan is not None
        else DEFAULT_PLAN
    )
    validate_plan(plan)

    env = UnisisBaseEnv(
        BaseEnvConfig(
            device=Device.CPU,
            genesis_precision="32",
            show_viewer=bool(args.vis),
            enable_unity_sync=False,
            auto_add_ground=False,
        )
    )
    try:
        env.load_scene_from_yaml(scene_yaml, auto_build=True, project_root=str(REPO_ROOT))
        env.step(60)
        initial_pos = np.asarray(get_object_position(env, "target_cube"), dtype=float)

        trace: list[dict[str, Any]] = []
        peak_z = float(initial_pos[2])
        for idx, step in enumerate(plan):
            res = execute_primitive(env, step)
            pos = np.asarray(get_object_position(env, "target_cube"), dtype=float)
            peak_z = max(peak_z, float(pos[2]))
            trace.append(
                {
                    "step": idx,
                    "tool": step["tool"],
                    "ok": bool(res.get("ok")),
                    "cube_pos": [round(float(v), 5) for v in pos],
                }
            )
        env.step(60)
        final_pos = np.asarray(get_object_position(env, "target_cube"), dtype=float)
        lift_gain_m = peak_z - float(initial_pos[2])
        xy_shift_m = float(np.linalg.norm(final_pos[:2] - initial_pos[:2]))
        passed = bool(
            all(item["ok"] for item in trace)
            and lift_gain_m >= 0.06
            and xy_shift_m >= 0.05
        )
        return {
            "passed": passed,
            "scene_yaml": str(scene_yaml),
            "initial_pos": [round(float(v), 5) for v in initial_pos],
            "final_pos": [round(float(v), 5) for v in final_pos],
            "peak_z_m": round(peak_z, 5),
            "lift_gain_m": round(lift_gain_m, 5),
            "xy_shift_m": round(xy_shift_m, 5),
            "steps": trace,
        }
    finally:
        env.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-yaml", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--plan", type=Path, default=None)
    parser.add_argument("-v", "--vis", action="store_true", help="Show the native viewer")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
