"""Validate staged task success, safety limits, and reset randomization via unisis.validation/v1.

Usage:
    uv run python -m examples.validation.validate_safety_rules -b g
    uv run python -m examples.validation.validate_safety_rules -b m
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from unisis import Unisis
from unisis.engine.config import Device
from unisis.engine.geometry import euler_degrees_to_quat_wxyz
from unisis.engine.trajectory import TrajectoryConfig, TrajectoryEntityBinding
from unisis.validation import ValidationEngine

DEFAULT_BUNDLE = Path(__file__).resolve().parent / "lift_safety_bundle.yaml"
DEFAULT_OUTPUT = Path("outputs/validation/report.json")
_BACKENDS = {"g": "genesis", "m": "mujoco"}


def _move_cup(cup: Any, pos: list[float], quat_wxyz: list[float]) -> None:
    cup.set_position(pos)
    cup.set_rotation(quat_wxyz)
    cup.set_velocity([0.0, 0.0, 0.0])
    cup.sync_to_backend()


def _episode_summary(name: str, start_xy: list[float], result: Any) -> dict[str, Any]:
    return {
        "episode": name,
        "start_xy": [round(float(v), 5) for v in start_xy],
        "success": bool(result.success),
        "unsafe": bool(result.unsafe),
        "termination_reason": str(result.termination_reason),
        "termination_step": result.termination_step,
        "reached_stages": dict(result.reached_stages),
        "warnings": list(result.warnings),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    backend = _BACKENDS[args.backend]
    bundle_path = Path(args.bundle).expanduser().resolve()
    engine = ValidationEngine.from_yaml(bundle_path)
    sim = Unisis(backend=backend, device=Device.CPU, service=None)
    try:
        sim.initialize()
        entities, _ = engine.materialize_scene(
            sim,
            show_viewer=bool(args.vis),
            enable_unity_sync=False,
        )
        cup = entities["cup_target"]
        sim.enable_trajectory_recording(
            TrajectoryConfig(
                entities=[TrajectoryEntityBinding(entity_id="cup_target", key="object_pos")],
                tracked_entity_id="cup_target",
                clear_on_reset=True,
            )
        )

        # Episode 1: safe vertical lift -> success_hold
        for _ in range(10):
            sim.step()
        cup.update_from_backend()
        x0, y0, z0 = cup.position
        upright = [1.0, 0.0, 0.0, 0.0]
        for i in range(40):
            z = z0 + (0.28 - z0) * ((i + 1) / 40.0)
            _move_cup(cup, [x0, y0, z], upright)
            sim.step()
        for _ in range(25):
            _move_cup(cup, [x0, y0, 0.28], upright)
            sim.step()
        res_safe = engine.evaluate_trajectory(sim.get_trajectory_steps())

        # Episode 2: reset randomization + unsafe tilt -> unsafe termination + warning
        sim.reset_scene()
        cup.update_from_backend()
        x1, y1, z1 = cup.position
        for i in range(30):
            u = (i + 1) / 30.0
            z = z1 + (0.25 - z1) * u
            tilt_q = list(euler_degrees_to_quat_wxyz((40.0 * u, 0.0, 0.0)))
            _move_cup(cup, [x1, y1, z], tilt_q)
            sim.step()
        res_unsafe = engine.evaluate_trajectory(sim.get_trajectory_steps())

        # Episode 3: reset randomization + insufficient lift -> timeout
        sim.reset_scene()
        cup.update_from_backend()
        x2, y2, z2 = cup.position
        for i in range(45):
            u = min(1.0, (i + 1) / 25.0)
            z = z2 + (0.19 - z2) * u
            _move_cup(cup, [x2, y2, z], upright)
            sim.step()
        res_timeout = engine.evaluate_trajectory(sim.get_trajectory_steps())

        randomized_xy = [[x0, y0], [x1, y1], [x2, y2]]
        xy_changed_on_reset = (
            abs(x1 - x0) > 1e-4 or abs(y1 - y0) > 1e-4
        ) and (
            abs(x2 - x1) > 1e-4 or abs(y2 - y1) > 1e-4
        )
        passed = bool(
            xy_changed_on_reset
            and res_safe.success is True
            and res_safe.unsafe is False
            and res_safe.termination_reason == "success_hold"
            and "stable_lift" in res_safe.reached_stages
            and res_unsafe.success is False
            and res_unsafe.unsafe is True
            and res_unsafe.termination_reason == "unsafe"
            and len(res_unsafe.warnings) >= 1
            and res_timeout.success is False
            and res_timeout.unsafe is False
            and res_timeout.termination_reason == "timeout"
        )

        report = {
            "passed": passed,
            "backend": backend,
            "bundle": str(bundle_path),
            "xy_changed_on_reset": xy_changed_on_reset,
            "randomized_start_xy": [
                [round(float(x), 5), round(float(y), 5)] for x, y in randomized_xy
            ],
            "episodes": [
                _episode_summary("safe_lift", [x0, y0], res_safe),
                _episode_summary("unsafe_tilt", [x1, y1], res_unsafe),
                _episode_summary("timeout_low_lift", [x2, y2], res_timeout),
            ],
        }
        return report
    finally:
        sim.close_scene()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-b", "--backend", choices=("g", "m"), default="g")
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("-v", "--vis", action="store_true", help="Show the native viewer")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = run(args)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
