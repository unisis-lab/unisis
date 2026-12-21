"""Cross-backend physics parity and Newton solver check on Genesis, MuJoCo, and Newton.

Runs the exact same Franka IK + free-box drop scene in isolated per-backend
subprocesses and compares end-effector tracking accuracy, cube resting height,
and simulation throughput.

Usage:
    uv run python -m examples.basic.cross_backend_parity
    uv run python -m examples.basic.cross_backend_parity --backends g m n --newton-solver steel
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from unisis.engine.registry import SUPPORTED_ENGINES

DEFAULT_OUTPUT = Path("outputs/cross-backend-parity/report.json")
TARGET_EE_POS = (0.45, 0.12, 0.35)
EE_LINK = "fr3_link7"
CUBE_SIZE = 0.05
CUBE_EXPECTED_REST_Z = CUBE_SIZE / 2.0
DT = 0.002

_ALIAS_TO_NAME = {"g": "genesis", "m": "mujoco", "n": "newton"}
_NAME_TO_ALIAS = {v: k for k, v in _ALIAS_TO_NAME.items()}


def installed_backend_aliases() -> list[str]:
    """Return installed backend short aliases in canonical order."""
    ordered = ("g", "m", "n")
    out: list[str] = []
    for alias in ordered:
        name = _ALIAS_TO_NAME[alias]
        pkg = SUPPORTED_ENGINES[name]["package"]
        if importlib.util.find_spec(pkg) is not None:
            out.append(alias)
    return out


def summarize_parity(
    results: list[dict[str, Any]],
    *,
    ee_tol_m: float,
    cube_z_tol_m: float,
) -> dict[str, Any]:
    """Compute per-backend pass flags and pairwise cross-backend parity metrics."""
    if not results:
        return {
            "passed": False,
            "backends_tested": [],
            "max_ee_pairwise_diff_m": None,
            "max_cube_z_pairwise_diff_m": None,
            "results": [],
        }

    all_ok = True
    for item in results:
        ok = bool(item.get("ok"))
        ee_pos = item.get("ee_pos")
        cube_pos = item.get("cube_pos")
        ik_err = item.get("ik_error_m")
        cube_z = item.get("cube_rest_z_m")
        finite = (
            isinstance(ee_pos, list)
            and len(ee_pos) == 3
            and all(math.isfinite(float(v)) for v in ee_pos)
            and isinstance(cube_pos, list)
            and len(cube_pos) == 3
            and all(math.isfinite(float(v)) for v in cube_pos)
            and ik_err is not None
            and math.isfinite(float(ik_err))
            and cube_z is not None
            and math.isfinite(float(cube_z))
        )
        within_bounds = (
            finite
            and float(ik_err) <= ee_tol_m
            and abs(float(cube_z) - CUBE_EXPECTED_REST_Z) <= cube_z_tol_m
        )
        item["within_bounds"] = bool(ok and within_bounds)
        if not item["within_bounds"]:
            all_ok = False

    max_ee_diff: float | None = None
    max_cube_z_diff: float | None = None
    if len(results) >= 2 and all(item.get("within_bounds") for item in results):
        max_ee_diff = 0.0
        max_cube_z_diff = 0.0
        for i in range(len(results)):
            for j in range(i + 1, len(results)):
                ee_a = np.asarray(results[i]["ee_pos"], dtype=float)
                ee_b = np.asarray(results[j]["ee_pos"], dtype=float)
                max_ee_diff = max(max_ee_diff, float(np.linalg.norm(ee_a - ee_b)))
                z_diff = abs(
                    float(results[i]["cube_rest_z_m"])
                    - float(results[j]["cube_rest_z_m"])
                )
                max_cube_z_diff = max(max_cube_z_diff, z_diff)
        if max_ee_diff > ee_tol_m or max_cube_z_diff > cube_z_tol_m:
            all_ok = False

    return {
        "passed": all_ok,
        "backends_tested": [r["backend"] for r in results],
        "ee_tol_m": ee_tol_m,
        "cube_z_tol_m": cube_z_tol_m,
        "max_ee_pairwise_diff_m": (
            round(max_ee_diff, 6) if max_ee_diff is not None else None
        ),
        "max_cube_z_pairwise_diff_m": (
            round(max_cube_z_diff, 6) if max_cube_z_diff is not None else None
        ),
        "results": results,
    }


def _run_single_backend(
    alias: str,
    *,
    steps: int,
    newton_solver: str,
    vis: bool,
) -> dict[str, Any]:
    from examples.robot.franka._model import FR3_INITIAL_POSE, FR3_URDF, JOINTS_FR3
    from unisis import Unisis
    from unisis.engine.config import (
        CameraConfig,
        Device,
        RigidOptionsConfig,
        SimOptionsConfig,
    )

    backend = _ALIAS_TO_NAME[alias]
    sim = Unisis(backend=backend, device=Device.CPU, service=None)
    scene_kwargs: dict[str, Any] = {}
    if backend == "newton" and newton_solver:
        scene_kwargs["newton_solver"] = newton_solver

    try:
        sim.initialize()
        sim.add_entity({"type": "plane"})
        robot_cfg: dict[str, Any] = {
            "type": "urdf",
            "file": FR3_URDF,
            "use_fixed_base": True,
        }
        if backend == "newton":
            robot_cfg["approximate_meshes"] = "convex_hull"
        robot = sim.add_entity(robot_cfg)
        cube = sim.add_entity(
            {
                "type": "box",
                "size": [CUBE_SIZE] * 3,
                "position": [0.5, -0.15, 0.15],
                "density": 400.0,
                "surface_color": [0.2, 0.6, 0.9],
            }
        )
        sim.create_scene(
            auto_build=False,
            camera=CameraConfig(
                camera_pos=(1.2, -1.2, 0.9),
                camera_lookat=(0.35, 0.0, 0.25),
                camera_fov=45,
                max_FPS=60,
            ),
            sim_options=SimOptionsConfig(dt=DT, substeps=1, gravity=(0.0, 0.0, -9.81)),
            rigid_options=RigidOptionsConfig(
                iterations=100,
                ls_iterations=100,
                noslip_iterations=5,
                constraint_timeconst=0.01,
                tolerance=1e-6,
                dt=DT,
                enable_collision=True,
                enable_joint_limit=True,
                max_collision_pairs=1024,
            ),
            show_viewer=vis,
            enable_unity_sync=False,
            **scene_kwargs,
        )
        sim.build_scene(sync_entity_pose=True)
        indices = robot.get_joint_indices(list(JOINTS_FR3))
        robot.set_dofs_position(FR3_INITIAL_POSE, indices)
        robot.set_joint_gains(
            [4500, 4500, 3500, 3500, 2000, 2000, 2000, 100, 100],
            [450, 450, 350, 350, 200, 200, 200, 10, 10],
            indices,
        )
        robot.control_joint_positions(FR3_INITIAL_POSE, indices)

        t0 = time.perf_counter()
        target = list(TARGET_EE_POS)
        for step_idx in range(steps):
            if step_idx % 5 == 0:
                q, *_ = robot.inverse_kinematics(
                    target,
                    EE_LINK,
                    init_qpos=np.asarray(robot.get_dof_positions()).reshape(-1),
                )
                q_arr = np.asarray(q, dtype=float).reshape(-1)
                if q_arr.size <= max(indices) or not np.isfinite(q_arr).all():
                    raise RuntimeError(f"Non-finite IK solution at step {step_idx}")
                robot.control_joint_positions(
                    q_arr[indices[:7]], joint_indices=indices[:7]
                )
            sim.step()
        wall_s = max(time.perf_counter() - t0, 1e-9)

        ee_pos = np.asarray(robot.get_link_pose(EE_LINK)[0], dtype=float).reshape(3)
        cube_pos = np.asarray(cube.get_pos(), dtype=float).reshape(3)
        ik_error = float(np.linalg.norm(ee_pos - np.asarray(TARGET_EE_POS, dtype=float)))
        return {
            "ok": True,
            "backend": backend,
            "solver": newton_solver if backend == "newton" else "native",
            "steps": steps,
            "ee_pos": [round(float(v), 6) for v in ee_pos],
            "ik_error_m": round(ik_error, 6),
            "cube_pos": [round(float(v), 6) for v in cube_pos],
            "cube_rest_z_m": round(float(cube_pos[2]), 6),
            "step_wall_s": round(wall_s, 4),
            "steps_per_sec": round(steps / wall_s, 2),
            "ms_per_step": round((wall_s / steps) * 1000.0, 3),
        }
    finally:
        sim.close_scene()


def _run_worker_subprocess(
    alias: str,
    *,
    steps: int,
    newton_solver: str,
    vis: bool,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmpdir:
        worker_out = Path(tmpdir) / f"{alias}.json"
        cmd = [
            sys.executable,
            "-m",
            "examples.basic.cross_backend_parity",
            "--single-backend",
            alias,
            "--steps",
            str(steps),
            "--newton-solver",
            newton_solver,
            "--worker-output",
            str(worker_out),
        ]
        if vis:
            cmd.append("-v")
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if worker_out.is_file():
            payload = json.loads(worker_out.read_text(encoding="utf-8"))
            if proc.returncode != 0:
                payload["ok"] = False
                payload["stderr_tail"] = proc.stderr.strip()[-400:]
            return payload
        return {
            "ok": False,
            "backend": _ALIAS_TO_NAME[alias],
            "error": proc.stderr.strip()[-500:] or f"Worker exited with {proc.returncode}",
        }


def _print_table(summary: dict[str, Any]) -> None:
    print(
        "\n| Backend | Solver | IK Error (m) | Cube Z (m) | Steps/s | ms/step | Status |"
    )
    print("| --- | --- | ---: | ---: | ---: | ---: | --- |")
    for item in summary["results"]:
        if item.get("ok"):
            status = "PASS" if item.get("within_bounds") else "FAIL"
            print(
                f"| {item['backend']} | {item['solver']} | "
                f"{item['ik_error_m']:.5f} | {item['cube_rest_z_m']:.5f} | "
                f"{item['steps_per_sec']:.1f} | {item['ms_per_step']:.2f} | {status} |"
            )
        else:
            print(
                f"| {item['backend']} | - | - | - | - | - | ERROR: {item.get('error', '')} |"
            )
    print(
        f"\nCross-backend parity: passed={summary['passed']} "
        f"max_ee_diff={summary['max_ee_pairwise_diff_m']}m "
        f"max_cube_z_diff={summary['max_cube_z_pairwise_diff_m']}m"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backends",
        nargs="+",
        choices=("g", "m", "n"),
        default=None,
        help="Backends to compare (default: all installed among g, m, n).",
    )
    parser.add_argument(
        "--newton-solver",
        choices=("auto", "xpbd", "mujoco", "steel"),
        default="steel",
        help="Newton solver when running backend n (default: steel).",
    )
    parser.add_argument("--steps", type=int, default=350)
    parser.add_argument("--ee-tol-m", type=float, default=0.025)
    parser.add_argument("--cube-z-tol-m", type=float, default=0.015)
    parser.add_argument("-v", "--vis", action="store_true", help="Show the native viewer")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--single-backend", choices=("g", "m", "n"), help=argparse.SUPPRESS)
    parser.add_argument("--worker-output", type=Path, help=argparse.SUPPRESS)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.steps < 10:
        raise ValueError("--steps must be >= 10")

    if args.single_backend is not None:
        result = _run_single_backend(
            args.single_backend,
            steps=args.steps,
            newton_solver=args.newton_solver,
            vis=args.vis,
        )
        if args.worker_output is not None:
            args.worker_output.parent.mkdir(parents=True, exist_ok=True)
            args.worker_output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        else:
            print(json.dumps(result, indent=2))
        raise SystemExit(0 if result.get("ok") else 1)

    backends = args.backends or installed_backend_aliases()
    if not backends:
        raise RuntimeError("No simulation backends installed.")

    results = [
        _run_worker_subprocess(
            alias,
            steps=args.steps,
            newton_solver=args.newton_solver,
            vis=args.vis,
        )
        for alias in backends
    ]
    summary = summarize_parity(
        results,
        ee_tol_m=args.ee_tol_m,
        cube_z_tol_m=args.cube_z_tol_m,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _print_table(summary)
    raise SystemExit(0 if summary["passed"] else 1)


if __name__ == "__main__":
    main()
