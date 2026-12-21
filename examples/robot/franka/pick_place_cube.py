"""Physical pick-and-place on Genesis, MuJoCo and Newton; no object attachment.

Run with -b g|m|n -v. Uses CPU and no client; exits nonzero on task failure.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from examples.robot.franka._model import FR3_INITIAL_POSE, FR3_URDF, JOINTS_FR3
from unisis import Unisis, simulation_substep
from unisis.engine.config import (
    CameraConfig,
    Device,
    RigidOptionsConfig,
    SimOptionsConfig,
)

DT = 0.001
SIZE = 0.05
TABLE = 0.10
A = np.array([0.5, -0.1, TABLE + SIZE / 2])
B = np.array([0.5, 0.15, TABLE + SIZE / 2])
# Hand origin -> finger origin (0.0584) -> rubber pad centre (0.04525), from URDF.
PAD_OFFSET = 0.10365


def placement_ok(final, recent):
    final, recent = np.asarray(final), np.asarray(recent)
    return bool(final.shape == (3,) and recent.ndim == 2 and recent.shape[0] >= 50
                and recent.shape[1] == 3 and np.isfinite(recent).all()
                and np.isfinite(final).all()
                and np.linalg.norm(final[:2] - B[:2]) < 0.025
                and abs(final[2] - B[2]) < 0.01
                and np.max(np.linalg.norm(recent - final, axis=1)) < 0.005)


def run(args):
    sim = Unisis(backend={"g": "genesis", "m": "mujoco", "n": "newton"}[args.backend],
                 device=Device.CPU, service=None)
    history = []
    try:
        sim.initialize()
        sim.add_entity({"type": "plane"})
        robot_config = {"type": "urdf", "file": FR3_URDF,
                        "use_fixed_base": True, "links_to_keep": ["fr3_hand"]}
        if args.backend == "n":
            robot_config["approximate_meshes"] = "convex_hull"
        robot = sim.add_entity(robot_config)
        sim.add_entity({"type": "box", "size": [0.4, 0.55, TABLE],
                        "position": [0.5, 0.025, TABLE / 2], "fixed": True,
                        "surface_color": [0.4, 0.3, 0.2]})
        cube = sim.add_entity({"type": "box", "size": [SIZE] * 3,
                               "position": A.tolist(), "density": 300,
                               "friction": 1.0, "surface_color": [0.2, 0.6, 0.9]})
        sim.create_scene(auto_build=False, show_viewer=args.vis, enable_unity_sync=False,
                         camera=CameraConfig(camera_pos=(1.1, -0.9, 0.8),
                                             camera_lookat=(0.5, 0.025, 0.2), res=(640, 480)),
                         sim_options=SimOptionsConfig(dt=DT, substeps=1),
                         rigid_options=RigidOptionsConfig(iterations=args.iterations, ls_iterations=100,
                             noslip_iterations=5, constraint_timeconst=0.01, tolerance=1e-6))
        sim.build_scene()
        ids = robot.get_joint_indices(list(JOINTS_FR3))
        robot.set_joint_gains([4500, 4500, 3500, 3500, 2000, 2000, 2000, 400, 400],
                              [450, 450, 350, 350, 200, 200, 200, 20, 20], ids)
        robot.set_dofs_position(FR3_INITIAL_POSE, ids)
        robot.control_joint_positions(FR3_INITIAL_POSE, ids)
        tick = 0
        task_started = time.perf_counter()

        def step(phase):
            nonlocal tick
            start = time.monotonic()
            # Newton viewer refresh: 50 Hz.
            simulation_substep(sim, backend="newton" if args.backend == "n" else args.backend,
                               substep_index=tick % 20, substeps_per_policy_frame=20)
            tick += 1
            pos = np.asarray(cube.get_pos()).reshape(3)
            if not np.isfinite(pos).all():
                raise RuntimeError("Non-finite cube state")
            if tick % 20 == 0:
                history.append({"phase": phase, "time": tick * DT, "cube": pos.tolist()})
            if args.vis:
                if not sim.is_interactive_viewer_running():
                    raise KeyboardInterrupt
                time.sleep(max(0, DT * args.slow - (time.monotonic() - start)))

        def hold(phase, seconds):
            for _ in range(round(seconds / DT)):
                step(phase)

        def move(phase, target, seconds=1.5):
            start = np.asarray(robot.get_link_pose("fr3_hand")[0]).reshape(3)
            count = round(seconds / DT)
            for i in range(count):
                if i % 20 == 0 or i == count - 1:
                    u = (i + 1) / count
                    pos = start + (np.asarray(target) - start) * (u * u * (3 - 2 * u))
                    q = np.asarray(robot.inverse_kinematics(pos.tolist(), "fr3_hand",
                        target_quat=[0, 1, 0, 0],
                        init_qpos=np.asarray(robot.get_dof_positions()).reshape(-1))[0]).reshape(-1)
                    robot.control_joint_positions(q[ids[:7]], ids[:7])
                step(phase)
            hold(phase, 0.4)
            actual = np.asarray(robot.get_link_pose("fr3_hand")[0]).reshape(3)
            error = float(np.linalg.norm(actual - target))
            print(f"[{phase}] hand error={error:.4f}m cube={cube.get_pos()}", flush=True)
            if error > 0.015:
                raise RuntimeError(f"{phase}: servo/IK missed target by {error:.4f}m")

        grasp = A + [0, 0, PAD_OFFSET]
        place = B + [0, 0, PAD_OFFSET + 0.003]
        high_a = grasp + [0, 0, 0.15]
        high_b = place + [0, 0, 0.15]
        hold("settle", 0.3)
        move("approach", high_a)
        move("descend", grasp)
        for i in range(1000):
            opening = 0.04 + (0.012 - 0.04) * (i + 1) / 1000
            robot.control_joint_positions([opening] * 2, ids[7:])
            step("close")
        hold("close", 0.5)
        move("lift", high_a)
        lift = np.asarray(cube.get_pos()).reshape(3).copy()
        if lift[2] < A[2] + 0.08:
            raise RuntimeError(f"No physical lift: cube={lift}")
        move("carry", high_b)
        carry = np.asarray(cube.get_pos()).reshape(3).copy()
        if carry[2] < B[2] + 0.08 or np.linalg.norm(carry[:2] - B[:2]) > 0.03:
            raise RuntimeError(f"Lost cube during transport: {carry}")
        move("lower", place)
        robot.control_joint_positions([0.04, 0.04], ids[7:])
        hold("release", 0.7)
        move("retract", high_b)
        hold("settle_final", 1.0)
        final = np.asarray(cube.get_pos()).reshape(3)
        recent = np.array([h["cube"] for h in history if h["phase"] == "settle_final"])
        ok = placement_ok(final, recent)
        print(f"[result] {args.backend}: {'SUCCESS' if ok else 'FAIL'} final={final} "
              f"iterations={args.iterations} task_seconds={time.perf_counter() - task_started:.3f}",
              flush=True)
        if args.vis and args.keep_open:
            while sim.is_interactive_viewer_running():
                step("view")
        return ok
    finally:
        try:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(history, indent=2))
        finally:
            sim.close_scene()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-b", "--backend", choices=("g", "m", "n"), default="g")
    parser.add_argument("-v", "--vis", action="store_true")
    parser.add_argument("--slow", type=float, default=1, help="Viewer wall-time multiplier")
    parser.add_argument("--keep-open", action="store_true")
    parser.add_argument("--iterations", type=int, default=100,
                        help="Solver iteration budget (XPBD runs this many every step)")
    parser.add_argument("--output", type=Path, default=Path("outputs/pick-place/trajectory.json"))
    args = parser.parse_args()
    if args.keep_open and not args.vis:
        parser.error("--keep-open requires -v")
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    if not np.isfinite(args.slow) or args.slow <= 0:
        parser.error("--slow must be positive")
    raise SystemExit(0 if run(args) else 1)


if __name__ == "__main__":
    main()
