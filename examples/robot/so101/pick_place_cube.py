"""SO101 physically picks up a 30 mm cube and places it in region B.

No object attachments or pose resets after initialization. Uses the native viewer.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from examples.robot.so101._collision_model import collision_model
from examples.robot.so101.joint_control import JOINTS
from unisis import Unisis, simulation_substep
from unisis.engine.config import (
    CameraConfig,
    Device,
    RigidOptionsConfig,
    SimOptionsConfig,
)

DT = 0.001
SIZE = 0.03
TABLE = 0.04
A = np.array([0.23, 0.0, TABLE + SIZE / 2])
B = np.array([0.21, 0.06, TABLE + SIZE / 2])
# From the existing SO101 purple-die example: the fixed inner face is at TCP;
# the moving jaw opens along TCP -X. With Ry(pi), that is world +X.
FACE_OFFSET = SIZE / 2 + 0.003
TIP_HEIGHT = TABLE + 0.015
OPEN = 0.8
CLOSED = 0.1
# Downward, open-jaw ready pose above A; avoids sweeping through the cube at startup.
INITIAL = [-0.00217934, -0.10123770, 0.02988861, 1.64214993, 0.04649384, OPEN]


def placement_ok(final, recent):
    final, recent = np.asarray(final), np.asarray(recent)
    return bool(final.shape == (3,) and recent.shape == (50, 3)
                and np.isfinite(final).all() and np.isfinite(recent).all()
                and np.linalg.norm(final[:2] - B[:2]) < 0.015
                and abs(final[2] - B[2]) < 0.005
                and np.max(np.linalg.norm(recent - final, axis=1)) < 0.003)


def held_cube_stable(positions):
    """During the final 0.4s commanded hold, reject >2mm object motion."""
    positions = np.asarray(positions)
    return bool(positions.shape == (20, 3) and np.isfinite(positions).all()
                and np.max(np.linalg.norm(positions - positions[-1], axis=1)) < 0.002)


def run(args):
    backend = {"g": "genesis", "m": "mujoco", "n": "newton"}[args.backend]
    sim = Unisis(backend=backend, device=Device.CPU, service=None)
    history = []
    try:
        sim.initialize()
        sim.add_entity({"type": "plane"})
        config = {"type": "urdf", "file": str(collision_model()), "use_fixed_base": True,
                  "links_to_keep": ["gripper_frame_link"]}
        if args.backend == "n":
            config["approximate_meshes"] = "convex_hull"
        robot = sim.add_entity(config)
        sim.add_entity({"type": "box", "size": [0.14, 0.2, TABLE],
                        "position": [0.23, 0.03, TABLE / 2], "fixed": True,
                        "surface_color": [0.4, 0.3, 0.2]})
        cube = sim.add_entity({"type": "box", "size": [SIZE] * 3,
                               "position": A.tolist(), "density": 300, "friction": 1.0,
                               "surface_color": [0.6, 0.2, 0.9]})
        sim.add_entity({"type": "box", "size": [0.06, 0.06, 0.0005],
                        "position": [B[0], B[1], TABLE + 0.00025], "fixed": True,
                        "collision": False, "surface_color": [0.2, 0.7, 0.3]})
        scene_kwargs = {}
        if args.backend == "n":
            scene_kwargs["newton_solver"] = getattr(args, "newton_solver", None) or "steel"
        sim.create_scene(auto_build=False, show_viewer=args.vis, enable_unity_sync=False,
                         camera=CameraConfig(camera_pos=(0.55, -0.5, 0.4),
                                             camera_lookat=(0.16, 0.02, 0.10), res=(800, 600)),
                         sim_options=SimOptionsConfig(dt=DT, substeps=1),
                         rigid_options=RigidOptionsConfig(iterations=100),
                         **scene_kwargs)
        sim.build_scene()
        ids = robot.get_joint_indices(list(JOINTS))
        robot.set_joint_gains([40] * 5 + [5], [2] * 5 + [0.2], ids)
        robot.set_dofs_position(INITIAL, ids)
        robot.control_joint_positions(INITIAL, ids)
        tick = 0

        def step(phase):
            nonlocal tick
            start = time.monotonic()
            simulation_substep(sim, backend=backend, substep_index=tick % 20,
                               substeps_per_policy_frame=20)
            tick += 1
            pos = np.asarray(cube.get_pos()).reshape(3)
            if not np.isfinite(pos).all():
                raise RuntimeError("Non-finite cube state")
            if tick % 20 == 0:
                history.append({"phase": phase, "time": tick * DT, "cube": pos.tolist()})
            if args.vis:
                if not sim.is_interactive_viewer_running():
                    raise KeyboardInterrupt
                time.sleep(max(0, DT - (time.monotonic() - start)))

        def hold(phase, seconds):
            for _ in range(round(seconds / DT)):
                step(phase)

        def move(phase, target):
            start = np.asarray(robot.get_link_pose("gripper_frame_link")[0]).reshape(3)
            for i in range(1500):
                if i % 20 == 0 or i == 1499:
                    u = (i + 1) / 1500
                    pos = start + (target - start) * (u * u * (3 - 2 * u))
                    q = np.asarray(robot.inverse_kinematics(pos.tolist(), "gripper_frame_link",
                        target_quat=[0, 0, 1, 0],
                        init_qpos=np.asarray(robot.get_dof_positions()).reshape(-1))[0]).reshape(-1)
                    robot.control_joint_positions(q[ids[:5]], ids[:5])
                step(phase)
            hold(phase, 0.4)
            actual = np.asarray(robot.get_link_pose("gripper_frame_link")[0]).reshape(3)
            error = np.linalg.norm(actual - target)
            print(f"[{phase}] TCP error={error:.4f}m cube={cube.get_pos()}", flush=True)
            if error > 0.01:
                raise RuntimeError(f"{phase}: TCP missed target by {error:.4f}m")
            if phase in ("lift", "carry"):
                held = [h["cube"] for h in history if h["phase"] == phase][-20:]
                if not held_cube_stable(held):
                    raise RuntimeError(f"{phase}: cube moved more than 2mm during the hold")

        grasp = np.array([A[0] - FACE_OFFSET, A[1], TIP_HEIGHT])
        place = np.array([B[0] - FACE_OFFSET, B[1], TIP_HEIGHT + 0.002])
        high_a, high_b = grasp + [0, 0, 0.032], place + [0, 0, 0.032]
        hold("settle", 0.3)
        move("approach", high_a)
        move("descend", grasp)
        for i in range(1000):
            robot.control_joint_positions([OPEN + (CLOSED - OPEN) * (i + 1) / 1000], ids[5:])
            step("close")
        hold("close", 0.5)
        move("lift", high_a)
        lift = np.asarray(cube.get_pos()).reshape(3)
        if lift[2] < A[2] + 0.025:
            raise RuntimeError(f"No physical lift: {lift}")
        move("carry", high_b)
        carry = np.asarray(cube.get_pos()).reshape(3)
        if carry[2] < B[2] + 0.025 or np.linalg.norm(carry[:2] - B[:2]) > 0.02:
            raise RuntimeError(f"Lost cube during transport: {carry}")
        # Place using the measured object-to-TCP offset, including vertical slip.
        tcp = np.asarray(robot.get_link_pose("gripper_frame_link")[0]).reshape(3)
        place = B + [0, 0, 0.002] - (carry - tcp)
        move("lower", place)
        opening = float(np.asarray(robot.get_dof_positions(ids[5:])).reshape(-1)[0])
        for i in range(1000):
            robot.control_joint_positions([opening + (OPEN - opening) * (i + 1) / 1000], ids[5:])
            step("release")
        hold("release", 0.5)
        move("retract", high_b)
        hold("settle_final", 1)
        final = np.asarray(cube.get_pos()).reshape(3)
        recent = [h["cube"] for h in history if h["phase"] == "settle_final"]
        ok = placement_ok(final, recent)
        print(f"[result] {backend}: {'SUCCESS' if ok else 'FAIL'} final={final}", flush=True)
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
    parser.add_argument(
        "--newton-solver",
        choices=("auto", "xpbd", "mujoco", "steel"),
        default=None,
        help="Newton solver override (default: steel when -b n)",
    )
    parser.add_argument("-v", "--vis", action="store_true")
    parser.add_argument("--keep-open", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("outputs/so101-pick-place/trajectory.json"))
    args = parser.parse_args()
    if args.newton_solver is not None and args.backend != "n":
        parser.error("--newton-solver requires -b n")
    if args.keep_open and not args.vis:
        parser.error("--keep-open requires -v")
    raise SystemExit(0 if run(args) else 1)


if __name__ == "__main__":
    main()
