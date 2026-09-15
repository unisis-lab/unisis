"""Reproduce 11.mp4: right cup into middle, then left into right.

Run from the repository root:
    uv run python examples/synthesis/demo/franka_stack_cups.py

The 2.63 s reference contains stacking only. Robot motions deliberately take
longer. The original scene is loaded unchanged; one table-mounted Franka is
registered before scene creation. Grasps use contact/friction, without welding
or teleporting cups. Cartesian keypoints are executed with slow, continuous IK.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from unisis.synthesis.utils import (
    BaseEnvConfig,
    GenesisFrankaAdapter,
    UnisisBaseEnv,
    close_gripper,
    open_gripper,
)
from unisis.synthesis.utils.engines.grasp.geometry import (
    extract_entity_trimesh,
    quat_to_rotmat_wxyz,
    rotmat_to_quat_wxyz,
    to_numpy,
)

ROOT = Path(__file__).resolve().parents[3]
SCENE = ROOT / "assets/GPT6/stack_unstack_cups_11/stack_unstack_cups_11_gpt6.yaml"
LEFT, MIDDLE, RIGHT = "cup_01_left", "cup_02_middle", "cup_03_right"
TABLE_Z = 0.98918224
# The table spans approximately x=[-0.39, 0.74], y=[-0.15, 0.72].
# Face +Y: the three cups are about 0.50 m in front of the base.
BASE_POSITION = (-0.03117946, -0.04, TABLE_Z)
HOME_QPOS = [0.0, -0.161, 0.0, -2.444, 0.0, 2.227, 0.785, 0.04, 0.04]


def cup_position(env: UnisisBaseEnv, name: str) -> np.ndarray:
    return to_numpy(env.require_entity(name).get_pos()).reshape(3).copy()


def check_upright(env: UnisisBaseEnv, name: str) -> None:
    rotation = quat_to_rotmat_wxyz(env.require_entity(name).get_quat())
    if rotation[2, 2] < np.cos(np.deg2rad(15.0)):
        raise RuntimeError(
            f"{name} tilt={np.rad2deg(np.arccos(np.clip(rotation[2, 2], -1, 1))):.1f} degrees; stopping."
        )


def report(env, label, name):
    rotation = quat_to_rotmat_wxyz(env.require_entity(name).get_quat())
    print(
        label,
        name,
        cup_position(env, name).round(4),
        "tilt",
        round(float(np.rad2deg(np.arccos(np.clip(rotation[2, 2], -1, 1)))), 2),
        flush=True,
    )


def upright_correction(env, name, target_axis=(0, 0, 1)):
    axis = quat_to_rotmat_wxyz(env.require_entity(name).get_quat())[:, 2]
    cross = np.cross(axis, target_axis)
    sine = np.linalg.norm(cross)
    if sine < 1e-8:
        return np.eye(3)
    return Rotation.from_rotvec(
        cross / sine * np.arctan2(sine, np.dot(axis, target_axis))
    ).as_matrix()


def move_hand(env, target, quat=None, speed=0.035):
    adapter = env.require_robot_adapter()
    start, initial_quat = adapter.get_ee_pose()
    quat = initial_quat if quat is None else np.asarray(quat)
    target = np.asarray(target)
    rotations = Rotation.from_quat(np.array([initial_quat, quat])[:, [1, 2, 3, 0]])
    slerp = Slerp([0, 1], rotations)
    angle = (rotations[0].inv() * rotations[1]).magnitude()
    duration = max(0.5, 1.5 * np.linalg.norm(target - start) / speed, angle / 0.4)
    qpos = adapter.get_current_qpos()
    for t in np.linspace(0, 1, int(np.ceil(duration / 0.02)) + 1)[1:]:
        alpha = t * t * (3 - 2 * t)
        q = slerp(alpha).as_quat()[[3, 0, 1, 2]]
        qpos = adapter.solve_ik_to_pose(
            target_pos=start + alpha * (target - start),
            target_quat=q,
            init_qpos=qpos,
            pos_tol=0.0005,
            rot_tol=0.005,
            max_samples=1,
        )
        adapter.control_motion_qpos(qpos)
        env.step(20)
    env.step(300)
    actual, _ = adapter.get_ee_pose()
    if np.linalg.norm(actual - target) > 0.008:
        raise RuntimeError(
            f"IK target tracking failed: target={target}, actual={actual}"
        )


def translate(
    env: UnisisBaseEnv, delta: np.ndarray | tuple, *, step: float = 0.002
) -> None:
    current, _ = env.require_robot_adapter().get_ee_pose()
    move_hand(env, current + np.asarray(delta), speed=0.025 if step < 0.002 else 0.05)


def move_cup(env, name, target, target_axis=(0, 0, 1)):
    """Servo the held cup pose, compensating slip at the tapered rim."""
    start = cup_position(env, name)
    target = np.asarray(target)
    count = max(1, int(np.ceil(np.linalg.norm(target - start) / 0.006)))
    adapter = env.require_robot_adapter()
    for alpha in np.concatenate((np.linspace(0, 1, count + 1)[1:], np.ones(3))):
        goal = start + alpha * (target - start)
        current = cup_position(env, name)
        correction = upright_correction(env, name, target_axis)
        hand_pos, hand_quat = adapter.get_ee_pose()
        move_hand(
            env,
            goal + correction @ (hand_pos - current),
            rotmat_to_quat_wxyz(correction @ quat_to_rotmat_wxyz(hand_quat)),
            speed=0.025,
        )


def check_nested(env: UnisisBaseEnv, source: str, receiver: str) -> None:
    check_upright(env, source)
    check_upright(env, receiver)
    offset = cup_position(env, source) - cup_position(env, receiver)
    # Genesis recentres these meshes at their centres of mass. The three cups
    # have the same height and nearly identical local vertical bounds.
    if np.linalg.norm(offset[:2]) > 0.012 or not 0.008 < offset[2] < 0.075:
        raise RuntimeError(
            f"Nesting check failed for {source} in {receiver}: offset={offset.tolist()}"
        )


def nest_cup(
    env: UnisisBaseEnv, source: str, receiver: str, release_gap: float
) -> None:
    print(f"Stacking {source} into {receiver}", flush=True)
    check_upright(env, source)
    check_upright(env, receiver)
    start = cup_position(env, source)
    open_gripper(env)
    adapter = env.require_robot_adapter()
    mesh = extract_entity_trimesh(env.require_entity(source))
    # Use the loaded mesh: Genesis recentres GLB geometry around its COM.
    center = start + np.array([0, -0.042, mesh.bounds[1, 2] - 0.012])
    quat = np.array([0.0, 1.0, 0.0, 0.0])
    hand, _ = adapter.grasp_center_to_hand_pose(center, quat)
    move_hand(env, hand + [0, 0, 0.16], quat)
    open_gripper(env, gripper_width=0.035)
    move_hand(env, hand, quat)
    report(env, "approached", source)
    close_gripper(env, grasp_force=(-8.0, -8.0))
    report(env, "closed", source)
    translate(env, (0.0, 0.0, 0.16))
    report(env, "lifted", source)
    if cup_position(env, source)[2] - start[2] < 0.10:
        raise RuntimeError(f"{source} did not follow the gripper during lift.")
    # Correct the small rotation induced by squeezing a tapered cup wall.
    for _ in range(3):
        cup_rot = quat_to_rotmat_wxyz(env.require_entity(source).get_quat())
        if cup_rot[2, 2] > np.cos(np.deg2rad(2.0)):
            break
        hand_pos, hand_quat = adapter.get_ee_pose()
        pivot = cup_position(env, source)
        correction = upright_correction(env, source)
        move_hand(
            env,
            pivot + correction @ (hand_pos - pivot),
            rotmat_to_quat_wxyz(correction @ quat_to_rotmat_wxyz(hand_quat)),
        )
    report(env, "uprighted", source)
    check_upright(env, source)

    # Use measured object origins so the off-centre rim grasp is preserved.
    # First clear the receiver vertically, then translate horizontally.
    receiver_pos = cup_position(env, receiver)
    source_pos = cup_position(env, source)
    safe_z = max(source_pos[2], receiver_pos[2] + 0.14)
    translate(env, (0.0, 0.0, safe_z - source_pos[2]))
    source_pos = cup_position(env, source)
    receiver_axis = quat_to_rotmat_wxyz(env.require_entity(receiver).get_quat())[:, 2]
    above = receiver_pos + receiver_axis * (
        (source_pos[2] - receiver_pos[2]) / receiver_axis[2]
    )
    move_cup(env, source, above, receiver_axis)
    report(env, "aligned", source)
    offset = cup_position(env, source) - cup_position(env, receiver)
    if np.linalg.norm(np.cross(offset, receiver_axis)) > 0.008:
        raise RuntimeError(
            f"{source} is not aligned above {receiver}: {offset.tolist()}"
        )

    # Shallow insertion leaves room for the outer finger above the lower rim.
    # Release before hard seating; gravity completes the nesting motion.
    target = cup_position(env, receiver) + receiver_axis * release_gap
    move_cup(env, source, target, receiver_axis)
    for _ in range(3):
        error = target - cup_position(env, source)
        if np.linalg.norm(error) < 0.001:
            break
        translate(env, error)
    report(env, "inserted", source)
    # Idealised finger release removes the thin-wall contact without imparting
    # a sideways impulse. Only finger joints are reset, never object poses.
    adapter.open_gripper(0.08)
    adapter.get_backend_robot().set_dofs_position(
        np.array([0.04, 0.04]), dofs_idx_local=adapter.fingers_dof, zero_velocity=True
    )
    env.step(600)
    report(env, "opened", source)
    translate(env, (0.0, 0.0, 0.16))
    env.step(1200)
    report(env, "released", source)
    report(env, "receiver", receiver)
    check_nested(env, source, receiver)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-yaml", type=Path, default=SCENE)
    parser.add_argument(
        "--headless", action="store_true", help="Disable the Genesis viewer."
    )
    parser.add_argument(
        "--unity", action="store_true", help="Also enable Unity scene sync."
    )
    parser.add_argument(
        "--video", type=Path, help="Record the simulation to an MP4 file."
    )
    parser.add_argument(
        "--base-position",
        type=float,
        nargs=3,
        default=BASE_POSITION,
        metavar=("X", "Y", "Z"),
    )
    parser.add_argument(
        "--base-yaw", type=float, default=90.0, help="Base yaw in degrees."
    )
    parser.add_argument(
        "--release-gap",
        type=float,
        default=0.11,
        help="Vertical cup-origin separation before release, in metres (default: 0.11).",
    )
    parser.add_argument(
        "--setup-only",
        action="store_true",
        help="Build and display the scene without manipulating cups.",
    )
    parser.add_argument(
        "--hold-seconds", type=float, default=5.0, help="Final simulated display time."
    )
    args = parser.parse_args()
    if not 0.10 <= args.release_gap <= 0.14:
        parser.error("--release-gap must be between 0.10 and 0.14 metres")
    if not np.isfinite(args.hold_seconds) or args.hold_seconds < 0:
        parser.error("--hold-seconds must be finite and non-negative")
    if not np.all(np.isfinite([*args.base_position, args.base_yaw])):
        parser.error("base position and yaw must be finite")
    return args


def main() -> None:
    args = parse_args()
    scene_path = args.scene_yaml.expanduser().resolve()
    if not scene_path.is_file():
        raise FileNotFoundError(scene_path)
    env = UnisisBaseEnv(
        BaseEnvConfig(
            genesis_precision="32",
            genesis_vis_options_kwargs={"ambient_light": (0.7, 0.7, 0.7)},
            show_viewer=not args.headless,
            enable_unity_sync=args.unity,
            add_recording_camera=args.video is not None,
            recording_fps=15,
            recording_camera_res=(640, 480),
            recording_camera_pos=(0.6, -0.2, 1.65),
            recording_camera_lookat=(-0.03, 0.45, 1.12),
        )
    )
    try:
        env.initialize()
        half_yaw = np.deg2rad(args.base_yaw) / 2.0
        env.add_robot(
            {
                "id": "franka",
                "type": "mjcf",
                "file": "xml/franka_emika_panda/panda.xml",
                "position": list(args.base_position),
                "rotation": [
                    float(np.cos(half_yaw)),
                    0.0,
                    0.0,
                    float(np.sin(half_yaw)),
                ],
                "fixed": True,
            },
            adapter_cls=GenesisFrankaAdapter,
            adapter_kwargs={"default_qpos": HOME_QPOS},
        )
        env.load_scene_from_yaml(scene_path)
        if args.video:
            env.start_recording()
        env.step(800)
        if not args.setup_only:
            middle_start = cup_position(env, MIDDLE)
            nest_cup(env, RIGHT, MIDDLE, args.release_gap)
            nest_cup(env, LEFT, RIGHT, args.release_gap)
            check_nested(env, RIGHT, MIDDLE)
            check_nested(env, LEFT, RIGHT)
            if np.linalg.norm(cup_position(env, MIDDLE) - middle_start) > 0.02:
                raise RuntimeError(
                    "The bottom cup moved more than 2 cm from its initial position."
                )
            print("Completed: middle (bottom), right (middle), left (top).", flush=True)
        env.step(args.hold_seconds * 1000.0)
    finally:
        if args.video and env._is_recording:
            env.stop_recording(args.video)
        env.close()


if __name__ == "__main__":
    main()
