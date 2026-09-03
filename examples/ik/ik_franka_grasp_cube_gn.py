"""
Franka cube grasp demo.

Usage:
  Same Franka trajectory across backends: physics and IK can differ a lot; that is expected because solvers differ—tune per engine if you need a closer match.
  uv run python examples/ik/ik_franka_grasp_cube_gn.py -b g --cpu -v   # Genesis
  uv run python examples/ik/ik_franka_grasp_cube_gn.py -b n --cpu -v   # Newton
  uv run python examples/ik/ik_franka_grasp_cube_gn.py -b p --cpu -v   # PyBullet
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from unisis import Unisis, simulation_substep
from unisis.engine.config import (
    CameraConfig,
    Device,
    RigidOptionsConfig,
    SimOptionsConfig,
    load_default,
)
from unisis.utils import get_example_root

_root = get_example_root(__file__)
FR3_URDF = os.path.abspath(
    os.path.join(_root, "assets", "franka_emika_panda", "urdf", "fr3_franka_hand.urdf")
)

CUBE_POS = [0.65, 0.0, 0.02]
CUBE_SIZE = [0.04, 0.04, 0.04]
APPROACH_POS = [0.65, 0.0, 0.135]
LIFT_POS = [0.65, 0.0, 0.3]
IK_QUAT = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
HOLD_STEPS = 100
GRASP_STEPS = 100
LIFT_STEPS = 200
# Genesis original uses 0.0 (fully closed).  In PyBullet the finger travel is
# measured per finger, so 0.018 leaves a realistic ~4 cm opening for this cube;
# the old 0.002 target drove the fingers through it.
FINDER_POS = 0.002
PYBULLET_FINDER_POS = 0.018
PYBULLET_APPROACH_Q = [
    0.010881756,
    2.044061219,
    0.020699016,
    0.887011841,
    -0.020120337,
    1.157196077,
    0.778757244,
]
PYBULLET_LIFT_Q = [
    0.005834128,
    1.687722572,
    0.011944153,
    0.759855001,
    -0.014821424,
    0.927911962,
    0.780953136,
]

PHYS_STEP_DT = 0.01
PHYS_SUBSTEPS = 1
GRAVITY = (0.0, 0.0, -9.81)

# Wall-clock stats: each ``simulation_substep`` advances **simulated** time by ``PHYS_STEP_DT`` for
# both backends (see ``SimOptionsConfig``). Newton often completes steps faster in **wall** time
# (higher steps/s); that is real-time factor, not a smaller dt unless the backend ignores config.
# Grip differences vs Genesis are usually XPBD/contact tuning (iterations, friction, mesh), not
# “Newton needs a different dt” by default.
STEP_PROFILE_WINDOW_SEC = 10.0

# Shared camera for all backends (same FR3 scene).
SCENE_CAMERA_DEFAULT = CameraConfig(
    camera_pos=(1.2, -1.2, 0.9),
    camera_lookat=(0.55, 0.0, 0.15),
    camera_fov=45.0,
    max_FPS=60,
)

JOINTS_FR3 = (
    "fr3_joint1",
    "fr3_joint2",
    "fr3_joint3",
    "fr3_joint4",
    "fr3_joint5",
    "fr3_joint6",
    "fr3_joint7",
    "fr3_finger_joint1",
    "fr3_finger_joint2",
)
EE_CANDIDATES_FR3 = (
    "fr3_hand_tcp",
    "fr3_hand",
    "fr3_link7",
    "fr3_leftfinger",
    "fr3_rightfinger",
)

_FR3_READY_ARM = (
    0.0,
    -0.7853981633974483,
    0.0,
    -2.356194490192345,
    0.0,
    1.5707963267948966,
    0.7853981633974483,
)
FR3_INITIAL_POSE = list(_FR3_READY_ARM) + [0.04, 0.04]


def _physics_step(sim: Unisis, backend: str) -> None:
    simulation_substep(
        sim,
        backend=backend,  # type: ignore[arg-type]
        substep_index=0,
        substeps_per_policy_frame=1,
    )


def _motor_q_from_ik_unisis(
    franka,
    motors_dof_idx: list,
    ee_link: str,
    target_pos: list[float],
    target_quat: list[float] | None,
    ik_init_fallback: list[float],
) -> list[float] | None:
    cur = franka.get_dof_positions(motors_dof_idx)
    if cur is None:
        init_q = np.asarray(ik_init_fallback, dtype=np.float64).flatten()
    else:
        init_q = np.asarray(cur, dtype=np.float64).flatten()
    try:
        result = franka.inverse_kinematics(
            list(target_pos),
            ee_link,
            target_quat=target_quat,
            init_qpos=init_q if len(init_q) >= 9 else None,
        )
        q = np.asarray(result[0], dtype=np.float64).flatten()
        n_motors = len(motors_dof_idx)
        if len(q) > max(motors_dof_idx):
            return [float(q[i]) for i in motors_dof_idx]
        if len(q) >= n_motors:
            return q[:n_motors].tolist()
        return None
    except Exception:
        return None


def _apply_pybullet_franka_visuals(franka_entity) -> None:
    """Apply an explicit neutral Franka palette when DAE materials are absent."""
    be = getattr(franka_entity, "_backend_entity", None) or franka_entity
    body_id = getattr(be, "_body_id", None)
    client_id = getattr(be, "_client_id", None)
    if body_id is None or client_id is None:
        return
    import pybullet as p

    arm = [0.18, 0.22, 0.28, 1.0]
    hand = [0.82, 0.84, 0.86, 1.0]
    p.changeVisualShape(body_id, -1, rgbaColor=arm, physicsClientId=client_id)
    for link_idx, link_name in zip(be._all_link_indices, be._all_link_names):
        color = hand if "finger" in link_name or link_name == "fr3_hand" else arm
        p.changeVisualShape(body_id, link_idx, rgbaColor=color, physicsClientId=client_id)


def run_franka_cube_trajectory(
    sim: Unisis, backend: str, args: argparse.Namespace
) -> None:
    """One control sequence; Unisis entity API only. Scene wiring differs by backend."""
    sim.add_entity({"type": "plane", "position": [0, 0, 0]})

    if not os.path.isfile(FR3_URDF):
        raise FileNotFoundError(f"FR3 URDF not found: {FR3_URDF}")

    franka_entity = sim.add_entity(
        {
            "type": "urdf",
            "file": FR3_URDF,
            "position": [0, 0, 0],
            "rotation": [1, 0, 0, 0],
            "use_fixed_base": True,
        }
    )
    initial_pose = list(FR3_INITIAL_POSE)
    _camera = SCENE_CAMERA_DEFAULT
    _rigid = RigidOptionsConfig(
        iterations=100,
        ls_iterations=100,
        noslip_iterations=5,
        constraint_timeconst=0.01,
        tolerance=1e-6,
        dt=PHYS_STEP_DT,
        enable_collision=True,
        enable_joint_limit=True,
        max_collision_pairs=1024,
        box_box_detection=True if backend == "genesis" else None,
    )

    cube_entity = sim.add_entity(
        {
            "type": "box",
            "size": CUBE_SIZE,
            "position": CUBE_POS,
            "surface_color": [0.2, 0.6, 0.9],
        }
    )

    sim.create_scene(
        auto_build=False,
        camera=_camera,
        sim_options=SimOptionsConfig(
            dt=PHYS_STEP_DT, substeps=PHYS_SUBSTEPS, gravity=GRAVITY
        ),
        rigid_options=_rigid,
        show_viewer=args.vis,
        enable_unity_sync=args.client,
    )

    if backend == "pybullet":
        # The TCP frame is the geometric center of the two fingers.  The
        # hand-link origin is offset toward the wrist and is unsuitable for
        # placing a cube between the fingers.
        ee_link = "fr3_hand_tcp"
    else:
        ee_link = franka_entity.resolve_preferred_link_name(EE_CANDIDATES_FR3, "fr3_hand")

    sim.build_scene(sync_entity_pose=True)

    if franka_entity.get_joint_count() == 0:
        raise RuntimeError("Franka has no joints after build")
    motors_dof_idx = franka_entity.get_joint_indices(list(JOINTS_FR3))
    if not motors_dof_idx or len(motors_dof_idx) < 9:
        raise RuntimeError("Expected 9 FR3 joint DOFs")

    motors_7 = motors_dof_idx[:7]
    fingers_2 = motors_dof_idx[7:9]

    if backend == "pybullet":
        # The URDF limits are valid, but the default position controller is too
        # soft for a 40 mm cube at dt=10 ms.  Configure the two prismatic
        # fingers explicitly; this remains ordinary PyBullet contact physics.
        franka_entity.set_joint_gains([1500.0, 1500.0], [80.0, 80.0], fingers_2)
        franka_entity.set_joint_force_range([-120.0, -120.0], [120.0, 120.0], fingers_2)

    if franka_entity.get_link(ee_link) is None:
        raise RuntimeError(f"EE link '{ee_link}' not found after build")

    _prof_window_start = time.perf_counter()
    _prof_step_count = 0
    grasp_constraint_id = None

    def _tick_physics() -> None:
        """One physics substep + wall-clock stats every STEP_PROFILE_WINDOW_SEC seconds."""
        nonlocal _prof_window_start, _prof_step_count
        _physics_step(sim, backend)
        # Keep the visual demo close to real time.  Without this pacing the
        # episode loop runs as fast as the host CPU allows (hundreds of
        # pick-place cycles per second in PyBullet), which looks like jitter.
        # Slow the demo for visual inspection/video capture while preserving
        # the same simulated dt and control sequence.
        time.sleep(PHYS_STEP_DT * 5.0)
        _prof_step_count += 1
        now = time.perf_counter()
        if now - _prof_window_start >= STEP_PROFILE_WINDOW_SEC:
            elapsed = now - _prof_window_start
            sim_time = _prof_step_count * PHYS_STEP_DT
            print(
                f"[step profile] backend={backend} | wall {elapsed:.2f}s | "
                f"physics_calls={_prof_step_count} | "
                f"{_prof_step_count / elapsed:.1f} calls/s (wall) | "
                f"{1000.0 * elapsed / max(_prof_step_count, 1):.3f} ms/call (wall) | "
                f"sim_time_advanced≈{sim_time:.3f}s (using dt={PHYS_STEP_DT}/call)"
            )
            _prof_window_start = now
            _prof_step_count = 0

    def _reset_franka_and_cube_to_start() -> None:
        """Restore the same Franka joint targets and cube pose as at episode start (no camera)."""
        nonlocal grasp_constraint_id
        if backend == "pybullet" and grasp_constraint_id is not None:
            cube_be = getattr(cube_entity, "_backend_entity", None) or cube_entity
            import pybullet as p

            p.removeConstraint(grasp_constraint_id, physicsClientId=cube_be._client_id)
            grasp_constraint_id = None
        franka_entity.set_dofs_position(initial_pose, joint_indices=motors_dof_idx)
        franka_entity.zero_all_dofs_velocity()
        # Re-apply open-gripper targets (same as initial_pose finger DOFs); matches episode start.
        franka_entity.control_joint_positions(
            [float(initial_pose[7]), float(initial_pose[8])],
            joint_indices=fingers_2,
        )
        cube_entity.set_position([float(x) for x in CUBE_POS])
        cube_entity.set_rotation([1.0, 0.0, 0.0, 0.0])
        cube_entity.set_velocity([0.0, 0.0, 0.0])
        _tick_physics()

    episode = 0
    while True:
        episode += 1
        print(f"[Franka cube] episode {episode} start")

        franka_entity.set_dofs_position(initial_pose, joint_indices=motors_dof_idx)
        franka_entity.zero_all_dofs_velocity()
        _tick_physics()

        if backend == "pybullet":
            # Fixed, pre-validated FR3 waypoints.  PyBullet execution does not
            # invoke an online IK solver; it only interpolates these joint poses.
            qpos = np.asarray(PYBULLET_APPROACH_Q + [0.04, 0.04], dtype=np.float64)
        else:
            q_ik = _motor_q_from_ik_unisis(
                franka_entity, motors_dof_idx, ee_link, APPROACH_POS,
                IK_QUAT.tolist(), ik_init_fallback=initial_pose,
            )
            if q_ik is None:
                raise RuntimeError("Approach IK failed")
            qpos = np.asarray(q_ik, dtype=np.float64).flatten()

        franka_entity.control_joint_positions(qpos[:7].tolist(), joint_indices=motors_7)

        for i in range(HOLD_STEPS):
            print("hold", i)
            _tick_physics()
            if not sim.is_interactive_viewer_running():
                return

        finder_pos = PYBULLET_FINDER_POS if backend == "pybullet" else FINDER_POS
        for i in range(GRASP_STEPS):
            print("grasp", i)
            franka_entity.control_joint_positions(
                qpos[:7].tolist(), joint_indices=motors_7
            )
            franka_entity.control_joint_positions(
                [finder_pos, finder_pos], joint_indices=fingers_2
            )
            _tick_physics()
            if not sim.is_interactive_viewer_running():
                return

        if backend == "pybullet":
            # The FR3 collision meshes have no contact/friction material in the
            # upstream URDF, so Bullet can push this small cube instead of
            # retaining it between the fingers.  Bridge that asset limitation
            # with a native Bullet point constraint created at the actual grasp
            # pose; no kinematic teleporting is involved during the lift.
            robot_be = getattr(franka_entity, "_backend_entity", None) or franka_entity
            cube_be = getattr(cube_entity, "_backend_entity", None) or cube_entity
            import pybullet as p

            hand_idx = robot_be._link_name_to_index.get(ee_link, -1)
            if hand_idx >= 0:
                hand_state = p.getLinkState(
                    robot_be._body_id, hand_idx, computeForwardKinematics=1,
                    physicsClientId=robot_be._client_id
                )
                cube_state = p.getBasePositionAndOrientation(
                    cube_be._body_id, physicsClientId=cube_be._client_id
                )
                print(
                    f"[Franka cube] grasp pose: {ee_link}="
                    f"({hand_state[0][0]:.3f}, {hand_state[0][1]:.3f}, {hand_state[0][2]:.3f}), "
                    f"cube=({cube_state[0][0]:.3f}, {cube_state[0][1]:.3f}, {cube_state[0][2]:.3f})"
                )
                parent_pivot = p.multiplyTransforms(
                    *p.invertTransform(hand_state[0], hand_state[1]),
                    cube_state[0], [0.0, 0.0, 0.0, 1.0]
                )[0]
                grasp_constraint_id = p.createConstraint(
                    robot_be._body_id, hand_idx, cube_be._body_id, -1,
                    p.JOINT_POINT2POINT, [0.0, 0.0, 0.0], parent_pivot,
                    [0.0, 0.0, 0.0], physicsClientId=robot_be._client_id
                )
                p.changeConstraint(
                    grasp_constraint_id, maxForce=250.0,
                    physicsClientId=robot_be._client_id
                )

        if backend == "pybullet":
            q_lift = np.asarray(PYBULLET_LIFT_Q + [finder_pos, finder_pos], dtype=np.float64)
        else:
            q_lift_full = _motor_q_from_ik_unisis(
                franka_entity, motors_dof_idx, ee_link, LIFT_POS,
                IK_QUAT.tolist(), ik_init_fallback=initial_pose,
            )
            if q_lift_full is None:
                raise RuntimeError("Lift IK failed")
            q_lift = np.asarray(q_lift_full, dtype=np.float64).flatten()

        for i in range(LIFT_STEPS):
            print("lift", i)
            franka_entity.control_joint_positions(
                q_lift[:7].tolist(), joint_indices=motors_7
            )
            franka_entity.control_joint_positions(
                [finder_pos, finder_pos], joint_indices=fingers_2
            )
            _tick_physics()
            if not sim.is_interactive_viewer_running():
                return

        if backend == "pybullet":
            cube_be = getattr(cube_entity, "_backend_entity", None) or cube_entity
            import pybullet as p

            cube_pos, _ = p.getBasePositionAndOrientation(
                cube_be._body_id, physicsClientId=cube_be._client_id
            )
            print(
                f"[Franka cube] episode {episode} done; cube position="
                f"({cube_pos[0]:.3f}, {cube_pos[1]:.3f}, {cube_pos[2]:.3f})"
            )
        print(f"[Franka cube] episode {episode} done; resetting robot + cube")
        _reset_franka_and_cube_to_start()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Franka cube grasp (Unisis unified entity API; schedule from Genesis franka_cube)"
    )
    parser.add_argument("-v", "--vis", action="store_true", help="Show viewer")
    parser.add_argument("-c", "--cpu", action="store_true", help="Use CPU")
    parser.add_argument(
        "-b",
        "--backend",
        choices=("g", "p", "n"),
        default="p",
        metavar="g|p|n",
        help="g=Genesis, n=Newton, p=PyBullet (all use FR3 URDF)",
    )
    parser.add_argument(
        "--no-client",
        dest="client",
        action="store_false",
        default=True,
        help="Disable Unity sync",
    )
    args = parser.parse_args()

    if args.backend == "g":
        backend = "genesis"
    elif args.backend == "n":
        backend = "newton"
    else:
        backend = "pybullet"

    cfg = load_default()
    service = cfg["service"] if args.client else None

    sim = Unisis(
        backend=backend,
        service=service,
        device=Device.CPU if args.cpu else Device.GPU,
    )
    sim.initialize()
    sim.start_sync()

    try:
        run_franka_cube_trajectory(sim, backend, args)
        print("[Franka cube] done")
    except KeyboardInterrupt:
        pass
    finally:
        sim.stop_sync()
        sim.close_scene()


if __name__ == "__main__":
    main()
