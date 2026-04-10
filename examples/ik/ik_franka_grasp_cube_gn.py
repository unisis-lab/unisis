"""
Franka cube grasp demo.

Usage:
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

# --- Literal copy from Genesis/examples/rigid/franka_cube.py (MJCF Panda) ---
GENESIS_QPOS0 = np.array(
    [-1.0124, 1.5559, 1.3662, -1.6878, -1.5799, 1.7757, 1.4602, 0.04, 0.04],
    dtype=np.float64,
)
CUBE_POS = [0.65, 0.0, 0.02]
CUBE_SIZE = [0.04, 0.04, 0.04]
APPROACH_POS = [0.65, 0.0, 0.135]
LIFT_POS = [0.65, 0.0, 0.3]
IK_QUAT = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
HOLD_STEPS = 100
GRASP_STEPS = 100
LIFT_STEPS = 200
# Genesis original uses 0.0 (fully closed); slightly positive = small gap, gentler grip.
FINDER_POS = 0.002

PHYS_STEP_DT = 0.01
PHYS_SUBSTEPS = 1
GRAVITY = (0.0, 0.0, -9.81)

# Wall-clock stats: each ``simulation_substep`` advances **simulated** time by ``PHYS_STEP_DT`` for
# both backends (see ``SimOptionsConfig``). Newton often completes steps faster in **wall** time
# (higher steps/s); that is real-time factor, not a smaller dt unless the backend ignores config.
# Grip differences vs Genesis are usually XPBD/contact tuning (iterations, friction, mesh), not
# “Newton needs a different dt” by default.
STEP_PROFILE_WINDOW_SEC = 10.0

# Genesis ViewerOptions (same file)
SCENE_CAMERA_GENESIS = CameraConfig(
    camera_pos=(3.0, -1.0, 1.5),
    camera_lookat=(0.0, 0.0, 0.5),
    camera_fov=30.0,
    max_FPS=60,
    res=(960, 640),
)

# Cross-engine fallback camera (unchanged from previous demo style)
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
    "fr3_hand",
    "fr3_hand_tcp",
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


def _genesis_panda_mjcf_path() -> str:
    import genesis as gs

    return os.path.join(
        os.path.dirname(gs.__file__), "assets", "xml", "franka_emika_panda", "panda.xml"
    )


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


def run_franka_cube_trajectory(
    sim: Unisis, backend: str, args: argparse.Namespace
) -> None:
    """One control sequence; Unisis entity API only. Scene wiring differs by backend."""
    sim.add_entity({"type": "plane", "position": [0, 0, 0]})

    if backend == "genesis":
        mjcf = _genesis_panda_mjcf_path()
        if not os.path.isfile(mjcf):
            raise FileNotFoundError(f"Genesis Panda MJCF not found: {mjcf}")
        franka_entity = sim.add_entity(
            {
                "type": "mjcf",
                "file": mjcf,
                "position": [0, 0, 0],
                "rotation": [1, 0, 0, 0],
            }
        )
        initial_pose = [float(x) for x in GENESIS_QPOS0]
        ee_link = "hand"
        _camera = SCENE_CAMERA_GENESIS
        _rigid = RigidOptionsConfig(box_box_detection=True)
    else:
        franka_cfg: dict = {
            "type": "urdf",
            "file": FR3_URDF,
            "position": [0, 0, 0],
            "rotation": [1, 0, 0, 0],
            "use_fixed_base": True,
        }
        if backend == "newton":
            franka_cfg["approximate_meshes"] = "convex_hull"
        franka_entity = sim.add_entity(franka_cfg)
        initial_pose = list(FR3_INITIAL_POSE)
        ee_link = ""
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

    if backend != "genesis":
        ee_link = franka_entity.resolve_preferred_link_name(
            EE_CANDIDATES_FR3, "fr3_hand"
        )

    sim.build_scene(sync_entity_pose=True)

    if backend == "genesis":
        motors_dof_idx = franka_entity.get_joint_indices(None)
        if len(motors_dof_idx) < 9:
            raise RuntimeError("Expected at least 9 DOFs for Panda MJCF")
        motors_dof_idx = motors_dof_idx[:9]
    else:
        if franka_entity.get_joint_count() == 0:
            raise RuntimeError("Franka has no joints after build")
        motors_dof_idx = franka_entity.get_joint_indices(list(JOINTS_FR3))
        if not motors_dof_idx or len(motors_dof_idx) < 9:
            raise RuntimeError("Expected 9 FR3 joint DOFs")

    motors_7 = motors_dof_idx[:7]
    fingers_2 = motors_dof_idx[7:9]

    if franka_entity.get_link(ee_link) is None:
        raise RuntimeError(f"EE link '{ee_link}' not found after build")

    _prof_window_start = time.perf_counter()
    _prof_step_count = 0

    def _tick_physics() -> None:
        """One physics substep + wall-clock stats every STEP_PROFILE_WINDOW_SEC seconds."""
        nonlocal _prof_window_start, _prof_step_count
        _physics_step(sim, backend)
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

        q_ik = _motor_q_from_ik_unisis(
            franka_entity,
            motors_dof_idx,
            ee_link,
            APPROACH_POS,
            IK_QUAT.tolist(),
            ik_init_fallback=initial_pose,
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

        finder_pos = FINDER_POS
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

        q_lift_full = _motor_q_from_ik_unisis(
            franka_entity,
            motors_dof_idx,
            ee_link,
            LIFT_POS,
            IK_QUAT.tolist(),
            ik_init_fallback=initial_pose,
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
        help="g=Genesis (Panda MJCF), n=Newton, p=PyBullet (FR3 URDF)",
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
