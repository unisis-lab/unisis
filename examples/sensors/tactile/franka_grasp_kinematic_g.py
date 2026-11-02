"""
Franka auto grasp with pre-keyed joint trajectory (no per-step IK).

Same scene layout as franka_demo / franka_gelsight_auto_g.py.
Runs the arm trajectory only; no tactile sensor or FEM pad is created.
For the FEM speckle comparison, use franka_grasp_kinematic_gelsight_g.py.

Run: uv run python examples/sensors/tactile/franka_grasp_kinematic_g.py -v
"""

from __future__ import annotations

import argparse

import genesis as gs
import genesis.utils.geom as gu
import numpy as np
from genesis.utils.misc import tensor_to_array

OBJ_SIZE = 0.04
CUBE_INIT_XY = (0.6, 0.2)
SPHERE_INIT_XY = (0.4, -0.2)
ROBOT_INIT_HEIGHT = 0.18
SPHERE_RADIUS = OBJ_SIZE / 2
# ONE knob: slide grasp point along ball -> robot line (meters).
# 0 = exactly over ball center. Bigger = closer to robot. Smaller/negative = farther from robot.
EE_TOWARD_ROBOT = 0.004
PINCH_HAND_Z = SPHERE_RADIUS + 0.105
FINGER_OPEN = 0.04
FINGER_CLOSE = 0.012
EE_LINK = "hand"
GRASP_QUAT = gu.xyz_to_quat(np.array([0.0, 180.0, 0.0], dtype=np.float64), degrees=True)


def _smoothstep(t: float) -> float:
    t = float(np.clip(t, 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def _add_floor(scene) -> None:
    scene.add_entity(
        morph=gs.morphs.Box(pos=(0.0, 0.0, -0.05), size=(2.0, 2.0, 0.1), fixed=True),
        material=gs.materials.Rigid(),
    )


def _finger_cmd(t: float) -> float:
    if t < 3.4:
        return FINGER_OPEN
    if t < 6.0:
        u = _smoothstep((t - 3.4) / 2.6)
        return FINGER_OPEN * (1.0 - u) + FINGER_CLOSE * u
    return FINGER_CLOSE


def _grasp_xy() -> tuple[float, float]:
    sx, sy = SPHERE_INIT_XY
    dx, dy = -sx, -sy
    inv_len = 1.0 / float(np.hypot(dx, dy))
    gx = sx + EE_TOWARD_ROBOT * dx * inv_len
    gy = sy + EE_TOWARD_ROBOT * dy * inv_len
    return gx, gy


def _grasp_targets(step: int, sim_hz: int) -> tuple[np.ndarray, float, str]:
    """EE pose + finger command (position-only, slow close)."""
    gx, gy = _grasp_xy()
    hover = np.array([gx, gy, ROBOT_INIT_HEIGHT], dtype=np.float64)
    pinch = np.array([gx, gy, PINCH_HAND_Z], dtype=np.float64)
    lift = np.array([gx, gy, ROBOT_INIT_HEIGHT + 0.08], dtype=np.float64)
    t = step / sim_hz
    finger = _finger_cmd(t)

    if t < 1.0:
        return hover, finger, "pos"
    if t < 2.6:
        u = _smoothstep((t - 1.0) / 1.6)
        return hover * (1.0 - u) + pinch * u, finger, "pos"
    if t < 6.0:
        return pinch, finger, "pos"
    if t < 8.0:
        u = _smoothstep((t - 6.0) / 2.0)
        return pinch * (1.0 - u) + lift * u, finger, "pos"
    return lift, finger, "pos"


def _build_keyed_trajectory(
    franka,
    ee_link,
    motors_dof: np.ndarray,
    sim_hz: int,
    seconds: float,
):
    """Precompute joint targets: Cartesian EE path + IK each frame (not in sim loop)."""
    horizon = int(seconds * sim_hz)
    arm_traj = np.zeros((horizon, len(motors_dof)), dtype=np.float64)
    finger_traj = np.zeros(horizon, dtype=np.float64)
    finger_mode = np.zeros(horizon, dtype=object)

    print(f"Precomputing {horizon} keyed IK frames...")
    for step in range(horizon):
        ee_pos, finger_cmd, grip_mode = _grasp_targets(step, sim_hz)
        q = franka.inverse_kinematics(
            link=ee_link,
            pos=ee_pos,
            quat=GRASP_QUAT,
            dofs_idx_local=motors_dof,
        )
        q = np.asarray(tensor_to_array(q), dtype=np.float64).flatten()
        franka.set_qpos(q)
        arm_traj[step] = q[motors_dof]
        finger_traj[step] = finger_cmd
        finger_mode[step] = grip_mode
        if step % sim_hz == 0:
            print(f"  keyframe t={step / sim_hz:.1f}s  ee_z={ee_pos[2]:.3f}")

    return arm_traj, finger_traj, finger_mode


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--vis", action="store_true")
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--seconds", type=float, default=10.0)
    args = parser.parse_args()

    gs.init(
        backend=gs.gpu if args.gpu else gs.cpu,
        precision="32",
        logging_level="info",
    )

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=1.0 / 60, substeps=2, gravity=(0.0, 0.0, -9.81)
        ),
        rigid_options=gs.options.RigidOptions(enable_self_collision=False),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.5, 0.0, 0.7),
            camera_lookat=(0.2, 0.0, 0.1),
            refresh_rate=60,
        ),
        show_viewer=args.vis,
    )

    _add_floor(scene)
    franka = scene.add_entity(gs.morphs.MJCF(file="xml/franka_emika_panda/panda.xml"))
    scene.add_entity(
        morph=gs.morphs.Box(
            size=(OBJ_SIZE, OBJ_SIZE, OBJ_SIZE), pos=(*CUBE_INIT_XY, OBJ_SIZE / 2)
        ),
        material=gs.materials.Rigid(rho=300.0),
        surface=gs.surfaces.Default(color=(0.5, 1.0, 0.5, 1.0)),
    )
    scene.add_entity(
        morph=gs.morphs.Sphere(
            radius=SPHERE_RADIUS, pos=(*SPHERE_INIT_XY, SPHERE_RADIUS)
        ),
        material=gs.materials.Rigid(rho=300.0, friction=0.6),
        surface=gs.surfaces.Default(color=(1.0, 0.5, 0.5, 1.0)),
    )

    scene.build(n_envs=0)

    motors_dof = np.arange(franka.n_dofs - 2)
    fingers_dof = np.arange(franka.n_dofs - 2, franka.n_dofs)
    ee_link = franka.get_link(EE_LINK)

    franka.set_dofs_kp(
        [4500, 4500, 3500, 3500, 2000, 2000, 2000, 40, 40],
        dofs_idx_local=np.arange(franka.n_dofs),
    )
    franka.set_dofs_kv(
        [450, 450, 350, 350, 200, 200, 200, 8, 8],
        dofs_idx_local=np.arange(franka.n_dofs),
    )

    sim_hz = 60
    arm_traj, finger_traj, finger_mode = _build_keyed_trajectory(
        franka, ee_link, motors_dof, sim_hz, args.seconds
    )

    horizon = len(arm_traj)
    print(
        f"Simulating {args.seconds:.0f}s keyed grasp ({horizon} steps), viewer={args.vis}"
    )

    for step in range(horizon):
        franka.control_dofs_position(arm_traj[step], motors_dof)
        franka.control_dofs_position(float(finger_traj[step]), fingers_dof)
        scene.step()
        if step % sim_hz == 0:
            print(f"t={step / sim_hz:.1f}s")

    print("Done.")


if __name__ == "__main__":
    main()
