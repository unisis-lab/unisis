"""
Franka tactile demo: port of Genesis tactile_elastomer_franka.py to Unisis.

Same setup: plane, Franka (MJCF panda), cube, sphere; tactile sensors on left_finger
and right_finger; keyboard teleop (arrow keys move EE, J/K rotate, N/M up/down,
SPACE gripper, G reset, ESC quit). Uses Genesis backend only. Keyboard and debug
frame are wired in this demo via sim.get_scene() (no engine changes).
With --client (default), Unity sync is enabled: start this demo first, then run
Unity and connect; tactile overlays appear on the right in Unity.

Usage (from repo root):
  uv run python examples/sensors/tactile/franka_demo.py -v --cpu
  uv run python examples/sensors/tactile/franka_demo.py -v --cpu --no-client  # no Unity sync
"""

import os
import sys

import numpy as np

_PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from unisis import Unisis
from unisis.engine.config import (
    CameraConfig,
    Device,
    RigidOptionsConfig,
    ServiceConfig,
    SimOptionsConfig,
    load_default,
)
from unisis.engine.debug.genesis_ee_probe_line import GenesisEEProbeLine
from unisis.utils import get_example_root, resolve_asset_path_preset

_root = get_example_root(__file__, path_depth=3)

# Same as Genesis tactile_elastomer_franka.py
OBJ_DENSITY = 300
OBJ_SIZE = 0.04
CUBE_INIT_XY = (0.6, 0.2)
SPHERE_INIT_XY = (0.4, -0.2)
ROBOT_INIT_HEIGHT = (
    0.18  # Genesis tactile_elastomer_franka.py (was raised for tray/scissors)
)
DPOS = 0.005
DROT = 0.04
PROBE_GRID_LO = (-0.006, 0.0, 0.04)
PROBE_GRID_HI = (0.008, 0.0, 0.05)
PROBE_NORMAL = (0.0, -1.0, 0.0)
PROBE_NX, PROBE_NY = (
    16,
    16,
)  # denser than Genesis 8x8; same plane extent and probe_radius
EE_LINK = "hand"
LEFT_FINGER, RIGHT_FINGER = "left_finger", "right_finger"


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Unisis Franka tactile demo (Genesis port)"
    )
    parser.add_argument(
        "-v", "--vis", action="store_true", help="Show viewer and keyboard control"
    )
    parser.add_argument("-c", "--cpu", action="store_true", help="Use CPU")
    parser.add_argument(
        "--no-client",
        dest="client",
        action="store_false",
        default=True,
        help="Disable Unity sync (enabled by default so Unity can show tactile overlay)",
    )
    parser.add_argument(
        "--unity-port",
        type=int,
        default=9888,
        help="Unity sync TCP port to listen on (overrides config.yaml service.port).",
    )
    parser.add_argument(
        "--mesh-port",
        type=int,
        default=8889,
        help="Mesh HTTP port to serve outputs/render_mesh_data (overrides config.yaml service.mesh_http_port).",
    )
    args = parser.parse_args()

    cfg = load_default()
    if args.client:
        base = cfg["service"]
        service = ServiceConfig(
            host=base.host,
            port=int(args.unity_port),
            mesh_http_port=int(args.mesh_port),
            mesh_url_host=base.mesh_url_host,
        )
    else:
        service = None
    if not args.client:
        print(
            "[Unity] Sync disabled with --no-client; Unity will not receive tactile data."
        )
    sim = Unisis(
        backend="genesis",
        service=service,
        device=Device.CPU if args.cpu else Device.GPU,
    )
    sim.initialize()
    sim.start_sync()

    # Franka: prefer MJCF for same link names as Genesis (hand, left_finger, right_finger)
    try:
        franka_path = resolve_asset_path_preset("franka", project_root=_root)
        franka_type = "mjcf"
    except Exception:
        franka_path = resolve_asset_path_preset("franka_urdf", project_root=_root)
        franka_type = "urdf"

    sim.add_entity({"type": "plane", "position": [0, 0, 0]})

    franka_entity = sim.add_entity(
        {
            "type": franka_type,
            "file": franka_path,
            "position": [0, 0, 0],
            "rotation": [1, 0, 0, 0],
            "use_fixed_base": True,
        }
    )
    cube_entity = sim.add_entity(
        {
            "type": "box",
            "size": [OBJ_SIZE, OBJ_SIZE, OBJ_SIZE],
            "position": [CUBE_INIT_XY[0], CUBE_INIT_XY[1], OBJ_SIZE / 2],
            "surface_color": [0.5, 1.0, 0.5],
        }
    )
    sphere_entity = sim.add_entity(
        {
            "type": "sphere",
            "radius": OBJ_SIZE / 2,
            "position": [SPHERE_INIT_XY[0], SPHERE_INIT_XY[1], OBJ_SIZE / 2],
            "surface_color": [1.0, 0.5, 0.5],
        }
    )

    sim.create_scene(
        auto_build=False,
        camera=CameraConfig(
            camera_pos=(1.5, 0.0, 0.7),
            camera_lookat=(0.2, 0.0, 0.1),
            camera_fov=40,
            max_FPS=60,
        ),
        sim_options=SimOptionsConfig(dt=0.002, gravity=(0.0, 0.0, -9.81)),
        rigid_options=RigidOptionsConfig(
            iterations=100,
            ls_iterations=100,
            noslip_iterations=5,
            constraint_timeconst=0.01,
            tolerance=1e-6,
        ),
        show_viewer=args.vis,
        enable_unity_sync=args.client,
    )

    # Tactile on both fingers (elastomer/HydroShear; auto mode defaults to contact_depth).
    tactile_cfg = {
        "type": "tactile",
        "mode": "elastomer",
        "layout": "grid_on_plane",
        "grid_lo": PROBE_GRID_LO,
        "grid_hi": PROBE_GRID_HI,
        "normal": PROBE_NORMAL,
        "nx": PROBE_NX,
        "ny": PROBE_NY,
        "probe_radius": 0.002,
        "dilate_coefficient": 1e1,
        "shear_coefficient": 1e-2,
        "twist_coefficient": 1e-2,
        "draw_debug": args.vis,
    }
    left_handle = sim.add_entity_sensor(
        franka_entity, {"link": LEFT_FINGER, **tactile_cfg}
    )
    right_handle = sim.add_entity_sensor(
        franka_entity, {"link": RIGHT_FINGER, **tactile_cfg}
    )

    sim.build_scene(sync_entity_pose=True)

    n_dofs = franka_entity.get_joint_count()
    if n_dofs < 9:
        raise RuntimeError("Franka expected at least 9 DOFs (7 arm + 2 fingers)")
    motor_dofs_idx = list(range(n_dofs - 2))
    fingers_dof_idx = list(range(n_dofs - 2, n_dofs))
    franka_entity.set_joint_gains([100.0, 100.0], [10.0, 10.0], fingers_dof_idx)

    # Initial target pose (same as Genesis)
    target_init_pos = np.array(
        [SPHERE_INIT_XY[0], SPHERE_INIT_XY[1], ROBOT_INIT_HEIGHT], dtype=np.float64
    )
    target_init_quat = _euler_deg_to_quat(0.0, 180.0, 0.0)
    target_pos = target_init_pos.copy()
    target_quat = target_init_quat.copy()

    cube_init_pos = [CUBE_INIT_XY[0], CUBE_INIT_XY[1], OBJ_SIZE / 2]
    sphere_init_pos = [SPHERE_INIT_XY[0], SPHERE_INIT_XY[1], OBJ_SIZE / 2]

    scene = sim.get_scene()
    target_ik = None
    ee_probe_line = None
    if args.vis and scene is not None and hasattr(scene, "draw_debug_frame"):
        target_ik = scene.draw_debug_frame(
            T=_trans_quat_to_T(_ik_target_pos_clamped(target_pos), target_quat),
            axis_length=0.15,
            origin_size=0.01,
            axis_radius=0.007,
        )
        ee_probe_line = GenesisEEProbeLine(
            scene,
            franka_entity,
            EE_LINK,
            mode="tool_z",
            max_length=1.2,
        )
        if not ee_probe_line.enabled:
            ee_probe_line = None
        if hasattr(scene, "viewer") and scene.viewer is not None:
            scene.viewer.update(force=True)

    def move(dpos_xyz):
        target_pos[:] += np.array(dpos_xyz, dtype=np.float64)

    def rotate(drot):
        dq = _euler_to_quat(0, 0, drot)
        target_quat[:] = _quat_mul(target_quat, dq)

    gripper_want_close = [False]

    def _apply_gripper(close: bool) -> None:
        pos = -0.03 if close else 0.04
        be = getattr(franka_entity, "_backend_entity", None)
        if be is not None:
            be.control_dofs_position(pos, dofs_idx_local=fingers_dof_idx)
        else:
            franka_entity.control_joint_positions([pos, pos], joint_indices=fingers_dof_idx)

    def gripper_hold_close():
        gripper_want_close[0] = True

    def reset_robot():
        target_pos[:] = target_init_pos
        target_quat[:] = target_init_quat
        if scene is not None and target_ik is not None and hasattr(scene, "visualizer"):
            pose = _trans_quat_to_T(_ik_target_pos_clamped(target_pos), target_quat)
            scene.visualizer.context.update_debug_objects((target_ik,), (pose,))
        try:
            cur = franka_entity.get_dof_positions(motor_dofs_idx)
            cur = np.asarray(cur).flatten() if cur is not None else None
            p_ik = _ik_target_pos_clamped(target_pos)
            result = franka_entity.inverse_kinematics(
                p_ik.tolist(),
                EE_LINK,
                target_quat=target_quat.tolist(),
                init_qpos=cur if cur is not None and len(cur) >= 7 else None,
            )
            q = np.asarray(result[0], dtype=np.float64).flatten()
            if len(q) >= 7:
                franka_entity.control_joint_positions(
                    q[:7].tolist(), joint_indices=motor_dofs_idx
                )
        except Exception:
            pass
        _apply_gripper(False)
        cube_entity.set_position(cube_init_pos)
        sphere_entity.set_position(sphere_init_pos)
        cube_entity.sync_to_backend()
        sphere_entity.sync_to_backend()

    reset_robot()

    is_running = True

    def stop():
        nonlocal is_running
        is_running = False

    if (
        args.vis
        and scene is not None
        and hasattr(scene, "viewer")
        and scene.viewer is not None
    ):
        from genesis.vis.keybindings import Key, KeyAction, Keybind

        scene.viewer.register_keybinds(
            Keybind(
                "move_forward",
                Key.UP,
                KeyAction.HOLD,
                callback=move,
                args=((-DPOS, 0, 0),),
            ),
            Keybind(
                "move_back",
                Key.DOWN,
                KeyAction.HOLD,
                callback=move,
                args=((DPOS, 0, 0),),
            ),
            Keybind(
                "move_left",
                Key.LEFT,
                KeyAction.HOLD,
                callback=move,
                args=((0, -DPOS, 0),),
            ),
            Keybind(
                "move_right",
                Key.RIGHT,
                KeyAction.HOLD,
                callback=move,
                args=((0, DPOS, 0),),
            ),
            Keybind(
                "move_up", Key.N, KeyAction.HOLD, callback=move, args=((0, 0, DPOS),)
            ),
            Keybind(
                "move_down", Key.M, KeyAction.HOLD, callback=move, args=((0, 0, -DPOS),)
            ),
            Keybind("rotate_ccw", Key.J, KeyAction.HOLD, callback=rotate, args=(DROT,)),
            Keybind("rotate_cw", Key.K, KeyAction.HOLD, callback=rotate, args=(-DROT,)),
            Keybind("reset_scene", Key.G, KeyAction.HOLD, callback=reset_robot),
            Keybind(
                "close_gripper",
                Key.SPACE,
                KeyAction.HOLD,
                callback=gripper_hold_close,
            ),
            Keybind("quit", Key.ESCAPE, KeyAction.PRESS, callback=stop),
        )
        print(
            "[Franka tactile] Keys: Arrows move, J/K rotate, N/M up/down, "
            "hold SPACE close / release open, G reset, ESC quit"
        )

    # Optional: Unisis tactile plot windows (engine-agnostic; matplotlib GUI backend required)
    plotter_left = plotter_right = None
    if args.vis:
        from unisis.sensors.tactile import grid_on_plane
        from unisis.sensors.tactile_plot import (
            TactileDisplacementPlot,
            is_matplotlib_available,
        )

        if is_matplotlib_available():
            pos = grid_on_plane(
                PROBE_GRID_LO, PROBE_GRID_HI, PROBE_NORMAL, PROBE_NX, PROBE_NY
            )
            if pos.ndim == 3:
                pos = pos.reshape(-1, 3)
            plotter_left = TactileDisplacementPlot(
                pos,
                PROBE_NORMAL,
                title="Tactile Displacement (Left)",
                max_magnitude=1e-2,
            )
            plotter_right = TactileDisplacementPlot(
                pos,
                PROBE_NORMAL,
                title="Tactile Displacement (Right)",
                max_magnitude=1e-2,
            )
            if not plotter_left.build():
                print(
                    "[franka_demo] Left tactile plot window failed (no working matplotlib GUI backend)."
                )
                plotter_left = None
            if not plotter_right.build():
                print(
                    "[franka_demo] Right tactile plot window failed (no working matplotlib GUI backend)."
                )
                plotter_right = None
        else:
            print(
                "[franka_demo] matplotlib not installed; skipping tactile displacement plot windows."
            )

    try:
        while is_running:
            gripper_want_close[0] = False
            p_ik = _ik_target_pos_clamped(target_pos)
            if (
                scene is not None
                and target_ik is not None
                and hasattr(scene, "visualizer")
            ):
                pose = _trans_quat_to_T(p_ik, target_quat)
                scene.visualizer.context.update_debug_objects((target_ik,), (pose,))
            try:
                cur = franka_entity.get_dof_positions(motor_dofs_idx)
                cur = np.asarray(cur).flatten() if cur is not None else None
                result = franka_entity.inverse_kinematics(
                    p_ik.tolist(),
                    EE_LINK,
                    target_quat=target_quat.tolist(),
                    init_qpos=cur if cur is not None and len(cur) >= 7 else None,
                )
                q = np.asarray(result[0], dtype=np.float64).flatten()
                if len(q) >= 7:
                    franka_entity.control_joint_positions(
                        q[:7].tolist(), joint_indices=motor_dofs_idx
                    )
            except Exception:
                pass
            sim.step()
            _apply_gripper(gripper_want_close[0])
            if ee_probe_line is not None:
                ee_probe_line.update()
            if plotter_left is not None:
                out = sim.get_sensor_output(left_handle)
                if out.get("displacement") is not None:
                    plotter_left.update(out["displacement"])
            if plotter_right is not None:
                out = sim.get_sensor_output(right_handle)
                if out.get("displacement") is not None:
                    plotter_right.update(out["displacement"])
    except KeyboardInterrupt:
        pass
    finally:
        if plotter_left is not None:
            plotter_left.close()
        if plotter_right is not None:
            plotter_right.close()
        sim.close_scene()
        if args.client:
            sim.stop_sync()
        print("Done.")


def _euler_deg_to_quat(ex, ey, ez_deg):
    return _euler_to_quat(np.radians(ex), np.radians(ey), np.radians(ez_deg))


def _euler_to_quat(ex, ey, ez):
    cx, sx = np.cos(ex / 2), np.sin(ex / 2)
    cy, sy = np.cos(ey / 2), np.sin(ey / 2)
    cz, sz = np.cos(ez / 2), np.sin(ez / 2)
    w = cx * cy * cz + sx * sy * sz
    x = sx * cy * cz - cx * sy * sz
    y = cx * sy * cz + sx * cy * sz
    z = cx * cy * sz - sx * sy * cz
    return np.array([w, x, y, z], dtype=np.float64)


def _quat_mul(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def _trans_quat_to_T(pos, quat):
    """4x4 transform from position and quat (w,x,y,z)."""
    w, x, y, z = quat
    R = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(pos, dtype=np.float64).ravel()[:3]
    return T


_IK_MAX_REACH_FROM_BASE = 0.78


def _ik_target_pos_clamped(pos):
    """Keep EE target inside a conservative reach sphere from base (0,0,0) for Panda IK."""
    p = np.asarray(pos, dtype=np.float64).reshape(3)
    d = float(np.linalg.norm(p))
    if d > _IK_MAX_REACH_FROM_BASE and d > 1e-9:
        p = p * (_IK_MAX_REACH_FROM_BASE / d)
    return p


if __name__ == "__main__":
    main()
