"""Dual RH56 RealSense teleop on the PCB cage scatter scene (quick pick test).

Scene (no Franka): assembled below using ``assets/pcb/PCB/assets`` meshes
and the poses in ``SCATTER_BOARDS``.

Camera tracker must already be running, then:

    uv run python examples/teleop/realsense/realsense_shadow_hand_pcb_dex_scatter.py
"""
from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from unisis import Unisis
from unisis.engine.config import (
    CameraConfig,
    Device,
    RigidOptionsConfig,
    SimOptionsConfig,
)
from unisis.teleop.devices.realsense.stream_franka import (
    target_from_packet as franka_target_from_packet,
)
from unisis.teleop.retarget.franka import (
    RelativeFrankaPose,
    apply_franka_vertical_offset,
    apply_palm_depth_forward,
    apply_palm_image_height,
    apply_palm_image_lateral,
    franka_teleop_calibration_for_mount,
)
from unisis.teleop.retarget.shadow import ShadowHandTarget, StableShadowPose

_TELEOP_DIR = Path(__file__).resolve().parent
if str(_TELEOP_DIR) not in sys.path:
    sys.path.insert(0, str(_TELEOP_DIR))

import realsense_shadow_hand_pcb_cylinder as _hand  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PCB_MESH_ASSETS = PROJECT_ROOT / "assets" / "pcb" / "PCB" / "assets"

# Hands in front of the cage/shelf, over the tabletop.
RIGHT_SPAWN_POS = np.array([0.14, -0.30, 1.05], dtype=float)
LEFT_SPAWN_POS = np.array([-0.14, -0.30, 1.05], dtype=float)
SKELETON_ORIGIN = np.array([0.0, -0.55, 1.25], dtype=float)
TABLE_MOUNT_BASE = np.array([0.0, -0.40, 0.80], dtype=float)
FRANKA_CALIBRATION = franka_teleop_calibration_for_mount(
    TABLE_MOUNT_BASE[:2].copy(),
    float(TABLE_MOUNT_BASE[2]),
    float(np.deg2rad(90.0)),
)

HAND_SIDES = ("left", "right")
SIM_BACKEND = "genesis"
PCB_SIZE = [0.495, 0.300, 0.002]
PCB_RHO = 40.0
# Board poses for the scatter scene assembled by this example.
SCATTER_BOARDS: tuple[dict[str, Any], ...] = (
    {"id": "PCB_red_center", "position": [0.05, 0.05, 0.905], "rotation": [1, 0, 0, 0], "surface_color": [0.95, 0.18, 0.16]},
    {"id": "PCB_green_tilt", "position": [-0.20, 0.18, 0.908], "rotation": [0.9914, 0, 0, 0.1305], "surface_color": [0.18, 0.75, 0.28]},
    {"id": "PCB_yellow_flat", "position": [0.22, -0.12, 0.906], "rotation": [0.9976, 0, 0, -0.0698], "surface_color": [0.95, 0.78, 0.12]},
    {"id": "PCB_blue_stack_a", "position": [-0.05, -0.22, 0.904], "rotation": [1, 0, 0, 0], "surface_color": [0.20, 0.45, 0.95]},
    {"id": "PCB_cyan_stack_b", "position": [-0.048, -0.218, 0.908], "rotation": [0.9990, 0, 0, 0.0436], "surface_color": [0.15, 0.85, 0.85]},
    {"id": "PCB_magenta_mid", "position": [0.35, 0.20, 0.907], "rotation": [0.9952, 0, 0, 0.0980], "surface_color": [0.90, 0.20, 0.75]},
    {"id": "PCB_orange_mid", "position": [-0.35, -0.05, 0.906], "rotation": [0.9936, 0, 0, -0.1132], "surface_color": [0.98, 0.50, 0.12]},
    {"id": "PCB_lime_overhang_y", "position": [0.10, 0.58, 0.905], "rotation": [1, 0, 0, 0], "surface_color": [0.55, 0.95, 0.20]},
    {"id": "PCB_violet_overhang_y_neg", "position": [-0.15, -0.58, 0.905], "rotation": [0.9962, 0, 0, 0.0872], "surface_color": [0.55, 0.25, 0.90]},
    {"id": "PCB_teal_overhang_x", "position": [0.62, 0.05, 0.905], "rotation": [0.7071, 0, 0, 0.7071], "surface_color": [0.10, 0.70, 0.65]},
    {"id": "PCB_pink_overhang_x_neg", "position": [-0.62, 0.12, 0.905], "rotation": [0.7071, 0, 0, 0.7071], "surface_color": [0.98, 0.45, 0.70]},
    {"id": "PCB_white_corner", "position": [0.55, 0.50, 0.908], "rotation": [0.9914, 0, 0, -0.1305], "surface_color": [0.92, 0.92, 0.95]},
)


def _make_pose_calibrator(tracking_mode: str, side: str) -> RelativeFrankaPose:
    if tracking_mode == "palm":
        anchor = LEFT_SPAWN_POS if side == "left" else RIGHT_SPAWN_POS
        absolute = False
    else:
        anchor = SKELETON_ORIGIN
        absolute = True
    return RelativeFrankaPose(
        world_anchor=np.asarray(anchor, dtype=float).copy(),
        calibration=FRANKA_CALIBRATION,
        absolute=absolute,
    )


def _franka_aligned_world_position(
    packet: dict[str, Any], hand: str, pose: RelativeFrankaPose
) -> np.ndarray | None:
    control = packet.get("control", {})
    if not isinstance(control, dict):
        control = {}
    raw = franka_target_from_packet(packet, hand, FRANKA_CALIBRATION)
    mapped = pose.update(raw)
    mapped = apply_franka_vertical_offset(
        mapped, float(control.get("vertical_offset_m", 0.0) or 0.0), FRANKA_CALIBRATION
    )
    mapped = apply_palm_image_height(
        mapped, _hand._control_scalar(control, "palm_image_y", hand), FRANKA_CALIBRATION
    )
    mapped = apply_palm_image_lateral(
        mapped, _hand._control_scalar(control, "palm_image_x", hand), FRANKA_CALIBRATION
    )
    try:
        reach_scale = float(control.get("reach_scale", 1.0))
    except (TypeError, ValueError):
        reach_scale = 1.0
    mapped = apply_palm_depth_forward(
        mapped,
        _hand._control_scalar(control, "palm_depth_m", hand),
        FRANKA_CALIBRATION,
        reach_scale=reach_scale,
    )
    if mapped is None:
        return None
    return np.asarray(mapped.position, dtype=float).copy()


def add_pcb_dex_scatter_props(sim: Unisis) -> list[Any]:
    """Cage/shelf/holders + scattered thin boards (same layout as scene.yaml)."""
    sim.add_entity({"type": "plane", "position": [0.0, 0.0, 0.0]})
    sim.add_entity(
        {
            "id": "table",
            "type": "mesh",
            "file": str(PCB_MESH_ASSETS / "table.glb"),
            "fixed": True,
            "scale": 1.5,
            "position": [0.0, 0.0, 0.5],
            "rotation": [1, 0, 0, 0],
        }
    )
    sim.add_entity(
        {
            "id": "shelf",
            "type": "mesh",
            "file": str(PCB_MESH_ASSETS / "Shelf.glb"),
            "fixed": True,
            "scale": 1.0,
            "position": [0.0, 0.0, 1.15],
            "rotation": [0.7071, 0, 0, 0.7071],
        }
    )
    sim.add_entity(
        {
            "id": "PCB_Holder_left",
            "type": "mesh",
            "file": str(PCB_MESH_ASSETS / "PCBHolder.glb"),
            "fixed": True,
            "scale": 1.0,
            "position": [-0.25, 0.0, 1.115],
            "rotation": [0.7071, 0, 0, 0.7071],
        }
    )
    sim.add_entity(
        {
            "id": "PCB_Holder_right",
            "type": "mesh",
            "file": str(PCB_MESH_ASSETS / "PCBHolder.glb"),
            "fixed": True,
            "scale": 1.0,
            "position": [0.25, 0.5, 1.115],
            "rotation": [0.7071, 0, 0, -0.7071],
        }
    )
    boards: list[Any] = []
    for spec in SCATTER_BOARDS:
        boards.append(
            sim.add_entity(
                {
                    "id": spec["id"],
                    "type": "box",
                    "size": list(PCB_SIZE),
                    "position": list(spec["position"]),
                    "rotation": list(spec["rotation"]),
                    "rho": PCB_RHO,
                    "friction": 3.5,
                    "surface_color": list(spec["surface_color"]),
                }
            )
        )
    return boards


def _squeeze_near_any_board(
    sim: Any,
    left_proxies: list[Any],
    right_proxies: list[Any],
    boards: list[Any],
) -> bool:
    for board in boards:
        if _hand.apply_proxy_lists_squeeze_forces(
            sim,
            left_proxies,
            right_proxies,
            board,
            contact_half_m=0.20,
        ):
            return True
    return False


def run(port: int, hands: tuple[str, ...] = HAND_SIDES) -> None:
    for side, path in (("left", _hand.RH56DFX_LEFT_URDF), ("right", _hand.RH56DFX_RIGHT_URDF)):
        if side in hands and not path.is_file():
            raise FileNotFoundError(f"Inspire RH56DFX {side} URDF missing: {path}")
    for name in ("table.glb", "Shelf.glb", "PCBHolder.glb"):
        path = PCB_MESH_ASSETS / name
        if not path.is_file():
            raise FileNotFoundError(f"PCB mesh missing: {path}")

    backend = str(SIM_BACKEND).strip().lower() or "genesis"
    sim = Unisis(backend=backend, service=None, device=Device.CPU)
    sim.initialize()
    boards = add_pcb_dex_scatter_props(sim)

    hand_entities: dict[str, Any] = {}
    hand_colliders: dict[str, list[tuple[Any, str]]] = {}
    joint_names: dict[str, list[str]] = {}
    joint_indices: dict[str, list[int]] = {}
    for side in hands:
        spawn = LEFT_SPAWN_POS if side == "left" else RIGHT_SPAWN_POS
        urdf = _hand.RH56DFX_LEFT_URDF if side == "left" else _hand.RH56DFX_RIGHT_URDF
        hand_entities[side] = sim.add_entity(
            {
                "type": "urdf",
                "file": str(urdf),
                "position": spawn.tolist(),
                "rotation": [1.0, 0.0, 0.0, 0.0],
                "fixed": True,
                "batch_fixed_verts": True,
                "merge_fixed_links": False,
                "scale": _hand.HAND_SCALE,
                "prioritize_urdf_material": True,
                "collision": False,
            }
        )
        hand_colliders[side] = _hand._add_hand_colliders(sim, side, spawn)
        joint_names[side] = list(_hand.rh56_finger_joints(side))

    rigid = RigidOptionsConfig(
        iterations=150,
        ls_iterations=150,
        noslip_iterations=10,
        constraint_timeconst=_hand.CONTACT_TIMECONST,
        enable_collision=True,
        enable_joint_limit=True,
    )
    sim.create_scene(
        auto_build=False,
        camera=CameraConfig(
            camera_pos=(1.8, -1.4, 1.7),
            camera_lookat=(0.0, 0.05, 0.95),
            camera_fov=45,
            max_FPS=60,
        ),
        sim_options=SimOptionsConfig(dt=_hand.TELEOP_DT, gravity=(0.0, 0.0, -9.81)),
        rigid_options=rigid,
        show_viewer=True,
        enable_unity_sync=False,
    )
    sim.build_scene(sync_entity_pose=True)

    for board in boards:
        _hand._set_entity_friction(board, _hand.GRASP_FRICTION)
        _hand._harden_entity_contacts(board)
    for side, entity in hand_entities.items():
        be = getattr(entity, "_backend_entity", None)
        if be is None:
            raise RuntimeError(
                f"RH56 {side} has no backend entity after build "
                f"(joints unavailable — scene build path broken)"
            )
        for proxy, _link in hand_colliders[side]:
            _hand._set_entity_friction(proxy, _hand.GRASP_FRICTION)
            _hand._harden_entity_contacts(proxy)
            _hand._configure_free_pad_pd(proxy)
        _hand._sync_hand_colliders(hand_colliders[side], entity, side)
        joint_indices[side] = _hand.hand_joint_indices(entity, joint_names[side])
        entity.set_joint_gains(
            [1200.0] * len(joint_indices[side]),
            [80.0] * len(joint_indices[side]),
            joint_indices[side],
        )

    receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    receiver.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    receiver.bind(("127.0.0.1", port))
    receiver.setblocking(False)

    pose_calibrators = {
        side: _make_pose_calibrator("shoulder", side) for side in hands
    }
    pose_stabilizers = {side: StableShadowPose() for side in hands}
    last_tracking_mode = "shoulder"
    last_target = {side: 0.0 for side in hands}
    last_status = 0.0
    reset_requested = [False]

    print(
        f"RH56 dex scatter teleop; boards={len(boards)}; UDP {port}; Z=reset; "
        f"joints L={len(joint_indices.get('left', []))} "
        f"R={len(joint_indices.get('right', []))}",
        flush=True,
    )

    scene = sim.get_scene()
    viewer = getattr(scene, "viewer", None) if scene is not None else None
    if viewer is not None and hasattr(viewer, "register_keybinds"):
        try:
            from genesis.vis.keybindings import Key, KeyAction, Keybind

            viewer.register_keybinds(
                Keybind(
                    "reset_camera",
                    getattr(Key, _hand.RESET_KEY_NAME),
                    KeyAction.RELEASE,
                    callback=lambda: None,
                ),
                Keybind(
                    "reset_pcb_dex_scatter",
                    getattr(Key, _hand.RESET_KEY_NAME),
                    KeyAction.PRESS,
                    callback=lambda: reset_requested.__setitem__(0, True),
                ),
                overwrite=True,
            )
            print(f"KEYBOARD: {_hand.RESET_KEY_NAME}=reset scene", flush=True)
        except Exception as exc:
            print(f"Genesis Z-reset unavailable: {exc}", flush=True)

    try:
        while True:
            if reset_requested[0]:
                reset_requested[0] = False
                sim.reset_scene()
                for side in hands:
                    pose_calibrators[side] = _make_pose_calibrator(
                        last_tracking_mode, side
                    )
                    pose_stabilizers[side] = StableShadowPose()
                    last_target[side] = 0.0
                    for proxy, _link in hand_colliders[side]:
                        _hand._configure_free_pad_pd(proxy)
                    _hand._sync_hand_colliders(
                        hand_colliders[side], hand_entities[side], side
                    )
                print("SCENE_RESET", flush=True)

            raw = None
            try:
                while True:
                    raw, _ = receiver.recvfrom(65535)
            except BlockingIOError:
                pass

            if raw is not None:
                try:
                    packet = json.loads(raw)
                    control = packet.get("control", {})
                    if not isinstance(control, dict):
                        control = {}
                    tracking_mode = str(control.get("tracking_mode", "shoulder"))
                    if tracking_mode != last_tracking_mode:
                        pose_calibrators = {
                            side: _make_pose_calibrator(tracking_mode, side)
                            for side in hands
                        }
                        last_tracking_mode = tracking_mode
                        print(f"TRACKING_MODE={tracking_mode}", flush=True)
                    for side in hands:
                        root = _hand.packet_to_target_pcb(packet, side)
                        world_pos = _franka_aligned_world_position(
                            packet, side, pose_calibrators[side]
                        )
                        points = packet.get("hands", {}).get(side)
                        fingers = (
                            _hand.rh56_joints_from_points(
                                np.asarray(points, dtype=float), side
                            )
                            if points is not None
                            else None
                        )
                        if (
                            root is not None
                            and world_pos is not None
                            and fingers is not None
                        ):
                            combined = ShadowHandTarget(
                                world_pos,
                                np.asarray(root.rotation_wxyz, dtype=float).copy(),
                                fingers,
                            )
                        else:
                            combined = None
                        target = pose_stabilizers[side].update(combined)
                        if target is not None:
                            _hand.apply_target_pcb(
                                hand_entities[side],
                                target,
                                joint_indices[side],
                                joint_names[side],
                                side=side,
                                colliders=hand_colliders[side],
                            )
                            last_target[side] = time.monotonic()
                except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError):
                    pass

            now = time.monotonic()
            if now - last_status > 1.0:
                active = [side for side in hands if now - last_target[side] < 0.4]
                print(
                    f"REAL DEPTH ACTIVE ({'+'.join(active)})"
                    if active
                    else "IDLE",
                    flush=True,
                )
                last_status = now

            if "left" in hand_colliders and "right" in hand_colliders:
                _squeeze_near_any_board(
                    sim,
                    [p for p, _ in hand_colliders["left"]],
                    [p for p, _ in hand_colliders["right"]],
                    boards,
                )

            t0 = time.monotonic()
            sim.step()
            leftover = _hand.TELEOP_DT - (time.monotonic() - t0)
            if leftover > 0.0:
                time.sleep(leftover)
    finally:
        receiver.close()
        sim.close_scene()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RH56 RealSense teleop on PCB_dex_scatter (cage + scattered boards)"
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--hand",
        choices=("left", "right", "both"),
        default="both",
    )
    args = parser.parse_args()
    hands = HAND_SIDES if args.hand == "both" else (args.hand,)
    run(args.port, hands)


if __name__ == "__main__":
    main()
