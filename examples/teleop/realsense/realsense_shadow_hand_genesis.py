"""RealSense RGB-D hand to a floating Shadow Hand in Unisis/Genesis.

Start the native RealSense tracker first. This receiver never opens a camera
and only accepts packets explicitly marked ``realsense-depth``.
"""
from __future__ import annotations

import argparse
import json
import socket
import time
from typing import Any

import numpy as np

from unisis import Unisis
from unisis.engine.config import (
    CameraConfig,
    Device,
    RigidOptionsConfig,
    SimOptionsConfig,
)
from unisis.teleop.devices.realsense.stream_shadow import target_from_packet
from unisis.teleop.retarget.shadow import (
    SHADOW_FINGER_JOINTS,
    RelativeShadowPose,
    ShadowHandCalibration,
    ShadowHandTarget,
    StableShadowPose,
    apply_shadow_vertical_offset,
)
from unisis.utils import resolve_asset_path_preset


def packet_to_target(packet: dict[str, Any], hand: str) -> ShadowHandTarget | None:
    """The demo's strict protocol boundary: only measured RGB-D may control it."""
    return target_from_packet(packet, hand, ShadowHandCalibration())


def shadow_joint_indices(entity, joint_names: tuple[str, ...] = SHADOW_FINGER_JOINTS) -> list[int]:
    """Return indices local to the Shadow entity, as required by Genesis."""
    backend = entity._backend_entity
    return [int(backend.get_joint(name).dofs_idx_local[0]) for name in joint_names]


def apply_target(entity, target: ShadowHandTarget, joint_indices: list[int]) -> None:
    entity.set_position(target.position.tolist())
    entity.set_rotation(target.rotation_wxyz.tolist())
    entity.sync_to_backend()
    values = [target.joints[name] for name in SHADOW_FINGER_JOINTS]
    # Root pose synchronization can dominate a controller-only finger update.
    # Match the known-working Shadow demo: write the visible state immediately,
    # then retain it using the position controller.
    entity.set_dofs_position(values, joint_indices)
    entity.control_joint_positions(values, joint_indices)


def run(port: int, hand: str) -> None:
    sim = Unisis(device=Device.CPU)
    sim.initialize()
    sim.add_entity({"type": "plane", "position": [0.0, 0.0, 0.0]})
    # A visible table and simple rigid targets keep the floating hand away from
    # the floor and provide immediate depth/pose judgement in the viewer.
    sim.add_entity({"type": "box", "size": [0.55, 0.55, 0.04], "position": [0.42, 0.0, 0.16], "surface_color": [0.22, 0.28, 0.34]})
    for position, color in (((0.35, -0.12, 0.24), [0.85, 0.15, 0.10]), ((0.47, 0.08, 0.24), [0.08, 0.35, 0.90]), ((0.58, -0.04, 0.24), [0.92, 0.70, 0.08])):
        sim.add_entity({"type": "box", "size": [0.035, 0.035, 0.035], "position": list(position), "surface_color": color, "collision": True})
    entity = sim.add_entity({
        "type": "urdf",
        "file": resolve_asset_path_preset("shadow_hand"),
        "position": [0.42, 0.0, 0.48],
        "rotation": [1.0, 0.0, 0.0, 0.0],
        "fixed": True,
        "merge_fixed_links": False,
        "scale": 5.0,
        "prioritize_urdf_material": True,
    })
    sim.create_scene(
        auto_build=False,
        camera=CameraConfig(camera_pos=(0.70, -0.75, 0.55), camera_lookat=(0.42, 0.0, 0.37), camera_fov=42, max_FPS=60),
        sim_options=SimOptionsConfig(dt=0.004, gravity=(0.0, 0.0, -9.81)),
        rigid_options=RigidOptionsConfig(iterations=100, ls_iterations=100, noslip_iterations=5),
        show_viewer=True,
    )
    sim.build_scene(sync_entity_pose=True)
    joint_indices = shadow_joint_indices(entity)
    entity.set_joint_gains([600.0] * len(joint_indices), [60.0] * len(joint_indices), joint_indices)
    receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    receiver.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    receiver.bind(("127.0.0.1", port))
    receiver.setblocking(False)
    pose_calibrator = RelativeShadowPose(world_anchor=np.array([0.42, 0.0, 0.55]))
    pose_stabilizer = StableShadowPose()
    last_target = 0.0
    last_status = 0.0
    print(f"Shadow Hand Genesis receiver listening on UDP {port}; source must be realsense-depth", flush=True)
    try:
        while True:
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
                    vertical_offset_m = float(control.get("vertical_offset_m", 0.0)) if isinstance(control, dict) else 0.0
                    target = pose_stabilizer.update(
                        apply_shadow_vertical_offset(
                            pose_calibrator.update(packet_to_target(packet, hand)),
                            vertical_offset_m,
                        )
                    )
                except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError):
                    target = None
                if target is not None:
                    apply_target(entity, target, joint_indices)
                    last_target = time.monotonic()
            now = time.monotonic()
            if now - last_status > 1.0:
                status = "REAL DEPTH ACTIVE" if now - last_target < 0.4 else "IDLE"
                print(status, flush=True)
                last_status = now
            sim.step()
            time.sleep(0.004)
    finally:
        receiver.close()
        sim.stop_sync()
        sim.close_scene()


def main() -> None:
    parser = argparse.ArgumentParser(description="RealSense RGB-D Shadow Hand teleoperation in Unisis/Genesis")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--hand", choices=("left", "right"), default="left")
    args = parser.parse_args()
    run(args.port, args.hand)


if __name__ == "__main__":
    main()
