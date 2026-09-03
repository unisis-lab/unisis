"""RealSense RGB-D upper-body teleoperation for fixed-base G1 with Inspire FTP hands."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import socket
import time
from typing import Any

import numpy as np

from unisis import Unisis
from unisis.engine.config import CameraConfig, Device, RigidOptionsConfig, SimOptionsConfig
from genesis.vis.keybindings import Key, KeyAction, Keybind

from unisis.utils.realsense_g1_upper_body_retarget import (
    G1PalmTarget,
    G1UpperBodyRetargeter,
    G1UpperBodyTarget,
    HANGING_ARM,
    LEFT_FTP_JOINTS,
    LOCKED_WAIST,
    RIGHT_FTP_JOINTS,
    StableG1UpperBodyTarget,
    camera_point_to_g1_world,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
G1_FTP_URDF = PROJECT_ROOT / "assets/g1_description/g1_29dof_rev_1_0_with_inspire_hand_FTP.urdf"
WAIST_JOINTS = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
LEFT_ARM_JOINTS = (
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
)
RIGHT_ARM_JOINTS = tuple(name.replace("left_", "right_", 1) for name in LEFT_ARM_JOINTS)
LEFT_EE_LINK = "left_wrist_yaw_link"
RIGHT_EE_LINK = "right_wrist_yaw_link"
LEFT_SHOULDER_LINK = "left_shoulder_pitch_link"
RIGHT_SHOULDER_LINK = "right_shoulder_pitch_link"
LEG_JOINTS = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
)
FRAME_DT = 1.0 / 60.0
G1_BASE_POS = np.array([0.0, 0.0, 0.84])
SKELETON_ORIGIN_FALLBACK = np.array([0.0, 0.0, 1.10])
# Packet keys after native_demo L/R swap: 12/14/16 left, 11/13/15 right, 24 left hip, 23 right hip.
HEAD_JOINTS = (0,)
BODY_JOINTS = (11, 12, 23, 24)
UPPER_ARM_JOINTS = (13, 14)
FOREARM_JOINTS = (15, 16)
HEAD_BONES = ((0, 11), (0, 12))
BODY_BONES = ((11, 12), (11, 23), (12, 24), (23, 24))
UPPER_ARM_BONES = ((11, 13), (12, 14))
FOREARM_BONES = ((13, 15), (14, 16))
COLOR_HEAD = (0.98, 0.88, 0.12, 0.95)
COLOR_BODY = (0.95, 0.18, 0.18, 0.95)
COLOR_UPPER = (0.15, 0.45, 0.98, 0.95)
COLOR_FOREARM = (0.98, 0.40, 0.78, 0.95)
COLOR_HAND_L = (0.95, 0.75, 0.15, 0.95)
COLOR_HAND_R = (0.95, 0.45, 0.15, 0.95)
HAND_BONES = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
)
VIEW_MODES = ("both", "skeleton", "robot")


@dataclass(frozen=True)
class G1JointGroups:
    waist: tuple[int, ...]
    left_arm: tuple[int, ...]
    right_arm: tuple[int, ...]
    left_hand: tuple[int, ...]
    right_hand: tuple[int, ...]
    legs: tuple[int, ...]


class LatestDepthPacket:
    """Protocol boundary: retain only valid, latest measured RGB-D packets."""

    def __init__(self) -> None:
        self._latest: dict[str, Any] | None = None

    def offer(self, raw: bytes) -> None:
        try:
            packet = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError):
            return
        if isinstance(packet, dict) and packet.get("source") == "realsense-depth":
            self._latest = packet

    def take(self) -> dict[str, Any] | None:
        packet, self._latest = self._latest, None
        return packet


def _packet_point(packet: dict[str, Any], index: int) -> np.ndarray | None:
    body = packet.get("body")
    if not isinstance(body, dict):
        return None
    raw = body.get(str(index))
    try:
        point = np.asarray(raw, dtype=float)
    except (TypeError, ValueError):
        return None
    return point if point.shape == (3,) and np.all(np.isfinite(point)) else None


def _packet_hand(packet: dict[str, Any], side: str) -> np.ndarray | None:
    hands = packet.get("hands")
    raw = hands.get(side) if isinstance(hands, dict) else None
    try:
        hand = np.asarray(raw, dtype=float)
    except (TypeError, ValueError):
        return None
    return hand if hand.shape == (21, 3) and np.all(np.isfinite(hand)) else None


class MeasuredSkeletonOverlay:
    """Draw the live RealSense joints/bones on the robot's shoulder midpoint."""

    def __init__(self, scene, robot_entity) -> None:
        self._scene = scene
        self._robot = robot_entity
        self.mode = "both"
        self._last_packet: dict[str, Any] | None = None
        self._nodes: list[Any] = []

    def cycle_mode(self) -> None:
        self.mode = VIEW_MODES[(VIEW_MODES.index(self.mode) + 1) % len(VIEW_MODES)]
        print(f"VIEW={self.mode}  (V: both / skeleton / robot)", flush=True)
        self._apply_robot_visibility()
        if self.mode == "robot":
            self._clear_ours()
        elif self._last_packet is not None:
            self.draw(self._last_packet)

    def _clear_ours(self) -> None:
        for node in self._nodes:
            try:
                self._scene.clear_debug_object(node)
            except Exception:
                pass
        self._nodes = []

    def _add(self, node: Any) -> None:
        if node is not None:
            self._nodes.append(node)

    def _apply_robot_visibility(self) -> None:
        hidden = self.mode == "skeleton"
        try:
            self._robot._backend_entity.set_pos(np.array([0.0, 0.0, -5.0 if hidden else float(G1_BASE_POS[2])]))
        except Exception:
            pass

    def _origin(self) -> np.ndarray:
        left = _link_pos(self._robot, LEFT_SHOULDER_LINK)
        right = _link_pos(self._robot, RIGHT_SHOULDER_LINK)
        if left is not None and right is not None:
            return 0.5 * (left + right)
        return SKELETON_ORIGIN_FALLBACK.copy()

    def draw(self, packet: dict[str, Any]) -> None:
        self._last_packet = packet
        if self.mode == "robot":
            return
        self._clear_ours()
        origin = self._origin()
        world: dict[int, np.ndarray] = {}
        for index, color in (
            *((joint, COLOR_HEAD) for joint in HEAD_JOINTS),
            *((joint, COLOR_BODY) for joint in BODY_JOINTS),
            *((joint, COLOR_UPPER) for joint in UPPER_ARM_JOINTS),
            *((joint, COLOR_FOREARM) for joint in FOREARM_JOINTS),
        ):
            point = _packet_point(packet, index)
            if point is None:
                continue
            world[index] = camera_point_to_g1_world(point, origin)
            self._add(self._scene.draw_debug_sphere(world[index], radius=0.018, color=color))
        for bones, color in (
            (HEAD_BONES, COLOR_HEAD),
            (BODY_BONES, COLOR_BODY),
            (UPPER_ARM_BONES, COLOR_UPPER),
            (FOREARM_BONES, COLOR_FOREARM),
        ):
            for start, end in bones:
                if start in world and end in world:
                    self._add(self._scene.draw_debug_line(world[start], world[end], radius=0.006, color=color))
        for side, color in (("left", COLOR_HAND_L), ("right", COLOR_HAND_R)):
            hand = _packet_hand(packet, side)
            if hand is None:
                continue
            points = [camera_point_to_g1_world(hand[index], origin) for index in range(21)]
            for point in points:
                self._add(self._scene.draw_debug_sphere(point, radius=0.008, color=color))
            for start, end in HAND_BONES:
                self._add(self._scene.draw_debug_line(points[start], points[end], radius=0.003, color=color))
        frame = np.eye(4)
        frame[:3, 3] = origin
        self._add(self._scene.draw_debug_frame(frame, axis_length=0.12, origin_size=0.012, axis_radius=0.004))


def _indices(entity, names: tuple[str, ...]) -> tuple[int, ...]:
    backend = entity._backend_entity
    return tuple(int(backend.get_joint(name).dofs_idx_local[0]) for name in names)


def g1_joint_groups(entity) -> G1JointGroups:
    return G1JointGroups(
        waist=_indices(entity, WAIST_JOINTS),
        left_arm=_indices(entity, LEFT_ARM_JOINTS),
        right_arm=_indices(entity, RIGHT_ARM_JOINTS),
        left_hand=_indices(entity, LEFT_FTP_JOINTS),
        right_hand=_indices(entity, RIGHT_FTP_JOINTS),
        legs=_indices(entity, LEG_JOINTS),
    )


def _link_pos(entity, link_name: str) -> np.ndarray | None:
    link = entity.get_link(link_name)
    if link is None or not hasattr(link, "get_pos"):
        return None
    pos = link.get_pos()
    if hasattr(pos, "cpu"):
        pos = pos.cpu().numpy()
    pos = np.asarray(pos, dtype=float).reshape(-1)
    return pos[:3].copy() if pos.size >= 3 and np.all(np.isfinite(pos[:3])) else None


def _solve_arm_ik(entity, ee_link: str, palm: G1PalmTarget, arm_dofs: tuple[int, ...], fallback: np.ndarray) -> np.ndarray:
    """Position-only IK to the same world point the skeleton overlay uses for that palm."""
    left = _link_pos(entity, LEFT_SHOULDER_LINK)
    right = _link_pos(entity, RIGHT_SHOULDER_LINK)
    if left is None or right is None:
        return fallback
    target_pos = (0.5 * (left + right) + np.asarray(palm.relative_position, dtype=float)).tolist()
    try:
        result = entity.inverse_kinematics(
            target_pos,
            ee_link,
            None,
            dofs_idx_local=list(arm_dofs),
        )
        q = np.asarray(result[0], dtype=float).reshape(-1)
        if q.shape == (7,):
            arm = q
        elif q.size > max(arm_dofs):
            arm = np.asarray([q[index] for index in arm_dofs], dtype=float)
        else:
            return fallback
        return arm if arm.shape == (7,) and np.all(np.isfinite(arm)) else fallback
    except Exception:
        return fallback


def apply_target(entity, target: G1UpperBodyTarget, groups: G1JointGroups) -> None:
    """Right arm only: position IK to skeleton palm. Left arm/hand stay locked."""
    left = HANGING_ARM.copy()
    right = HANGING_ARM.copy()
    if target.right_palm is not None:
        right = _solve_arm_ik(entity, RIGHT_EE_LINK, target.right_palm, groups.right_arm, right)
    left_fingers = np.zeros(len(groups.left_hand), dtype=float)
    right_fingers = np.array([target.right_hand[name] for name in RIGHT_FTP_JOINTS], dtype=float)
    values = np.concatenate([
        LOCKED_WAIST,
        left,
        right,
        left_fingers,
        right_fingers,
        np.zeros(len(groups.legs), dtype=float),
    ])
    indices = list(groups.waist + groups.left_arm + groups.right_arm + groups.left_hand + groups.right_hand + groups.legs)
    backend = entity._backend_entity
    backend.set_dofs_position(values, dofs_idx_local=indices, zero_velocity=True)
    backend.control_dofs_position(values, dofs_idx_local=indices)


def _ready_pose(entity, groups: G1JointGroups) -> None:
    all_indices = list(groups.waist + groups.left_arm + groups.right_arm + groups.left_hand + groups.right_hand + groups.legs)
    values = np.concatenate([LOCKED_WAIST, HANGING_ARM, HANGING_ARM, np.zeros(len(groups.left_hand) + len(groups.right_hand) + len(groups.legs), dtype=float)])
    backend = entity._backend_entity
    n = len(all_indices)
    backend.set_dofs_kp(np.full(n, 4000.0), dofs_idx_local=all_indices)
    backend.set_dofs_kv(np.full(n, 40.0), dofs_idx_local=all_indices)
    backend.set_dofs_force_range(np.full(n, -80.0), np.full(n, 80.0), dofs_idx_local=all_indices)
    backend.set_dofs_position(values, dofs_idx_local=all_indices, zero_velocity=True)
    backend.control_dofs_position(values, dofs_idx_local=all_indices)


def run(port: int) -> None:
    sim = Unisis(device=Device.CPU)
    sim.initialize()
    sim.add_entity({"type": "plane", "position": [0.0, 0.0, 0.0]})
    g1 = sim.add_entity({
        "type": "urdf", "file": str(G1_FTP_URDF), "position": [0.0, 0.0, 0.84],
        "rotation": [1.0, 0.0, 0.0, 0.0], "fixed": True, "merge_fixed_links": False,
        "prioritize_urdf_material": True,
    })
    sim.create_scene(
        auto_build=False,
        camera=CameraConfig(camera_pos=(2.8, -3.0, 1.9), camera_lookat=(0.0, 0.0, 1.05), camera_fov=48, max_FPS=60),
        sim_options=SimOptionsConfig(dt=FRAME_DT, gravity=(0.0, 0.0, 0.0)),
        rigid_options=RigidOptionsConfig(iterations=20, ls_iterations=20, noslip_iterations=0),
        show_viewer=True,
        enable_unity_sync=False,
    )
    sim.build_scene(sync_entity_pose=True)
    groups = g1_joint_groups(g1)
    _ready_pose(g1, groups)
    sim.step()
    scene = sim.get_scene()
    overlay = MeasuredSkeletonOverlay(scene, g1)
    if scene is not None and getattr(scene, "viewer", None) is not None:
        scene.viewer.register_keybinds(
            Keybind("cycle_view", Key.V, KeyAction.PRESS, callback=overlay.cycle_mode),
        )
    receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    receiver.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    receiver.bind(("127.0.0.1", port))
    receiver.setblocking(False)
    packets = LatestDepthPacket()
    retargeter = G1UpperBodyRetargeter()
    stabilizer = StableG1UpperBodyTarget()
    last_target: G1UpperBodyTarget | None = None
    last_status = 0.0
    print(f"G1 Inspire Genesis receiver listening on UDP {port}; source must be realsense-depth", flush=True)
    print("Right-arm IK only; left arm locked. V: both / skeleton / robot", flush=True)
    try:
        while True:
            frame_start = time.monotonic()
            try:
                while True:
                    raw, _ = receiver.recvfrom(65535)
                    packets.offer(raw)
            except BlockingIOError:
                pass
            packet = packets.take()
            if packet is not None:
                overlay.draw(packet)
                target = stabilizer.update(retargeter.update(packet))
                if target is not None:
                    last_target = target
            if last_target is not None and overlay.mode != "skeleton":
                apply_target(g1, last_target, groups)
            now = time.monotonic()
            if now - last_status >= 0.5:
                if last_target is None:
                    status = "HOLD: waiting for measured RealSense body"
                else:
                    right = last_target.right_palm.relative_position if last_target.right_palm is not None else None
                    right_txt = "none" if right is None else f"rel=({right[0]:+.2f},{right[1]:+.2f},{right[2]:+.2f})"
                    status = f"VIEW={overlay.mode} | right-only IK {right_txt}"
                print(status, flush=True)
                last_status = now
            sim.step()
            remaining = FRAME_DT - (time.monotonic() - frame_start)
            if remaining > 0.0:
                time.sleep(remaining)
    finally:
        receiver.close()
        sim.stop_sync()
        sim.close_scene()


def main() -> None:
    parser = argparse.ArgumentParser(description="RealSense RGB-D G1 upper-body Inspire FTP teleoperation in Unisis/Genesis")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    run(args.port)


if __name__ == "__main__":
    main()
