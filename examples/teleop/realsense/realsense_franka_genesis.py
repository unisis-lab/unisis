"""RealSense RGB-D upper-body/hand to FR3 Franka teleoperation in Genesis.

The native RealSense tracker is a separate process.  This program never opens
a camera: it only receives ``source: realsense-depth`` UDP packets.  Start
with ``--synthetic`` for a camera-free Genesis smoke test.
"""
from __future__ import annotations

import argparse
import json
import socket
import time
from collections import deque
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from unisis import Unisis
from unisis.engine.config import CameraConfig, Device, RigidOptionsConfig, SimOptionsConfig
from unisis.utils.franka_grasp_primitive import (
    GraspPhase,
    GraspPrimitive,
    GraspableObject,
    HoldingReleaseGate,
    PinchTrigger,
    PrimitiveCommand,
    pinch_ratio,
    select_nearest_graspable,
)
from unisis.utils.franka_bbox_grasp import plan_bbox_grasp
from unisis.utils.genesis_debug_draw import genesis_draw_debug_line
from unisis.utils.genesis_debug_draw import GenesisEntityVisualHide
from unisis.utils.genesis_ee_probe_line import GenesisEEProbeLine
from unisis.utils.genesis_ee_roll_ring import GenesisEERollRing
from unisis.utils.newton_ee_probe_line import NewtonEEProbeLine
from unisis.utils.newton_ee_roll_ring import NewtonEERollRing
from unisis.teleop.retarget.franka import (
    FrankaHandTarget,
    FrankaTeleopCalibration,
    LockedWristRoll,
    RelativeFrankaPose,
    StableFrankaTarget,
    advance_gripper_width,
    apply_franka_vertical_offset,
    apply_palm_depth_forward,
    apply_palm_image_height,
    apply_palm_image_lateral,
    franka_teleop_calibration_for_mount,
    nudge_franka_target_cartesian,
    nudge_franka_target_planar,
    nudge_franka_target_vertical,
    camera_point_to_franka_world,
)
from unisis.teleop.devices.realsense.stream_franka import target_from_packet
from unisis.synthesis.utils.engines.grasp.geometry import (
    quat_to_rotmat_wxyz,
    rotmat_to_quat_wxyz,
)
from unisis.synthesis.utils import BaseEnvConfig, GenesisFrankaAdapter, close_gripper
from unisis.synthesis.utils.api.control import execute_joint_path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
LIBERO_ASSETS = PROJECT_ROOT / "assets/libero/assets"
TABLE_TOP_Z = 0.175  # tabletop_config centre 0.15 + half-height 0.025
LIBERO_OBJECT_SPAWN_Z = TABLE_TOP_Z + 0.05
LIBERO_GRASP_SPAWN_Z = TABLE_TOP_Z + 0.10
LIBERO_FIXTURE_SPAWN_Z = TABLE_TOP_Z + 0.02
MICROWAVE_OPEN_DOOR_RAD = -1.697
MICROWAVE_TOP_Z = LIBERO_FIXTURE_SPAWN_Z + 0.22

FRANKA_URDF = PROJECT_ROOT / "assets/franka_emika_panda/urdf/fr3_franka_hand.urdf"
FRANKA_ARM_JOINTS = (
    "fr3_joint1", "fr3_joint2", "fr3_joint3", "fr3_joint4",
    "fr3_joint5", "fr3_joint6", "fr3_joint7",
)
FRANKA_FINGER_JOINTS = ("fr3_finger_joint1", "fr3_finger_joint2")
EE_CANDIDATES = ("fr3_hand_tcp", "fr3_hand", "fr3_link7")
READY_ARM = np.array([0.0, -0.65, 0.0, -2.10, 0.0, 1.45, 0.60])
POLICY_PERIOD_S = 1.0 / 15.0
SIM_DT = 0.004
GRIPPER_RESPONSE_TAU_S = 0.012
# After opening the gripper, forbid commanded Z from going below the pose at
# release for this long — stops the arm from diving back into a just-placed object.
POST_RELEASE_NO_DESCEND_S = 0.80
TELEOP_MAX_STEP_M = 0.035
# In-memory rewind: keep the last N seconds of physics+teleop and restore on hotkey.
UNDO_HISTORY_S = 2.0
UNDO_SAMPLE_PERIOD_S = POLICY_PERIOD_S
UNDO_KEY_NAME = "B"
# Hold to freeze TCP XY (lateral+reach); only world-Z follows the hand.
VERTICAL_ONLY_KEY_NAME = "V"
HIDE_ROBOT_KEY_NAME = "F"
GRASP_TCP_QUAT_WXYZ = np.array([0.0, 1.0, 0.0, 0.0])
GRASP_SELECTION_RADIUS_M = float("inf")
FR3_LINK7_TO_TCP_M = 0.2104
FR3_LINK7_TO_TOOL_YAW_DEG = -45.0
DEFAULT_CONTROL_HAND = "right"
RESET_KEY_NAME = "Z"
RELEASE_KEY_NAME = "U"
ORIENTATION_NAMES = ("down", "up", "left", "right", "forward")
ROBOT_OVERLAY_UDP_ADDRESS = ("127.0.0.1", 8766)
FRANKA_OVERLAY_LINKS = tuple(f"fr3_link{index}" for index in range(8))
SKELETON_ORIGIN = np.array([0.0, 0.0, 0.40])  # Franka body (shoulder-mode / axes)
# Palm-mode first sight locks here — in front of the pedestal, never behind the base.
PALM_LOCK_ORIGIN = np.array([0.50, 0.0, 0.42])
WORKSPACE_CAMERA_RES = (160, 120)
EE_APPROACH_PROBE_LENGTH_M = 3.0
SKELETON_DRAW_PERIOD_S = 1.0 / 12.0
ROLL_RING_DRAW_PERIOD_S = 1.0 / 20.0
FRANKA_COLUMN_XY = np.array([0.0, 0.0])
KEYBOARD_NUDGE_YAW_DEG = 4.0
KEYBOARD_NUDGE_Z_M = 0.025
# Continuous world-frame EE drive (Newton ViewerGL). Avoid WASD/QE — camera.
KEYBOARD_EE_SPEED_M_S = 0.66


def _add_workspace_cameras(
    scene,
    *,
    gui: bool,
    front: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Three cameras on the same scene. GUI=False: we draw small windows ourselves."""
    del gui
    common = dict(res=WORKSPACE_CAMERA_RES, GUI=False, near=0.02)
    top = dict(
        pos=(0.45, 0.0, 1.40),
        lookat=(0.45, 0.0, 0.05),
        up=(1.0, 0.0, 0.0),
        fov=50,
    )
    if front:
        top.update(front)
    return {
        "top": scene.add_camera(
            **top,
            **common,
        ),
        "rear": scene.add_camera(
            pos=(-0.95, 0.0, 0.62),
            lookat=(0.45, 0.0, 0.35),
            up=(0.0, 0.0, 1.0),
            fov=50,
            **common,
        ),
        "gripper": scene.add_camera(
            pos=(0.50, 0.0, 0.50),
            lookat=(0.70, 0.0, 0.40),
            fov=75,
            **common,
        ),
    }


def _safe_get_link(franka: Any, name: str) -> Any | None:
    try:
        return franka.get_link(name)
    except Exception:
        return None


def _gripper_camera_link(franka: Any, fallback_link_name: str) -> tuple[str, Any]:
    """Pick a real FR3 link for the eye-in-hand cam (this URDF has no hand_tcp)."""
    for name in ("fr3_link7", "fr3_leftfinger", "fr3_rightfinger", fallback_link_name):
        link = _safe_get_link(franka, name)
        if link is not None:
            return name, link
    raise RuntimeError("No FR3 link available for the gripper camera")


def _attach_gripper_camera(camera: Any, link: Any, link_name: str) -> None:
    """Eye-in-hand: between the jaws, outward along approach.

    Bundled FR3 links stop at ``fr3_link7`` + fingers.  TCP is ``FR3_LINK7_TO_TCP_M``
    along link7 +Z, so the camera sits a bit past that, looking further out.
    """
    # Genesis cameras look along local −Z.
    offset = np.eye(4)
    if link_name == "hand":
        # Official Panda eye_in_hand quat (0, 0.707, 0.707, 0):
        # fingers sit on the left and right, look along hand +Z.
        # The old Ry(180) rolled this 90°, so the whole gripper sat on the right edge.
        offset[:3, :3] = np.array([
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
        ])
        offset[:3, 3] = np.array([0.05, 0.0, 0.0])
    else:
        offset[:3, :3] = np.array([
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0],
        ])
        if link_name == "fr3_link7":
            outward = FR3_LINK7_TO_TCP_M + 0.04
        elif "finger" in link_name:
            outward = 0.02
        else:
            outward = controlled_link_to_tcp_offset_m(link_name) + 0.04
        offset[:3, 3] = np.array([0.0, 0.0, outward])
    camera.attach(link, offset)
    camera.move_to_attach()


def _capture_camera_rgb_silent(camera: Any) -> np.ndarray | None:
    """RGB for dataset export (no OpenCV window)."""
    if camera is None:
        return None
    if getattr(camera, "_attached_link", None) is not None:
        try:
            camera.move_to_attach()
        except Exception:
            pass
    try:
        result = camera.render(rgb=True)
    except Exception:
        return None
    rgb = result[0] if isinstance(result, (tuple, list)) else result
    if rgb is None:
        return None
    arr = np.asarray(rgb)
    if hasattr(arr, "cpu"):
        arr = arr.cpu().numpy()
    return arr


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
COLOR_HAND = (0.95, 0.45, 0.15, 0.95)
HAND_BONES = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
)


class LiveSynthesisPrimitiveEnv:
    """Small Unisis primitive runtime around the already-built live Genesis scene.

    It exposes the same timing/adapter boundary used by synthesis primitives,
    while retaining the RGB-D receiver and overlay publisher owned by this demo.
    """

    def __init__(self, sim: Unisis, robot_adapter: GenesisFrankaAdapter, step_observer=None) -> None:
        self.sim = sim
        self.robot_adapter = robot_adapter
        self.config = BaseEnvConfig(
            backend="genesis",
            enable_unity_sync=True,
            dt=0.004,
            pd_control_hz=250.0,
            target_update_hz=50.0,
        )
        # Constants extracted from BaseEnvConfig fields that were removed upstream.
        self.config_path_num_waypoints = 70
        self.config_joint_path_final_hold_ms = 60.0
        self.config_gripper_pre_force_steps = 180
        self.config_gripper_post_force_steps = 120
        self.config_gripper_sustain_closed_steps = 220
        self.sustain_grasp_force = False
        self._step_observer = step_observer
        self._observer_counter = 0
        self.cancel_check = None

    def require_robot_adapter(self) -> GenesisFrankaAdapter:
        return self.robot_adapter

    def get_sim_dt_seconds(self) -> float:
        return float(self.config.dt)

    def milliseconds_to_steps(self, duration_ms: float | int) -> int:
        return max(1, int(np.ceil(float(duration_ms) / (self.config.dt * 1000.0))))

    def step(self, duration_ms: float | int | None = None) -> None:
        steps = 1 if duration_ms is None else self.milliseconds_to_steps(duration_ms)
        for _ in range(steps):
            if self.cancel_check is not None and self.cancel_check():
                raise GraspExecutionCancelled("manual release requested")
            if self.sustain_grasp_force:
                self.robot_adapter.apply_grasp_force()
            self.sim.step()
            self._observer_counter += 1
            if self._step_observer is not None and self._observer_counter % 4 == 0:
                self._step_observer()


class GraspExecutionCancelled(RuntimeError):
    """Raised from a simulation step so an atomic grasp can stop immediately."""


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
    """Draw RealSense body/hand on the same Franka origin used by palm IK."""

    def __init__(self, scene, body_origin: np.ndarray, palm_lock_origin: np.ndarray, transform: np.ndarray, control_hand: str) -> None:
        self._scene = scene
        self._body_origin = np.asarray(body_origin, dtype=float)
        self._palm_lock_origin = np.asarray(palm_lock_origin, dtype=float)
        self._transform = np.asarray(transform, dtype=float)
        self._hand = control_hand
        self._nodes: list[Any] = []
        self._palm_reference: np.ndarray | None = None
        self._tracking_mode = "shoulder"

    def reset_palm_reference(self) -> None:
        self._palm_reference = None

    def _clear(self) -> None:
        for node in self._nodes:
            try:
                self._scene.clear_debug_object(node)
            except Exception:
                pass
        self._nodes = []

    def _add(self, node: Any) -> None:
        if node is not None:
            self._nodes.append(node)

    def _to_world(self, point: np.ndarray, reach_scale: float, tracking_mode: str) -> np.ndarray:
        cam = np.asarray(point, dtype=float)
        origin = self._palm_lock_origin if tracking_mode == "palm" else self._body_origin
        if tracking_mode == "palm":
            if self._palm_reference is None:
                self._palm_reference = cam.copy()
            cam = cam - self._palm_reference
        world = camera_point_to_franka_world(cam, origin, self._transform)
        world[0] = origin[0] + (world[0] - origin[0]) * reach_scale
        if tracking_mode == "palm":
            world[0] = max(float(world[0]), float(origin[0]) + 0.08)
        return world

    def draw(
        self,
        packet: dict[str, Any],
        *,
        palm_world_override: np.ndarray | None = None,
    ) -> None:
        if self._scene is None:
            return
        # Genesis viewer debug primitives; Newton ViewerGL has no equivalent yet.
        if not hasattr(self._scene, "draw_debug_sphere"):
            return
        self._clear()
        control = packet.get("control", {})
        reach_scale = 1.0
        tracking_mode = "shoulder"
        if isinstance(control, dict):
            tracking_mode = str(control.get("tracking_mode", "shoulder"))
            raw_scale = control.get("reach_scale", 1.0)
            try:
                reach_scale = float(np.clip(float(raw_scale), 0.25, 3.0))
            except (TypeError, ValueError):
                reach_scale = 1.0
        if tracking_mode != self._tracking_mode:
            self._palm_reference = None
            self._tracking_mode = tracking_mode
        world: dict[int, np.ndarray] = {}
        if tracking_mode != "palm":
            for index, color in (
                *((joint, COLOR_HEAD) for joint in HEAD_JOINTS),
                *((joint, COLOR_BODY) for joint in BODY_JOINTS),
                *((joint, COLOR_UPPER) for joint in UPPER_ARM_JOINTS),
                *((joint, COLOR_FOREARM) for joint in FOREARM_JOINTS),
            ):
                point = _packet_point(packet, index)
                if point is None:
                    continue
                world[index] = self._to_world(point, reach_scale, tracking_mode)
                self._add(self._scene.draw_debug_sphere(world[index], radius=0.018, color=color))
            for bones, color in (
                (HEAD_BONES, COLOR_HEAD),
                (BODY_BONES, COLOR_BODY),
                (UPPER_ARM_BONES, COLOR_UPPER),
                (FOREARM_BONES, COLOR_FOREARM),
            ):
                for start, end in bones:
                    if start in world and end in world:
                        self._add(genesis_draw_debug_line(self._scene, world[start], world[end], radius=0.006, color=color))
        hand = _packet_hand(packet, self._hand)
        if hand is not None:
            # Lock reference to palm centre so the drawn hand sits on the robot origin at first sight.
            if tracking_mode == "palm" and self._palm_reference is None:
                self._palm_reference = np.mean(hand[[0, 5, 9, 13, 17]], axis=0).copy()
            if palm_world_override is not None:
                # Anchor the drawn hand on the same world point that drives IK (Franka mapped TCP).
                origin = self._palm_lock_origin if tracking_mode == "palm" else self._body_origin
                palm_cam = np.mean(hand[[0, 5, 9, 13, 17]], axis=0)
                palm_base = camera_point_to_franka_world(
                    palm_cam, origin, self._transform
                )
                palm_target = np.asarray(palm_world_override, dtype=float).reshape(3)
                points = []
                for index in range(21):
                    tip = camera_point_to_franka_world(
                        hand[index], origin, self._transform
                    )
                    points.append(palm_target + (tip - palm_base))
            else:
                points = [
                    self._to_world(hand[index], reach_scale, tracking_mode)
                    for index in range(21)
                ]
            for point in points:
                self._add(self._scene.draw_debug_sphere(point, radius=0.008, color=COLOR_HAND))
            for start, end in HAND_BONES:
                self._add(genesis_draw_debug_line(self._scene, points[start], points[end], radius=0.003, color=COLOR_HAND))
        frame = np.eye(4)
        frame[:3, 3] = self._palm_lock_origin if tracking_mode == "palm" else self._body_origin
        self._add(self._scene.draw_debug_frame(frame, axis_length=0.12, origin_size=0.012, axis_radius=0.004))


def execute_unisis_grasp_plan(env: LiveSynthesisPrimitiveEnv, plan) -> dict[str, int]:
    """Execute the standard Unisis plan/Cartesian/force-close/lift chain.

    This deliberately does not weld or special-case the selected object. The
    bbox engine supplies a generic grasp pose; Genesis contact and sustained
    finger force are responsible for keeping the object in the gripper.
    """
    adapter = env.require_robot_adapter()
    env.sustain_grasp_force = False
    adapter.open_gripper(float(plan.open_width))
    env.step(80)

    print("UNISIS_PRIMITIVE phase=planned_approach", flush=True)
    approach_path = adapter.plan_to_pose(
        target_pos=np.asarray(plan.approach_position, dtype=float),
        target_quat=np.asarray(plan.rotation_wxyz, dtype=float),
        open_width=float(plan.open_width),
        num_waypoints=int(env.config_path_num_waypoints),
    )
    execute_joint_path(
        env,
        approach_path,
        final_hold_ms=float(env.config_joint_path_final_hold_ms),
        control_mode="position",
    )

    print("UNISIS_PRIMITIVE phase=cartesian_descend", flush=True)
    descent_path = adapter.cartesian_push_to_pose(
        target_pos=np.asarray(plan.grasp_position, dtype=float),
        target_quat=np.asarray(plan.rotation_wxyz, dtype=float),
        open_width=float(plan.open_width),
        step_size=0.002,
    )
    execute_joint_path(
        env,
        descent_path,
        final_hold_ms=float(env.config_joint_path_final_hold_ms),
        control_mode="position",
    )

    print("UNISIS_PRIMITIVE phase=force_close", flush=True)
    close_gripper(env, gripper_width=0.0, bound_object=None)
    env.sustain_grasp_force = True

    print("UNISIS_PRIMITIVE phase=cartesian_lift", flush=True)
    lift_path = adapter.cartesian_push_to_pose(
        target_pos=np.asarray(plan.lift_position, dtype=float),
        target_quat=np.asarray(plan.rotation_wxyz, dtype=float),
        open_width=0.0,
        step_size=0.002,
    )
    execute_joint_path(
        env,
        lift_path,
        final_hold_ms=float(env.config_joint_path_final_hold_ms),
        control_mode="position",
    )
    return {
        "approach_waypoints": len(approach_path),
        "descent_waypoints": len(descent_path),
        "lift_waypoints": len(lift_path),
    }


def _yaw_quaternion(degrees: float) -> np.ndarray:
    half_angle = 0.5 * np.deg2rad(float(degrees))
    return np.array([np.cos(half_angle), 0.0, 0.0, np.sin(half_angle)])


FR3_LINK7_TO_TOOL_QUAT_WXYZ = _yaw_quaternion(FR3_LINK7_TO_TOOL_YAW_DEG)


def controlled_link_to_tcp_offset_m(ee_link: str) -> float:
    if ee_link == "fr3_link7":
        return FR3_LINK7_TO_TCP_M
    if ee_link in ("fr3_hand", "hand"):
        # Both models put the finger bodies at +0.0584 along the hand frame's Z.
        # fr3_hand used 0.1034 (the URDF fingertip frame), so every Newton TCP
        # readout sat 4.5 cm past the Genesis one and swung with wrist tilt.
        return 0.058
    return 0.0


def controlled_link_tcp_pose(
    link_position: np.ndarray,
    link_quaternion_wxyz: np.ndarray,
    ee_link: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the physical gripper TCP pose for selection and visualization."""
    link_rotation = quat_to_rotmat_wxyz(np.asarray(link_quaternion_wxyz, dtype=float))
    tcp_position = np.asarray(link_position, dtype=float) + link_rotation @ np.array([
        0.0,
        0.0,
        controlled_link_to_tcp_offset_m(ee_link),
    ])
    tcp_rotation = link_rotation
    if ee_link == "fr3_link7":
        tcp_rotation = tcp_rotation @ quat_to_rotmat_wxyz(FR3_LINK7_TO_TOOL_QUAT_WXYZ)
    return tcp_position, rotmat_to_quat_wxyz(tcp_rotation)


def make_simulation(
    simulator_factory=Unisis,
    *,
    backend: str = "genesis",
) -> Unisis:
    """Create Unisis on CPU; Unity sync uses default service (config.yaml port 9888)."""
    return simulator_factory(backend=backend, device=Device.CPU)


def packet_to_target(
    packet: dict[str, Any],
    hand: str,
    *,
    calibration: FrankaTeleopCalibration | None = None,
    roll_tracker: LockedWristRoll | None = None,
    dt: float | None = None,
) -> FrankaHandTarget | None:
    """Strict protocol boundary: only physically measured RGB-D controls FR3."""
    return target_from_packet(
        packet,
        hand,
        calibration or FrankaTeleopCalibration(),
        roll_tracker=roll_tracker,
        dt=dt,
    )


def _packet_cardinal(control: dict[str, Any], hand: str) -> str | None:
    raw = control.get("finger_cardinal")
    if isinstance(raw, dict):
        value = raw.get(hand)
        if value is None and len(raw) == 1:
            value = next(iter(raw.values()))
    else:
        value = raw
    if value in ORIENTATION_NAMES:
        return str(value)
    return None


def controlled_link_target(tool_target: FrankaHandTarget, ee_link: str) -> FrankaHandTarget:
    """Convert the desired physical gripper orientation to the link Genesis controls.

    The bundled FR3 URDF exposes ``fr3_link7`` as the IK link.  Its fixed
    descendants rotate the hand/TCP -45 degrees around local Z, so link7 must
    receive the inverse fixed rotation.  Position remains the calibrated link7
    anchor used by the existing realtime mapping.
    """
    rotation = np.asarray(tool_target.rotation_wxyz, dtype=float).copy()
    if ee_link == "fr3_link7":
        tool_rotation = quat_to_rotmat_wxyz(rotation)
        link7_to_tool = quat_to_rotmat_wxyz(FR3_LINK7_TO_TOOL_QUAT_WXYZ)
        rotation = rotmat_to_quat_wxyz(tool_rotation @ link7_to_tool.T)
    return FrankaHandTarget(
        np.asarray(tool_target.position, dtype=float).copy(),
        rotation,
        float(tool_target.gripper_width),
        float(tool_target.elbow_preference),
    )


def autonomous_target(
    manual: FrankaHandTarget,
    command: PrimitiveCommand,
    *,
    current_position: np.ndarray | None = None,
    current_gripper_width: float | None = None,
) -> FrankaHandTarget:
    """Keep each autonomous 6-D IK request coherent and slow only contact motion."""
    position = np.asarray(command.position, dtype=float).copy()
    if current_position is not None and command.phase in (GraspPhase.DESCEND, GraspPhase.CLOSE):
        current = np.asarray(current_position, dtype=float)
        delta = position - current
        distance = float(np.linalg.norm(delta))
        max_step = 0.010
        if distance > max_step:
            position = current + delta * (max_step / distance)
    width = float(command.gripper_width)
    if current_gripper_width is not None:
        current_width = float(current_gripper_width)
        width = float(np.clip(width, current_width - 0.003, current_width + 0.003))
    return FrankaHandTarget(
        position,
        GRASP_TCP_QUAT_WXYZ.copy() if command.rotation_wxyz is None else np.asarray(command.rotation_wxyz, dtype=float).copy(),
        width,
        float(manual.elbow_preference),
    )


def can_start_grasp(primitive: GraspPrimitive) -> bool:
    """A new request may never interrupt an active primitive or a held object."""
    return not primitive.active and not primitive.holding


def cancel_grasp_control(primitive: GraspPrimitive, env, robot_adapter) -> None:
    """Cancel an in-flight/held grasp and force the physical gripper open."""
    primitive.cancel("manual_release")
    env.sustain_grasp_force = False
    robot_adapter.open_gripper()


def held_gripper_target(manual: FrankaHandTarget) -> FrankaHandTarget:
    """Resume human Cartesian control while keeping a successful grasp latched."""
    return FrankaHandTarget(
        np.asarray(manual.position, dtype=float).copy(),
        np.asarray(manual.rotation_wxyz, dtype=float).copy(),
        0.0,
        float(manual.elbow_preference),
    )


def runtime_control_target(
    manual: FrankaHandTarget,
    *,
    primitive: GraspPrimitive,
    primitive_command: PrimitiveCommand | None,
    current_position: np.ndarray,
    current_gripper_width: float,
    force_open: bool,
) -> FrankaHandTarget:
    """Choose control ownership without freezing a successfully held object."""
    if primitive_command is not None:
        return autonomous_target(
            manual,
            primitive_command,
            current_position=current_position,
            current_gripper_width=current_gripper_width,
        )
    if force_open:
        return FrankaHandTarget(
            manual.position.copy(),
            manual.rotation_wxyz.copy(),
            0.080,
            manual.elbow_preference,
        )
    if primitive.holding:
        return held_gripper_target(manual)
    return manual


def post_grasp_tracking_state(
    plan,
    previous_target: FrankaHandTarget,
    calibration: FrankaTeleopCalibration,
    pinch_trigger: PinchTrigger,
) -> tuple[RelativeFrankaPose, StableFrankaTarget, FrankaHandTarget, PinchTrigger]:
    """Rebase live hand motion at the lift pose and preserve release hysteresis."""
    seeded_target = FrankaHandTarget(
        np.asarray(plan.lift_position, dtype=float).copy(),
        np.asarray(plan.rotation_wxyz, dtype=float).copy(),
        0.0,
        float(previous_target.elbow_preference),
    )
    return (
        RelativeFrankaPose(
            world_anchor=np.asarray(plan.lift_position, dtype=float),
            calibration=calibration,
            absolute=False,
        ),
        StableFrankaTarget(initial_target=seeded_target, max_step_m=TELEOP_MAX_STEP_M),
        seeded_target,
        pinch_trigger,
    )


def franka_joint_indices(entity, joint_names: tuple[str, ...]) -> list[int]:
    """Local DOF indices for named arm/finger joints.

    Genesis must use ``dofs_idx_local`` (entity-local). ``dof_start`` is scene-global
    and will IndexError inside ``control_dofs_position`` when the scene has many bodies.
    Newton / MuJoCo use Unisis ``get_joint_indices``.
    """
    backend = getattr(entity, "_backend_entity", None)
    # Genesis RigidEntity joints expose dofs_idx_local. MuJoCoEntity.get_joint returns
    # plain dicts — do not treat that as the Genesis path.
    if (
        backend is not None
        and hasattr(backend, "get_joint")
        and not hasattr(backend, "_bind_mujoco")
    ):
        out: list[int] = []
        for name in joint_names:
            joint = backend.get_joint(name)
            if joint is None:
                raise RuntimeError(f"Missing robot joint: {name}")
            local = getattr(joint, "dofs_idx_local", None)
            if local is not None and len(local) > 0:
                out.append(int(local[0]))
            elif hasattr(joint, "dof_start"):
                out.append(int(joint.dof_start))
            else:
                raise RuntimeError(f"Cannot resolve DOF index for joint: {name}")
        return out
    idxs = entity.get_joint_indices(list(joint_names))
    if len(idxs) != len(joint_names):
        raise RuntimeError(
            f"Missing robot joints: want {len(joint_names)} {joint_names}, "
            f"got {len(idxs)} from {getattr(entity, 'get_joint_names', lambda: [])()}"
        )
    return [int(x) for x in idxs]


def apply_ready_pose(franka, motor_indices: list[int]) -> None:
    """Enter active joint-position control immediately so gravity cannot drop FR3."""
    command = READY_ARM.tolist() + [0.04, 0.04]
    franka.set_dofs_position(command, motor_indices)
    franka.set_joint_gains(
        [900.0] * 7 + [1200.0, 1200.0],
        [75.0] * 7 + [100.0, 100.0],
        motor_indices,
    )
    franka.control_joint_positions(command, joint_indices=motor_indices)


def reset_physics_scene(
    sim: Unisis,
    franka,
    motor_indices: list[int],
    joint_inits: list[tuple[Any, dict[str, float]]] | None = None,
) -> None:
    """Restore all scene entities and immediately re-enable the FR3 pose hold."""
    sim.reset_scene()
    if joint_inits:
        apply_libero_initial_joints(joint_inits)
    apply_ready_pose(franka, motor_indices)


def split_control(q: np.ndarray, motor_indices: list[int]) -> tuple[list[float], list[float]]:
    """Extract seven arm and two finger commands from an IK/DOF vector."""
    values = np.asarray(q, dtype=float).reshape(-1)
    selected = values[motor_indices] if len(values) > max(motor_indices) else values[:len(motor_indices)]
    return selected[:7].astype(float).tolist(), selected[7:9].astype(float).tolist()


def select_continuous_solution(candidates: list[np.ndarray], current_arm: np.ndarray, elbow_preference: float) -> np.ndarray:
    """Choose an IK solution continuous with the arm and close to elbow posture.

    The fourth FR3 joint is never directly commanded from a person.  It is
    solely a redundancy cost used to select among valid Cartesian IK results.
    """
    if not candidates:
        raise ValueError("IK produced no candidate arm solutions")
    current = np.asarray(current_arm, dtype=float)
    def score(candidate: np.ndarray) -> float:
        arm = np.asarray(candidate, dtype=float)
        continuity = float(np.sum((arm - current) ** 2))
        elbow_cost = 0.75 * float((arm[3] - elbow_preference) ** 2)
        return continuity + elbow_cost
    return np.asarray(min(candidates, key=score), dtype=float)


def _full_qpos(entity) -> np.ndarray | None:
    # Genesis IK seeds need full qpos (n_qs). Motor-only DOFs break init_qpos length checks.
    backend = getattr(entity, "_backend_entity", None)
    if backend is not None and hasattr(backend, "get_qpos"):
        try:
            raw = backend.get_qpos()
            if hasattr(raw, "cpu"):
                raw = raw.cpu().numpy()
            values = np.asarray(raw, dtype=float)
            if values.size > 0 and np.all(np.isfinite(values)):
                return values[0].copy() if values.ndim > 1 else values.copy()
        except Exception:
            pass
    if hasattr(entity, "get_dof_positions"):
        try:
            vals = np.asarray(entity.get_dof_positions(None), dtype=float).reshape(-1)
            if vals.size > 0 and np.all(np.isfinite(vals)):
                return vals.copy()
        except Exception:
            pass
    return None


def _ik_candidates(
    entity,
    ee_link: str,
    target: FrankaHandTarget,
    motor_indices: list[int],
    current_arm: np.ndarray,
    report_failures: bool = False,
    position_only: bool = False,
) -> list[np.ndarray]:
    """Solve seeded IK candidates for 6-D palm pose (position + orientation)."""
    full_qpos = _full_qpos(entity)
    seeds: list[np.ndarray | None] = [full_qpos]
    arm_joint4_dof = int(motor_indices[3])
    # Seeds from motor DOFs: index by position in arm command (joint4 = 3), not raw DOF id.
    seed_joint4_slot = 3
    if full_qpos is not None and len(full_qpos) > seed_joint4_slot:
        for offset in (-0.45, 0.0, 0.45):
            seed = full_qpos.copy()
            # Prefer writing the elbow DOF when full_qpos is motor-ordered.
            if len(full_qpos) == len(motor_indices) or len(full_qpos) >= 7:
                idx = seed_joint4_slot if len(full_qpos) >= 7 else arm_joint4_dof
                if idx < len(seed):
                    seed[idx] = float(np.clip(target.elbow_preference + offset, -3.03, -0.16))
                    seeds.append(seed)
    candidates: list[np.ndarray] = []
    seen: set[tuple[float, ...]] = set()
    failures: list[str] = []
    quat = None if position_only else target.rotation_wxyz.tolist()
    current_arm = np.asarray(current_arm, dtype=float).reshape(-1)
    scored: list[tuple[float, np.ndarray]] = []
    for seed in seeds:
        try:
            # Do NOT pass Newton-only kwargs (e.g. ik_iterations) into Genesis IK.
            kwargs: dict[str, Any] = {}
            if seed is not None:
                kwargs["init_qpos"] = seed
            result = entity.inverse_kinematics(
                target.position.tolist(), ee_link, quat, **kwargs
            )
            arm, _ = split_control(np.asarray(result[0], dtype=float), motor_indices)
            candidate = np.asarray(arm, dtype=float)
            key = tuple(np.round(candidate, 5))
            if len(candidate) == 7 and np.all(np.isfinite(candidate)) and key not in seen:
                seen.add(key)
                candidates.append(candidate)
                if current_arm.size >= 7:
                    scored.append(
                        (float(np.sum((candidate - current_arm[:7]) ** 2)), candidate)
                    )
                else:
                    scored.append((0.0, candidate))
        except Exception as exc:
            failures.append(str(exc))
            continue
    if report_failures and not candidates:
        print(f"GRASP_IK_HOLD target={np.round(target.position, 3).tolist()} errors={failures[:1]}", flush=True)
    if candidates:
        return candidates
    # Soft fallback: never freeze at current forever if we somehow had no parseable arms.
    if scored:
        scored.sort(key=lambda x: x[0])
        return [scored[0][1]]
    return [np.asarray(current_arm, dtype=float)]


def _synthetic_packet(step: int, hand: str, pinch: bool = False) -> dict[str, Any]:
    """Finite headless verification input; it does not access a camera."""
    phase = step * 0.035
    # Mid-relative: −Z toward camera (same live packet convention as G1).
    wrist = np.array([0.025 * np.sin(phase), 0.045 * np.sin(phase * 0.7), -0.28 + 0.04 * np.cos(phase)])
    points = np.zeros((21, 3), dtype=float)
    points[0] = wrist
    points[1:5] = wrist + np.array([[-0.02, 0.01, 0.0], [-0.04, 0.03, 0.0], [-0.06, 0.05, 0.0], [-0.07, 0.07, 0.0]])
    for mcp, pip, dip, tip, x in ((5, 6, 7, 8, 0.04), (9, 10, 11, 12, 0.0), (13, 14, 15, 16, -0.03), (17, 18, 19, 20, -0.06)):
        points[mcp] = wrist + [x, 0.04, 0.0]
        points[pip] = wrist + [x, 0.075, 0.0]
        points[dip] = wrist + [x, 0.105, 0.0]
        points[tip] = wrist + [x, 0.130, 0.0]
    if pinch:
        points[4] = points[8] + [0.010, 0.0, 0.0]
        points[6] = wrist + [0.04, 0.075, 0.0]
        points[7] = wrist + [0.02, 0.095, 0.0]
    left_body = {"11": [0.18, 0.0, 0.0], "12": [-0.18, 0.0, 0.0], "13": [0.10, -0.10, -0.15], "14": [-0.10, -0.10, -0.15]}
    return {"source": "realsense-depth", "hands": {hand: points.tolist()}, "body": left_body, "control": {"vertical_offset_m": 0.0}}


def libero_table_object_configs() -> list[dict[str, Any]]:
    """LIBERO kitchen props on the existing table, spaced so they do not overlap."""
    hope = LIBERO_ASSETS / "stable_hope_objects"
    scanned = LIBERO_ASSETS / "stable_scanned_objects"
    turbo = LIBERO_ASSETS / "turbosquid_objects"
    articulated = LIBERO_ASSETS / "articulated_objects"
    z = LIBERO_OBJECT_SPAWN_Z
    gz = LIBERO_GRASP_SPAWN_Z
    fz = LIBERO_FIXTURE_SPAWN_Z
    mz = MICROWAVE_TOP_Z
    return [
        {
            "name": "microwave",
            "graspable": False,
            "fixed": True,
            "type": "mjcf",
            "file": str(articulated / "microwave.xml"),
            "position": [0.68, -0.28, fz],
            "euler": [0.0, 0.0, -90.0],
            "initial_joints": {"microjoint": MICROWAVE_OPEN_DOOR_RAD},
        },
        {
            "name": "flat_stove",
            "graspable": False,
            "fixed": True,
            "type": "mjcf",
            "file": str(articulated / "flat_stove.xml"),
            "position": [0.70, 0.22, fz],
        },
        {
            "name": "basket",
            "graspable": False,
            "fixed": True,
            "type": "mjcf",
            "file": str(scanned / "basket/basket.xml"),
            "position": [0.52, 0.20, z],
        },
        {
            "name": "white_bowl",
            "graspable": True,
            "type": "mjcf",
            "file": str(scanned / "white_bowl/white_bowl.xml"),
            "position": [0.34, 0.04, gz],
        },
        {
            "name": "black_bowl",
            "graspable": True,
            "type": "mjcf",
            "file": str(scanned / "akita_black_bowl/akita_black_bowl.xml"),
            "position": [0.32, 0.30, gz],
        },
        {
            "name": "moka_pot_1",
            "graspable": True,
            "type": "mjcf",
            "file": str(turbo / "moka_pot/moka_pot.xml"),
            "position": [0.30, -0.32, gz],
        },
        {
            "name": "alphabet_soup",
            "graspable": True,
            "type": "mjcf",
            "file": str(hope / "alphabet_soup/alphabet_soup.xml"),
            "position": [0.64, -0.22, mz],
        },
        {
            "name": "ketchup",
            "graspable": True,
            "type": "mjcf",
            "file": str(hope / "ketchup/ketchup.xml"),
            "position": [0.74, -0.22, mz],
        },
        {
            "name": "cookies",
            "graspable": True,
            "type": "mjcf",
            "file": str(hope / "cookies/cookies.xml"),
            "position": [0.64, -0.34, mz],
        },
        {
            "name": "cream_cheese",
            "graspable": True,
            "type": "mjcf",
            "file": str(hope / "cream_cheese/cream_cheese.xml"),
            "position": [0.74, -0.34, mz],
        },
        {
            "name": "porcelain_mug",
            "graspable": True,
            "type": "mjcf",
            "file": str(turbo / "porcelain_mug/porcelain_mug.xml"),
            "position": [0.55, 0.0, gz],
        },
    ]


def apply_libero_initial_joints(joint_inits: list[tuple[Any, dict[str, float]]]) -> None:
    """Open articulated fixtures (microwave door) and snapshot that as the Z-reset pose."""
    for entity, joints in joint_inits:
        for joint_name, value in joints.items():
            entity.set_joint_position(str(joint_name), float(value))
        entity.sync_to_backend()
        entity.save_initial_state()


def tabletop_config() -> dict[str, Any]:
    """A fixed tabletop keeps dynamic grasp targets in the robot workspace."""
    return {
        "type": "box",
        "size": [0.74, 0.74, 0.05],
        "position": [0.47, 0.0, 0.15],
        "surface_color": [0.20, 0.25, 0.32],
        "collision": True,
        "fixed": True,
        "tags": ["planar_reflect"],
    }


def _vector3(value: Any) -> np.ndarray:
    if hasattr(value, "cpu"):
        value = value.cpu().numpy()
    array = np.asarray(value, dtype=float)
    if array.ndim > 1:
        array = array[0]
    return array.reshape(-1)[:3].copy()


def _vector4(value: Any) -> np.ndarray:
    if hasattr(value, "cpu"):
        value = value.cpu().numpy()
    array = np.asarray(value, dtype=float)
    if array.ndim > 1:
        array = array[0]
    return array.reshape(-1)[:4].copy()


def _link_pos_quat(link: Any) -> tuple[np.ndarray, np.ndarray]:
    """Genesis RigidLink (get_pos/get_quat) or Unisis/Newton link dict."""
    if isinstance(link, dict):
        return _vector3(link.get("position")), _vector4(link.get("rotation"))
    return _vector3(link.get_pos()), _vector4(link.get_quat())


def _entity_link_pose(entity: Any, link_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Prefer Unisis get_link_pose; fall back to get_link + pos/quat."""
    if hasattr(entity, "get_link_pose"):
        try:
            pos, quat = entity.get_link_pose(link_name)
            return _vector3(pos), _vector4(quat)
        except Exception:
            pass
    link = entity.get_link(link_name)
    if link is None:
        raise KeyError(f"Link {link_name!r} not found")
    return _link_pos_quat(link)


def _entity_pos_quat(entity: Any) -> tuple[np.ndarray, np.ndarray]:
    """Root pose via Unisis get_pos/get_quat (works for Genesis and Newton)."""
    return _vector3(entity.get_pos()), _vector4(entity.get_quat())


def _graspable_positions(objects: list[Any]) -> list[GraspableObject]:
    found: list[GraspableObject] = []
    for index, entity in enumerate(objects):
        try:
            position = _vector3(entity.get_pos())
        except Exception:
            backend = getattr(entity, "_backend_entity", None)
            if backend is None or not hasattr(backend, "get_pos"):
                continue
            position = _vector3(backend.get_pos())
        if position.shape == (3,) and np.all(np.isfinite(position)):
            found.append(GraspableObject(f"object-{index}", position))
    return found


def _publish_franka_overlay(
    sender: socket.socket,
    franka,
    ee_link: str,
    gripper_width: float,
    *,
    orientation_locked: bool = False,
    orientation_cardinal: str | None = None,
) -> None:
    """Send measured link/TCP state back to the native RGB viewer."""
    links: dict[str, list[float]] = {}
    for name in FRANKA_OVERLAY_LINKS:
        try:
            pos, _ = _entity_link_pose(franka, name)
            links[name] = pos.tolist()
        except Exception:
            continue
    try:
        link_position, link_quaternion = _entity_link_pose(franka, ee_link)
        tcp_position, tcp_rotation = controlled_link_tcp_pose(
            link_position,
            link_quaternion,
            ee_link,
        )
    except Exception:
        return
    payload = {
        "source": "unisis-franka-genesis",
        "timestamp_ms": int(time.monotonic() * 1000),
        "links": links,
        "tcp_position": tcp_position.tolist(),
        "tcp_rotation_wxyz": tcp_rotation.tolist(),
        "gripper_width": float(gripper_width),
        "orientation_locked": bool(orientation_locked),
        "orientation_cardinal": str(orientation_cardinal or ""),
    }
    try:
        sender.sendto(json.dumps(payload, separators=(",", ":")).encode(), ROBOT_OVERLAY_UDP_ADDRESS)
    except OSError:
        pass


def _add_scene(sim: Unisis) -> tuple[Any, list[Any], list[tuple[Any, dict[str, float]]]]:
    sim.add_entity({"type": "plane", "position": [0.0, 0.0, 0.0]})
    sim.add_entity(tabletop_config())
    graspable: list[Any] = []
    joint_inits: list[tuple[Any, dict[str, float]]] = []
    for spec in libero_table_object_configs():
        payload = {"type": spec["type"], "file": spec["file"], "position": spec["position"]}
        if spec.get("fixed"):
            payload["fixed"] = True
        if spec.get("euler") is not None:
            payload["euler"] = spec["euler"]
        entity = sim.add_entity(payload)
        if spec.get("initial_joints"):
            joint_inits.append((entity, dict(spec["initial_joints"])))
        if spec.get("graspable", True):
            graspable.append(entity)
    franka = sim.add_entity({
        "type": "urdf",
        "file": str(FRANKA_URDF),
        "position": [0.0, 0.0, 0.0],
        "rotation": [1.0, 0.0, 0.0, 0.0],
        "use_fixed_base": True,
        "gravity_compensation": 1.0,
    })
    return franka, graspable, joint_inits


def _target_from_current_ee(franka: Any, ee_link: str, gripper_width: float) -> FrankaHandTarget | None:
    try:
        pos, quat = _entity_link_pose(franka, ee_link)
    except Exception:
        return None
    return FrankaHandTarget(
        pos,
        quat,
        float(gripper_width),
        -1.6,
    )


def _copy_hand_target(target: FrankaHandTarget | None) -> FrankaHandTarget | None:
    if target is None:
        return None
    return FrankaHandTarget(
        np.asarray(target.position, dtype=float).copy(),
        np.asarray(target.rotation_wxyz, dtype=float).copy(),
        float(target.gripper_width),
        float(target.elbow_preference),
    )


def _prune_undo_history(history: deque, now: float) -> None:
    cutoff = now - UNDO_HISTORY_S
    while history and float(history[0]["t"]) < cutoff:
        history.popleft()


def run(
    port: int,
    hand: str,
    show_viewer: bool = True,
    synthetic: bool = False,
    synthetic_grasp: bool = False,
    max_steps: int = 0,
    debug_gesture: bool = False,
    gesture_grasp: bool = False,
    *,
    add_scene_fn=_add_scene,
    skeleton_origin: np.ndarray | None = None,
    palm_lock_origin: np.ndarray | None = None,
    camera_pos: tuple[float, float, float] = (1.15, -1.25, 0.92),
    camera_lookat: tuple[float, float, float] = (0.42, 0.0, 0.32),
    camera_up: tuple[float, float, float] = (0.0, 0.0, 1.0),
    franka_column_xy: np.ndarray | None = None,
    franka_base_z: float = 0.0,
    franka_base_yaw_rad: float = 0.0,
    arm_joints: tuple[str, ...] | None = None,
    finger_joints: tuple[str, ...] | None = None,
    ee_candidates: tuple[str, ...] | None = None,
    ee_fallback: str | None = None,
    backend: str = "genesis",
    scene_yaml: str | Path | None = None,
    auto_reset_on_success: bool = True,
    paper_trial: Any | None = None,
    paper_demo_buffer: Any | None = None,
    enable_stage_constraints: bool = True,
    enable_recovery: bool = True,
    enable_adaptive: bool = True,
    reach_z_low_rel: float | None = None,
) -> None:
    world_skeleton_origin = np.asarray(skeleton_origin if skeleton_origin is not None else SKELETON_ORIGIN, dtype=float)
    world_palm_lock_origin = np.asarray(palm_lock_origin if palm_lock_origin is not None else PALM_LOCK_ORIGIN, dtype=float)
    column_xy = np.asarray(franka_column_xy if franka_column_xy is not None else FRANKA_COLUMN_XY, dtype=float)
    # TCP XYZ mapping and workspace clip are relative to this pedestal mount.
    base_z = float(franka_base_z)
    base_xy = column_xy[:2].copy()
    base_yaw = float(franka_base_yaw_rad)
    # Allow callers to override joint/link names for non-FR3 robots (e.g. panda MJCF).
    _arm_joints = arm_joints if arm_joints is not None else FRANKA_ARM_JOINTS
    _finger_joints = finger_joints if finger_joints is not None else FRANKA_FINGER_JOINTS
    _ee_candidates = ee_candidates if ee_candidates is not None else EE_CANDIDATES
    _ee_fallback = ee_fallback if ee_fallback is not None else "fr3_hand"
    sim = make_simulation(backend=str(backend).strip().lower() or "genesis")
    sim.initialize()
    franka, cubes, joint_inits = add_scene_fn(sim)
    _backend = str(getattr(sim, "_backend_name", backend) or backend).strip().lower()
    sim_dt = 0.004
    backend_scene_kwargs: dict[str, Any] = {}
    if _backend == "newton":
        # XPBD cannot hold stiff joint position targets. MuJoCo tracks joint_target_q
        # like the official newton.examples Franka demos. Do NOT kinematic-write DOFs
        # each frame — that teleports fingers through contacts (jitter + ghost grasp).
        backend_scene_kwargs["newton_solver"] = "mujoco"
        backend_scene_kwargs["mujoco_njmax"] = 5000
        rigid = RigidOptionsConfig(
            iterations=50,
            ls_iterations=50,
            noslip_iterations=3,
            enable_collision=True,
            enable_joint_limit=True,
        )
    else:
        rigid = RigidOptionsConfig(
            iterations=100,
            ls_iterations=100,
            noslip_iterations=5,
            enable_collision=True,
            enable_joint_limit=True,
        )
    sim.create_scene(
        auto_build=False,
        camera=CameraConfig(
            camera_pos=camera_pos,
            camera_lookat=camera_lookat,
            camera_up=camera_up,
            camera_fov=45,
            max_FPS=60,
        ),
        sim_options=SimOptionsConfig(dt=sim_dt, gravity=(0.0, 0.0, -9.81), substeps=1),
        rigid_options=rigid,
        show_viewer=show_viewer,
        enable_unity_sync=True,
        **backend_scene_kwargs,
    )
    workspace_cameras = None
    if paper_demo_buffer is not None:
        try:
            gs_scene = sim.get_scene()
            if gs_scene is not None:
                front_cam = None
                if base_z <= 0.35:
                    # LIBERO floor agentview. The old (0.45, 0, 1.4) top-down is not this scene.
                    front_cam = dict(
                        pos=(0.896577, 0.0, 0.65),
                        lookat=(0.2176, 0.0, 0.227),
                        up=(-0.5288, 0.0, 0.8488),
                        fov=45,
                    )
                workspace_cameras = _add_workspace_cameras(
                    gs_scene, gui=False, front=front_cam
                )
                print(
                    "[paper-exp3] obs cameras ON (top=front, gripper=wrist) for demo export",
                    flush=True,
                )
        except Exception as exc:
            print(f"[paper-exp3] obs cameras unavailable: {exc}", flush=True)
            workspace_cameras = None
    sim.build_scene(sync_entity_pose=True)
    apply_libero_initial_joints(joint_inits)
    ee_link = franka.resolve_preferred_link_name(_ee_candidates, _ee_fallback)
    if workspace_cameras is not None:
        camera_link_name, camera_link = _gripper_camera_link(franka, ee_link)
        _attach_gripper_camera(workspace_cameras["gripper"], camera_link, camera_link_name)
        print(f"Gripper camera on {camera_link_name}: between fingers, looking outward", flush=True)
    motor_indices = franka_joint_indices(franka, _arm_joints + _finger_joints)
    if len(motor_indices) != 9:
        raise RuntimeError("Robot arm/finger joints not found — check arm_joints/finger_joints args")
    # Newton MuJoCo: finger ke=100 (cube-stacking soft place) cannot hold ~0.3 kg on
    # lift (pinch force ~ ke*gap ≈ 2 N). Use IsaacLab-like ke=1000; keep slow close
    # (no snap) so first contact still does not eject the prop.
    if _backend == "newton":
        joint_kp = (4500, 4500, 3500, 3500, 2000, 2000, 2000, 1000, 1000)
        joint_kv = (450, 450, 350, 350, 200, 200, 200, 100, 100)
        force_lower = (-87, -87, -87, -87, -12, -12, -12, -100, -100)
        force_upper = (87, 87, 87, 87, 12, 12, 12, 100, 100)
        gripper_response_tau_s = 0.25
        gripper_snap_closed = False
    elif _backend == "mujoco":
        # Official MuJoCo: drive tendon actuator; no snap (instant 0↔0.08 looks broken).
        joint_kp = (4500, 4500, 3500, 3500, 2000, 2000, 2000, 1200, 1200)
        joint_kv = (450, 450, 350, 350, 200, 200, 200, 100, 100)
        force_lower = (-87, -87, -87, -87, -12, -12, -12, -100, -100)
        force_upper = (87, 87, 87, 87, 12, 12, 12, 100, 100)
        gripper_response_tau_s = 0.20
        gripper_snap_closed = False
    else:
        joint_kp = (4500, 4500, 3500, 3500, 2000, 2000, 2000, 1200, 1200)
        joint_kv = (450, 450, 350, 350, 200, 200, 200, 100, 100)
        force_lower = (-87, -87, -87, -87, -12, -12, -12, -100, -100)
        force_upper = (87, 87, 87, 87, 12, 12, 12, 100, 100)
        gripper_response_tau_s = GRIPPER_RESPONSE_TAU_S
        gripper_snap_closed = True
    robot_adapter = GenesisFrankaAdapter(
        franka,
        ee_link_name=ee_link,
        fingers_dof=motor_indices[-2:],
        hand_to_grasp_center_local=(0.0, 0.0, controlled_link_to_tcp_offset_m(ee_link)),
        gripper_open_width=0.04,
        joint_names=_arm_joints + _finger_joints,
        joint_kp=joint_kp,
        joint_kv=joint_kv,
        force_lower=force_lower,
        force_upper=force_upper,
        grasp_force=(-20.0, -20.0) if _backend == "newton" else (-3.0, -3.0),
        default_qpos=READY_ARM.tolist() + [0.04, 0.04],
    )
    robot_adapter.configure_robot()
    apply_ready_pose(franka, motor_indices)
    overlay_sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    receiver = None
    if not synthetic:
        receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        receiver.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        receiver.bind(("127.0.0.1", port))
        receiver.setblocking(False)

    orientation_locked = [False]
    locked_cardinal = ["down"]
    last_live_cardinal = ["down"]
    last_lock_seq = [-1]

    def publish_overlay_step() -> None:
        try:
            fingers = np.asarray(franka.get_dof_positions(motor_indices[-2:]), dtype=float).reshape(-1)
            width = float(np.sum(fingers[:2])) if fingers.size >= 2 else 0.0
            _publish_franka_overlay(
                overlay_sender,
                franka,
                ee_link,
                width,
                orientation_locked=orientation_locked[0],
                orientation_cardinal=locked_cardinal[0] if orientation_locked[0] else last_live_cardinal[0],
            )
        except Exception:
            pass

    primitive_env = LiveSynthesisPrimitiveEnv(sim, robot_adapter, publish_overlay_step)
    calibration = franka_teleop_calibration_for_mount(base_xy, base_z, base_yaw)
    if reach_z_low_rel is not None:
        # Floor scenes: image bottom must reach the ground. The stock floor
        # window stops 16 cm up, which was for a low box table.
        z_low = float(reach_z_low_rel)
        low = np.array(calibration.workspace_low, dtype=float, copy=True)
        low[2] = min(float(low[2]), z_low)
        calibration = replace(calibration, reach_z_low_rel=z_low, workspace_low=low)
        print(
            f"[teleop] image-bottom TCP z = base {base_z:.2f} + {z_low:.2f} m",
            flush=True,
        )
    # Locked orientation keeps one roll DOF; filter it as a scalar angle about
    # the frozen approach axis instead of rebuilding a frame per packet.
    wrist_roll = LockedWristRoll()
    last_packet_time = 0.0
    pose = RelativeFrankaPose(world_anchor=world_skeleton_origin.copy(), calibration=calibration, absolute=True)
    # Adaptive OFF → huge max_step (effectively pass-through before IK).
    _stab_max_step = TELEOP_MAX_STEP_M if enable_adaptive else 1.0e6
    stabilizer = StableFrankaTarget(max_step_m=_stab_max_step)
    if not enable_adaptive:
        print("[ablation] adaptive OFF (StableFrankaTarget pass-through)", flush=True)
    if not enable_stage_constraints:
        print("[ablation] stage constraints OFF (no orient lock / V-axis pin)", flush=True)
    if not enable_recovery:
        print("[ablation] recovery OFF (undo disabled)", flush=True)
    pinch_trigger = PinchTrigger()
    release_gate = HoldingReleaseGate()
    grasp_primitive = GraspPrimitive(
        controlled_link_to_tcp_m=controlled_link_to_tcp_offset_m(ee_link)
    )
    post_release_floor_z: list[float | None] = [None]
    post_release_until = [0.0]
    scene = sim.get_scene()
    skeleton = MeasuredSkeletonOverlay(
        scene,
        world_skeleton_origin,
        world_palm_lock_origin,
        calibration.camera_to_robot,
        hand,
    ) if show_viewer and _backend != "mujoco" else None
    ee_probe_line = None
    roll_ring = None
    if show_viewer and scene is not None:
        if _backend == "newton":
            hit_entities: list[Any] = []
            try:
                hit_entities = list(sim.get_entity_manager().get_all_entities())
            except Exception:
                hit_entities = list(cubes) if cubes else []
            ee_probe_line = NewtonEEProbeLine(
                scene,
                franka,
                ee_link,
                hit_entities=hit_entities,
                mode="tool_z",
                max_length=EE_APPROACH_PROBE_LENGTH_M,
            )
            if not ee_probe_line.enabled:
                ee_probe_line = None
            roll_ring = NewtonEERollRing(scene)
            if not roll_ring.enabled:
                roll_ring = None
            if ee_probe_line is not None:
                print(
                    "EE aids (Newton): red probe + yellow aim rings; "
                    "cyan roll ring when X-locked",
                    flush=True,
                )
        elif _backend == "mujoco":
            # MuJoCo passive viewer has no Genesis/Newton debug draw overlays.
            ee_probe_line = None
            roll_ring = None
        else:
            ee_probe_line = GenesisEEProbeLine(
                scene,
                franka,
                ee_link,
                mode="tool_z",
                max_length=EE_APPROACH_PROBE_LENGTH_M,
                radius=0.0025,
            )
            if not ee_probe_line.enabled:
                ee_probe_line = None
            roll_ring = GenesisEERollRing(scene)
            if not roll_ring.enabled:
                roll_ring = None
    tracking_mode = "shoulder"
    last_tracking_mode = tracking_mode
    reset_requested = [False]
    undo_requested = [False]
    grasp_requested = [False]
    release_requested = [False]
    gesture_grasp_enabled = [bool(gesture_grasp)]
    space_gripper_held = [False]
    space_open_pulse = [False]
    vertical_only_held = [False]
    vertical_only_xy: list[np.ndarray | None] = [None]
    primitive_env.cancel_check = lambda: release_requested[0]
    release_open_until = 0.0
    undo_history: deque[dict[str, Any]] = deque()
    last_undo_sample_time = 0.0

    def _toggle_gesture_grasp() -> None:
        gesture_grasp_enabled[0] = not gesture_grasp_enabled[0]
        print(f"GESTURE_GRASP={'ON' if gesture_grasp_enabled[0] else 'OFF'}  (1: toggle)", flush=True)

    def _arm_post_release_protect() -> None:
        """Snap teleop to the current EE and forbid descending for a short window."""
        current = _target_from_current_ee(franka, ee_link, commanded_gripper_width)
        if current is None:
            return
        post_release_floor_z[0] = float(current.position[2])
        post_release_until[0] = time.monotonic() + POST_RELEASE_NO_DESCEND_S
        stabilizer.seed(current)
        nonlocal last_target
        last_target = current

    def _space_close() -> None:
        space_gripper_held[0] = True
        space_open_pulse[0] = False
        print("SPACE_GRIPPER: close", flush=True)

    def _space_open() -> None:
        space_gripper_held[0] = False
        space_open_pulse[0] = True
        _arm_post_release_protect()
        print("SPACE_GRIPPER: open", flush=True)

    def _toggle_orientation_lock() -> None:
        if not enable_stage_constraints:
            print("[ablation] X ignored (stage constraints OFF)", flush=True)
            return
        if orientation_locked[0]:
            orientation_locked[0] = False
            print("ORIENT UNLOCKED: overall direction follows the palm", flush=True)
            return
        orientation_locked[0] = True
        locked_cardinal[0] = last_live_cardinal[0]
        wrist_roll.release()
        print(f"ORIENT LOCKED: {locked_cardinal[0]} — wrist roll only (X to unlock)", flush=True)

    def _vertical_only_press() -> None:
        nonlocal last_target
        if not enable_stage_constraints:
            print("[ablation] V ignored (stage constraints OFF)", flush=True)
            return
        vertical_only_held[0] = True
        source = last_target
        if source is None:
            source = _target_from_current_ee(franka, ee_link, commanded_gripper_width)
        if source is None:
            vertical_only_xy[0] = None
            print("VERTICAL_ONLY ON: waiting for EE pose", flush=True)
            return
        vertical_only_xy[0] = np.asarray(source.position[:2], dtype=float).copy()
        print(
            f"VERTICAL_ONLY ON: XY locked at {np.round(vertical_only_xy[0], 3).tolist()} (Z free)",
            flush=True,
        )

    def _vertical_only_release() -> None:
        vertical_only_held[0] = False
        vertical_only_xy[0] = None
        print("VERTICAL_ONLY OFF: XY follows hand again", flush=True)

    robot_visual_hide: GenesisEntityVisualHide | None = None
    if show_viewer and scene is not None and _backend == "genesis":
        robot_visual_hide = GenesisEntityVisualHide(scene, franka)

    def _toggle_robot_visual() -> None:
        if robot_visual_hide is None:
            print("ROBOT_VISUAL: hide unavailable (no viewer)", flush=True)
            return
        hidden = robot_visual_hide.toggle()
        print(
            "ROBOT_VISUAL HIDDEN (probe/markers/objects stay)"
            if hidden
            else "ROBOT_VISUAL SHOWN",
            flush=True,
        )

    def _pin_target_xy(target: FrankaHandTarget | None) -> FrankaHandTarget | None:
        """While V is held, keep world XY fixed; only Z (and rotation/gripper) update."""
        if target is None or not vertical_only_held[0]:
            return target
        locked = vertical_only_xy[0]
        if locked is None:
            vertical_only_xy[0] = np.asarray(target.position[:2], dtype=float).copy()
            locked = vertical_only_xy[0]
        position = np.asarray(target.position, dtype=float).copy()
        position[0] = float(locked[0])
        position[1] = float(locked[1])
        return FrankaHandTarget(
            position,
            np.asarray(target.rotation_wxyz, dtype=float).copy(),
            target.gripper_width,
            target.elbow_preference,
        )

    keyboard_yaw_step_rad = float(np.deg2rad(KEYBOARD_NUDGE_YAW_DEG))

    def _apply_keyboard_nudge(*, yaw_rad: float = 0.0, delta_z: float = 0.0) -> None:
        nonlocal last_target
        if vertical_only_held[0] and abs(yaw_rad) > 1e-9:
            yaw_rad = 0.0
        if last_target is None:
            last_target = _target_from_current_ee(franka, ee_link, commanded_gripper_width)
        if last_target is None:
            return
        updated = last_target
        if abs(yaw_rad) > 1e-9:
            updated = nudge_franka_target_planar(updated, column_xy, yaw_rad, calibration)
        if abs(delta_z) > 1e-9:
            updated = nudge_franka_target_vertical(updated, delta_z, calibration)
        last_target = updated
        stabilizer.seed(updated)
        print(
            f"KEYBOARD_NUDGE pos={np.round(updated.position, 3).tolist()} "
            f"yaw_deg={np.rad2deg(yaw_rad):+.1f} dz={delta_z:+.3f}",
            flush=True,
        )

    def _apply_keyboard_ee_delta(delta_xyz: np.ndarray) -> None:
        """World-frame TCP translation while a keyboard EE key is held."""
        nonlocal last_target
        if float(np.linalg.norm(delta_xyz)) < 1e-12:
            return
        if last_target is None:
            last_target = _target_from_current_ee(franka, ee_link, commanded_gripper_width)
        if last_target is None:
            return
        updated = nudge_franka_target_cartesian(last_target, delta_xyz, calibration)
        if vertical_only_held[0] and vertical_only_xy[0] is not None:
            pinned = np.asarray(updated.position, dtype=float).copy()
            pinned[0] = float(vertical_only_xy[0][0])
            pinned[1] = float(vertical_only_xy[0][1])
            updated = FrankaHandTarget(
                pinned,
                np.asarray(updated.rotation_wxyz, dtype=float).copy(),
                updated.gripper_width,
                updated.elbow_preference,
            )
        last_target = updated
        stabilizer.seed(updated)

    newton_viewer = None
    newton_z_held = [False]
    newton_x_held = [False]
    newton_v_held = [False]
    newton_ee_driving = [False]
    mujoco_viewer = None
    mujoco_z_held = [False]
    mujoco_x_held = [False]
    mujoco_v_held = [False]
    # Reused as last SPACE toggle time (seconds) for debounce.
    mujoco_space_latched = [0.0]
    if show_viewer:
        scene = sim.get_scene()
        viewer = getattr(scene, "viewer", None) if scene is not None else None
        if viewer is None and scene is not None:
            viewer = getattr(scene, "_viewer", None)
        if _backend == "mujoco" and scene is not None:
            # MuJoCo scene wrapper exposes is_key_down via launch_passive key_callback.
            mujoco_viewer = scene if hasattr(scene, "is_key_down") else None
            if mujoco_viewer is not None:
                print(
                    "KEYBOARD (MuJoCo): SPACE toggle=close/open, X=lock direction, "
                    "V toggle=XY lock, Z=reset "
                    "(macOS interactive viewer needs mjpython)",
                    flush=True,
                )
        if _backend == "newton" and viewer is not None and hasattr(viewer, "is_key_down"):
            # Genesis register_keybinds does not exist on ViewerGL. Poll SPACE for the
            # gripper and swallow Newton's default Space=pause binding.
            newton_viewer = viewer
            try:
                gui = getattr(newton_viewer, "gui", None)
                if gui is not None and hasattr(gui, "handle_key_press"):
                    _newton_key_press = gui.handle_key_press

                    def _newton_key_press_no_space_pause(symbol, close_fn=None, _orig=_newton_key_press):
                        import pyglet

                        if symbol == pyglet.window.key.SPACE:
                            return
                        return _orig(symbol, close_fn)

                    gui.handle_key_press = _newton_key_press_no_space_pause
                if hasattr(newton_viewer, "_paused"):
                    newton_viewer._paused = False
                if hasattr(newton_viewer, "set_reset_callback"):
                    newton_viewer.set_reset_callback(
                        lambda: reset_requested.__setitem__(0, True)
                    )
                print(
                    "KEYBOARD (Newton): SPACE hold=close / release=open, "
                    "X=lock/unlock gripper direction, "
                    "V hold=XY lock (Z only), "
                    "I/K ±Y  J/L ±X  U/O ±Z (world, hold to move), "
                    "Z or viewer Reset=scene reset (Space-pause disabled)",
                    flush=True,
                )
            except Exception as exc:
                print(f"Newton SPACE gripper unavailable: {exc}", flush=True)
                newton_viewer = None
                newton_z_held[0] = False
                newton_x_held[0] = False
                newton_v_held[0] = False
        if viewer is not None and hasattr(viewer, "register_keybinds"):
            try:
                from genesis.vis.keybindings import Key, KeyAction, Keybind

                viewer.register_keybinds(
                    # Genesis DefaultControls: Z/RELEASE = reset_camera. Disable it so
                    # scene reset does not snap the orbit view back to the start pose.
                    Keybind(
                        "reset_camera",
                        getattr(Key, RESET_KEY_NAME),
                        KeyAction.RELEASE,
                        callback=lambda: None,
                    ),
                    Keybind(
                        "reset_realsense_franka_demo",
                        getattr(Key, RESET_KEY_NAME),
                        KeyAction.PRESS,
                        callback=lambda: reset_requested.__setitem__(0, True),
                    ),
                    Keybind(
                        "trigger_realsense_franka_grasp",
                        Key.G,
                        KeyAction.PRESS,
                        callback=lambda: grasp_requested.__setitem__(0, True),
                    ),
                    Keybind(
                        "release_realsense_franka_grasp",
                        getattr(Key, RELEASE_KEY_NAME),
                        KeyAction.PRESS,
                        callback=lambda: release_requested.__setitem__(0, True),
                    ),
                    Keybind(
                        "toggle_gesture_grasp",
                        Key.NUM_1,
                        KeyAction.PRESS,
                        callback=_toggle_gesture_grasp,
                    ),
                    Keybind(
                        "space_close_gripper",
                        Key.SPACE,
                        KeyAction.PRESS,
                        callback=_space_close,
                    ),
                    Keybind(
                        "space_open_gripper",
                        Key.SPACE,
                        KeyAction.RELEASE,
                        callback=_space_open,
                    ),
                    Keybind(
                        "nudge_ee_left",
                        Key.LEFT,
                        KeyAction.PRESS,
                        callback=lambda: _apply_keyboard_nudge(yaw_rad=keyboard_yaw_step_rad),
                    ),
                    Keybind(
                        "nudge_ee_right",
                        Key.RIGHT,
                        KeyAction.PRESS,
                        callback=lambda: _apply_keyboard_nudge(yaw_rad=-keyboard_yaw_step_rad),
                    ),
                    Keybind(
                        "nudge_ee_up",
                        Key.UP,
                        KeyAction.PRESS,
                        callback=lambda: _apply_keyboard_nudge(delta_z=KEYBOARD_NUDGE_Z_M),
                    ),
                    Keybind(
                        "nudge_ee_down",
                        Key.DOWN,
                        KeyAction.PRESS,
                        callback=lambda: _apply_keyboard_nudge(delta_z=-KEYBOARD_NUDGE_Z_M),
                    ),
                    Keybind(
                        "toggle_orientation_lock",
                        Key.X,
                        KeyAction.PRESS,
                        callback=_toggle_orientation_lock,
                    ),
                    # Steal Genesis DefaultControls "vertex_normals" (V/RELEASE) — unused for teleop.
                    Keybind(
                        "vertex_normals",
                        getattr(Key, VERTICAL_ONLY_KEY_NAME),
                        KeyAction.RELEASE,
                        callback=_vertical_only_release,
                    ),
                    Keybind(
                        "vertical_only_lock",
                        getattr(Key, VERTICAL_ONLY_KEY_NAME),
                        KeyAction.PRESS,
                        callback=_vertical_only_press,
                    ),
                    # Steal Genesis DefaultControls "face_normals" (F) — unused for teleop.
                    Keybind(
                        "face_normals",
                        getattr(Key, HIDE_ROBOT_KEY_NAME),
                        KeyAction.RELEASE,
                        callback=lambda: None,
                    ),
                    Keybind(
                        "toggle_robot_visual",
                        getattr(Key, HIDE_ROBOT_KEY_NAME),
                        KeyAction.PRESS,
                        callback=_toggle_robot_visual,
                    ),
                    *(
                        [
                            Keybind(
                                "undo_realsense_franka_teleop",
                                getattr(Key, UNDO_KEY_NAME),
                                KeyAction.PRESS,
                                callback=lambda: undo_requested.__setitem__(0, True),
                            )
                        ]
                        if enable_recovery
                        else []
                    ),
                    overwrite=True,
                )
                undo_hint = (
                    f"B=undo ~{UNDO_HISTORY_S:.0f}s"
                    if enable_recovery
                    else "B=undo DISABLED"
                )
                print(
                    "KEYBOARD: X=lock/unlock gripper direction, arrows=nudge EE, "
                    "SPACE hold=close / release=open, G=grasp, U=ungrasp, Z=reset, "
                    f"V hold=XY lock (Z only), F=hide/show robot, {undo_hint}, "
                    "1=toggle gesture-grasp",
                    flush=True,
                )
            except Exception as exc:
                print(f"RESET CONTROL unavailable: {exc}", flush=True)
    last_target: FrankaHandTarget | None = None
    last_policy_time = 0.0
    last_status_time = 0.0
    if _backend == "newton":
        print(
            "Newton teleop: PD joint targets + physics every frame "
            "(no kinematic set_dofs; contacts can resist the gripper)",
            flush=True,
        )
    elif _backend == "mujoco":
        print(
            "MuJoCo teleop: Mink IK + position actuators; freejoint cubes integrate under mj_step",
            flush=True,
        )
    last_skeleton_time = 0.0
    last_roll_ring_time = 0.0
    last_gesture_debug_time = 0.0
    last_grasp_phase: str | None = None
    last_arm_command = np.asarray(READY_ARM, dtype=float)
    gripper_desired_width = 0.080
    commanded_gripper_width = 0.080
    step = 0

    def _capture_undo_snapshot(now: float) -> None:
        nonlocal last_undo_sample_time
        if getattr(_capture_undo_snapshot, "_disabled", False):
            return
        if now - last_undo_sample_time < UNDO_SAMPLE_PERIOD_S and undo_history:
            return
        try:
            backend = sim.get_backend_state()
        except Exception as exc:
            # Newton has no in-memory state dump — stop retrying every frame.
            _capture_undo_snapshot._disabled = True  # type: ignore[attr-defined]
            print(f"UNDO buffer unavailable ({exc}); undo disabled for this run.", flush=True)
            return
        snap: dict[str, Any] = {
            "t": float(now),
            "backend": backend,
            "last_arm_command": np.asarray(last_arm_command, dtype=float).copy(),
            "last_target": _copy_hand_target(last_target),
            "gripper_desired_width": float(gripper_desired_width),
            "commanded_gripper_width": float(commanded_gripper_width),
            "space_gripper_held": bool(space_gripper_held[0]),
            "orientation_locked": bool(orientation_locked[0]),
            "locked_cardinal": str(locked_cardinal[0]),
            "last_live_cardinal": str(last_live_cardinal[0]),
            "post_release_floor_z": post_release_floor_z[0],
            "post_release_until": float(post_release_until[0]),
            "release_open_until": float(release_open_until),
            "holding": bool(grasp_primitive.holding),
            "sustain_grasp_force": bool(primitive_env.sustain_grasp_force),
            "grasp_lift": None
            if grasp_primitive._lift_position is None
            else np.asarray(grasp_primitive._lift_position, dtype=float).copy(),
            "grasp_close_width": float(grasp_primitive._close_width),
            "grasp_rotation": None
            if grasp_primitive._rotation_wxyz is None
            else np.asarray(grasp_primitive._rotation_wxyz, dtype=float).copy(),
            "last_tracking_mode": str(last_tracking_mode),
        }
        undo_history.append(snap)
        last_undo_sample_time = now
        _prune_undo_history(undo_history, now)

    def _apply_undo() -> None:
        nonlocal last_target, last_arm_command, gripper_desired_width, commanded_gripper_width
        nonlocal pose, stabilizer, pinch_trigger, release_gate, grasp_primitive
        nonlocal last_tracking_mode, release_open_until, last_grasp_phase
        now = time.monotonic()
        _prune_undo_history(undo_history, now)
        if not undo_history:
            print("UNDO: no history yet (need ~2s of motion first)", flush=True)
            return
        target_t = now - UNDO_HISTORY_S
        snap = min(undo_history, key=lambda item: abs(float(item["t"]) - target_t))
        scene = sim.get_scene()
        init_state = getattr(scene, "_init_state", None) if scene is not None else None
        try:
            sim.reset_backend_state(snap["backend"])
        except Exception as exc:
            print(f"UNDO failed: {exc}", flush=True)
            return
        # Genesis reset(state) replaces registered initial state; keep Z-reset intact.
        if scene is not None and init_state is not None:
            scene._init_state = init_state
        last_arm_command = np.asarray(snap["last_arm_command"], dtype=float).copy()
        last_target = _copy_hand_target(snap["last_target"])
        gripper_desired_width = float(snap["gripper_desired_width"])
        commanded_gripper_width = float(snap["commanded_gripper_width"])
        space_gripper_held[0] = bool(snap["space_gripper_held"])
        space_open_pulse[0] = False
        orientation_locked[0] = bool(snap["orientation_locked"])
        locked_cardinal[0] = str(snap["locked_cardinal"])
        last_live_cardinal[0] = str(snap["last_live_cardinal"])
        post_release_floor_z[0] = snap["post_release_floor_z"]
        # Rebase wall-clock deadlines so remaining windows stay valid after restore.
        snap_t = float(snap["t"])
        age = max(0.0, now - snap_t)

        def _rebase_deadline(deadline: float) -> float:
            d = float(deadline)
            if d <= 0.0:
                return 0.0
            remaining = d - snap_t
            if remaining <= 0.0:
                return 0.0
            return now + remaining

        post_release_until[0] = _rebase_deadline(snap["post_release_until"])
        release_open_until = _rebase_deadline(snap["release_open_until"])
        last_tracking_mode = str(snap["last_tracking_mode"])
        last_grasp_phase = None
        pose = RelativeFrankaPose(
            world_anchor=world_skeleton_origin.copy(),
            calibration=calibration,
            absolute=True,
        )
        stabilizer = StableFrankaTarget(max_step_m=TELEOP_MAX_STEP_M)
        pinch_trigger = PinchTrigger()
        release_gate = HoldingReleaseGate()
        grasp_primitive = GraspPrimitive(
            controlled_link_to_tcp_m=controlled_link_to_tcp_offset_m(ee_link)
        )
        if last_target is None:
            last_target = _target_from_current_ee(franka, ee_link, commanded_gripper_width)
        if last_target is not None:
            stabilizer.seed(last_target)
        if snap["holding"]:
            lift = snap["grasp_lift"]
            if lift is not None:
                grasp_primitive._lift_position = np.asarray(lift, dtype=float).copy()
            grasp_primitive._close_width = float(snap["grasp_close_width"])
            rot = snap["grasp_rotation"]
            grasp_primitive._rotation_wxyz = (
                None if rot is None else np.asarray(rot, dtype=float).copy()
            )
            grasp_primitive.holding = True
            primitive_env.sustain_grasp_force = bool(snap["sustain_grasp_force"])
        else:
            grasp_primitive.holding = False
            primitive_env.sustain_grasp_force = False
            robot_adapter.release_grasp_force()
        # Drop newer samples so the next undo goes further back from this restore point.
        while undo_history and float(undo_history[-1]["t"]) > float(snap["t"]) + 1e-6:
            undo_history.pop()
        print(
            f"UNDO: restored ~{age:.2f}s ago "
            f"(buffer {len(undo_history)} samples, history {UNDO_HISTORY_S:.0f}s)",
            flush=True,
        )

    print(f"Franka Genesis receiver: UDP {port}; source must be realsense-depth; synthetic={synthetic}", flush=True)
    print("Skeleton at Franka body; arm reaches forward from the base; teleop IK follows your right palm", flush=True)
    print(f"GESTURE_GRASP={'ON' if gesture_grasp else 'OFF'}  (start with --gesture-grasp, or press 1)", flush=True)
    if workspace_cameras is not None:
        print(
            "Workspace cameras record only (no preview windows): "
            f"top + gripper at {WORKSPACE_CAMERA_RES[0]}x{WORKSPACE_CAMERA_RES[1]}",
            flush=True,
        )
    libero_checker = None
    # Paper trials end on first BDDL success (no auto-reset into a new attempt).
    libero_auto_reset = bool(auto_reset_on_success) and paper_trial is None
    libero_check_enabled = scene_yaml is not None and (
        libero_auto_reset or paper_trial is not None
    )
    libero_success_cooldown_until = 0.0
    libero_last_check_mono = 0.0
    libero_check_error_logged = False
    if libero_check_enabled:
        resolved_yaml = Path(scene_yaml)
        if not resolved_yaml.is_absolute():
            resolved_yaml = PROJECT_ROOT / resolved_yaml
        try:
            from unisis.synthesis.utils.libero_goal_checker import LiberoGoalChecker

            libero_checker = LiberoGoalChecker.from_scene_yaml(resolved_yaml)
            if paper_demo_buffer is not None:
                mode = "record 30 successes, reset after each"
            elif paper_trial is not None:
                mode = "paper-trial (stop on success)"
            else:
                mode = "auto-reset on success"
            print(
                f"[libero] goal checker ON: {libero_checker.problem.language} "
                f"| goal={libero_checker.problem.goal} | {mode}",
                flush=True,
            )
        except Exception as exc:
            print(f"[libero] goal checker unavailable: {exc}", flush=True)
            libero_checker = None
    demo_target = 30 if paper_demo_buffer is not None else 0
    demo_saved = 0
    if paper_demo_buffer is not None:
        demo_saved = int(paper_demo_buffer.saved_count())
        print(
            f"[paper-exp3] resume {demo_saved}/{demo_target} already on disk",
            flush=True,
        )
    try:
        if paper_trial is not None:
            paper_trial.arm_timer()
        while max_steps <= 0 or step < max_steps:
            if paper_demo_buffer is not None and demo_saved >= demo_target:
                if paper_trial is not None:
                    paper_trial.mark_success()
                print(f"[paper-exp3] already {demo_saved}/{demo_target}, stop", flush=True)
                break
            if paper_trial is not None and paper_trial.timed_out():
                prefix = getattr(paper_trial, "log_prefix", "paper-exp")
                if paper_demo_buffer is not None and demo_saved < demo_target:
                    paper_demo_buffer.discard()
                    paper_trial.restart_timer(reason="attempt timeout")
                    reset_requested[0] = True
                    print(
                        f"[{prefix}] attempt timeout — discard and reset "
                        f"({demo_saved}/{demo_target})",
                        flush=True,
                    )
                else:
                    paper_trial.mark_timeout_fail()
                    if paper_demo_buffer is not None:
                        paper_demo_buffer.discard()
                    print(
                        f"[{prefix}] TIMEOUT after {paper_trial.elapsed_s:.1f}s — trial fail",
                        flush=True,
                    )
                    break
            if undo_requested[0]:
                undo_requested[0] = False
                if enable_recovery:
                    _apply_undo()
                else:
                    print("[ablation] undo ignored (recovery OFF)", flush=True)
            if reset_requested[0]:
                reset_physics_scene(sim, franka, motor_indices, joint_inits)
                primitive_env.sustain_grasp_force = False
                robot_adapter.release_grasp_force()
                robot_adapter.configure_robot()
                pose = RelativeFrankaPose(world_anchor=world_skeleton_origin.copy(), calibration=calibration, absolute=True)
                stabilizer = StableFrankaTarget(max_step_m=_stab_max_step)
                pinch_trigger = PinchTrigger()
                release_gate = HoldingReleaseGate()
                grasp_primitive = GraspPrimitive(
                    controlled_link_to_tcp_m=controlled_link_to_tcp_offset_m(ee_link)
                )
                last_target = None
                last_grasp_phase = None
                last_tracking_mode = "shoulder"
                last_arm_command = np.asarray(READY_ARM, dtype=float)
                gripper_desired_width = 0.080
                commanded_gripper_width = 0.080
                space_gripper_held[0] = False
                space_open_pulse[0] = False
                vertical_only_held[0] = False
                vertical_only_xy[0] = None
                orientation_locked[0] = False
                locked_cardinal[0] = "down"
                last_live_cardinal[0] = "down"
                wrist_roll.release()
                last_lock_seq[0] = -1
                post_release_floor_z[0] = None
                post_release_until[0] = 0.0
                reset_requested[0] = False
                grasp_requested[0] = False
                release_requested[0] = False
                release_open_until = 0.0
                undo_history.clear()
                last_undo_sample_time = 0.0
                if paper_demo_buffer is not None:
                    paper_demo_buffer.discard()
                if paper_trial is not None:
                    paper_trial.restart_timer(reason="Z reset")
                print("SCENE_RESET: objects restored; ORIENT UNLOCKED; FR3 ready pose held", flush=True)
            packet: dict[str, Any] | None = _synthetic_packet(step, hand, pinch=synthetic_grasp) if synthetic else None
            if receiver is not None:
                try:
                    while True:
                        raw, _ = receiver.recvfrom(65535)
                        packet = json.loads(raw)
                except BlockingIOError:
                    pass
                except (UnicodeDecodeError, json.JSONDecodeError):
                    packet = None
            if packet is not None:
                now = time.monotonic()
                if skeleton is not None and now - last_skeleton_time >= SKELETON_DRAW_PERIOD_S:
                    skeleton.draw(packet)
                    last_skeleton_time = now
                control = packet.get("control", {}) if isinstance(packet.get("control"), dict) else {}
                live_cardinal = _packet_cardinal(control, hand)
                if live_cardinal is not None:
                    last_live_cardinal[0] = live_cardinal
                try:
                    lock_seq = int(control.get("orientation_lock_seq", last_lock_seq[0]))
                except (TypeError, ValueError):
                    lock_seq = last_lock_seq[0]
                if last_lock_seq[0] < 0:
                    last_lock_seq[0] = lock_seq
                elif lock_seq != last_lock_seq[0]:
                    last_lock_seq[0] = lock_seq
                    _toggle_orientation_lock()
                patched_control = dict(control)
                patched_control["orientation_locked"] = bool(orientation_locked[0])
                if orientation_locked[0]:
                    patched_control["finger_cardinal"] = {hand: locked_cardinal[0]}
                packet = dict(packet)
                packet["control"] = patched_control
                control = patched_control
                tracking_mode = str(control.get("tracking_mode", "shoulder"))
                if tracking_mode != last_tracking_mode:
                    # Palm mode locks first sight in front of the pedestal, not behind the base.
                    anchor = world_palm_lock_origin if tracking_mode == "palm" else world_skeleton_origin
                    pose = RelativeFrankaPose(
                        world_anchor=anchor.copy(),
                        calibration=calibration,
                        absolute=tracking_mode != "palm",
                    )
                    stabilizer = StableFrankaTarget()
                    if skeleton is not None:
                        skeleton.reset_palm_reference()
                    last_tracking_mode = tracking_mode
                    print(f"TRACKING_MODE={tracking_mode} anchor={np.round(anchor, 3).tolist()}", flush=True)
                packet_dt = (now - last_packet_time) if last_packet_time > 0.0 else None
                last_packet_time = now
                raw_target = packet_to_target(
                    packet,
                    hand,
                    calibration=calibration,
                    roll_tracker=wrist_roll,
                    dt=packet_dt,
                )
                packet_space = bool(control.get("space_gripper"))
                if space_gripper_held[0] or packet_space:
                    gripper_desired_width = 0.0
                elif (
                    raw_target is not None
                    and not grasp_primitive.holding
                    and not grasp_primitive.active
                    and time.monotonic() >= release_open_until
                ):
                    gripper_desired_width = float(raw_target.gripper_width)
                relative_target = pose.update(raw_target)
                vertical_offset_m = float(control.get("vertical_offset_m", 0.0))
                relative_target = apply_franka_vertical_offset(relative_target, vertical_offset_m, calibration)
                palm_image_y = control.get("palm_image_y")
                if isinstance(palm_image_y, dict):
                    palm_image_y = palm_image_y.get(hand)
                    if palm_image_y is None and len(control.get("palm_image_y") or {}) == 1:
                        palm_image_y = next(iter(control["palm_image_y"].values()))
                try:
                    palm_image_y = float(palm_image_y)
                except (TypeError, ValueError):
                    palm_image_y = None
                relative_target = apply_palm_image_height(relative_target, palm_image_y, calibration)
                palm_image_x = control.get("palm_image_x")
                if isinstance(palm_image_x, dict):
                    palm_image_x = palm_image_x.get(hand)
                    if palm_image_x is None and len(control.get("palm_image_x") or {}) == 1:
                        palm_image_x = next(iter(control["palm_image_x"].values()))
                try:
                    palm_image_x = float(palm_image_x)
                except (TypeError, ValueError):
                    palm_image_x = None
                relative_target = apply_palm_image_lateral(relative_target, palm_image_x, calibration)
                palm_depth_m = control.get("palm_depth_m")
                if isinstance(palm_depth_m, dict):
                    palm_depth_m = palm_depth_m.get(hand)
                    if palm_depth_m is None and len(control.get("palm_depth_m") or {}) == 1:
                        palm_depth_m = next(iter(control["palm_depth_m"].values()))
                try:
                    palm_depth_m = float(palm_depth_m)
                except (TypeError, ValueError):
                    palm_depth_m = None
                try:
                    reach_scale = float(control.get("reach_scale", 1.0))
                except (TypeError, ValueError):
                    reach_scale = 1.0
                relative_target = apply_palm_depth_forward(
                    relative_target, palm_depth_m, calibration, reach_scale=reach_scale
                )
                # First lock: seed from the current EE so teleop blends in instead of
                # slamming from ready pose to the absolute palm map in one IK step.
                if relative_target is not None and stabilizer._target is None:
                    seed = _target_from_current_ee(franka, ee_link, commanded_gripper_width)
                    if seed is not None:
                        stabilizer.seed(seed)
                raw_teleop_target = (
                    controlled_link_target(relative_target, ee_link)
                    if relative_target is not None
                    else None
                )
                if enable_adaptive:
                    target = stabilizer.update(raw_teleop_target)
                else:
                    target = raw_teleop_target
                    if target is not None:
                        stabilizer.seed(target)
                if (
                    target is not None
                    and post_release_floor_z[0] is not None
                    and time.monotonic() < post_release_until[0]
                    and float(target.position[2]) < float(post_release_floor_z[0])
                ):
                    held = np.asarray(target.position, dtype=float).copy()
                    held[2] = float(post_release_floor_z[0])
                    target = FrankaHandTarget(
                        held,
                        np.asarray(target.rotation_wxyz, dtype=float).copy(),
                        target.gripper_width,
                        target.elbow_preference,
                    )
                    stabilizer.seed(target)
                elif post_release_floor_z[0] is not None and time.monotonic() >= post_release_until[0]:
                    post_release_floor_z[0] = None
                if target is not None:
                    target = _pin_target_xy(target)
                    if vertical_only_held[0]:
                        stabilizer.seed(target)
                    # While keyboard EE keys are held, keep the keyboard target
                    # (hand packets must not yank the arm back mid-nudge).
                    if not newton_ee_driving[0]:
                        last_target = target
                    points = np.asarray(packet.get("hands", {}).get(hand), dtype=float)
                    if debug_gesture and time.monotonic() - last_gesture_debug_time >= 0.5:
                        print(
                            f"GESTURE_DEBUG hand={hand} pinch_ratio={pinch_ratio(points)} "
                            f"closed_frames={pinch_trigger._closed_frames} latched={pinch_trigger._latched} "
                            f"release_armed={release_gate.armed}",
                            flush=True,
                        )
                        last_gesture_debug_time = time.monotonic()
                    pinch_closed = pinch_trigger.update(points)
                    pinch_trigger.consume_open_event()
                    if gesture_grasp_enabled[0]:
                        if grasp_primitive.holding and release_gate.update(points):
                            release_requested[0] = True
                            print(f"GESTURE_RELEASE_REQUEST hand={hand} pinch_ratio={pinch_ratio(points):.3f}", flush=True)
                        if can_start_grasp(grasp_primitive) and pinch_closed:
                            grasp_requested[0] = True
                            print(f"GESTURE_GRASP_REQUEST hand={hand} pinch_ratio={pinch_ratio(points):.3f}", flush=True)
            if newton_viewer is not None:
                try:
                    space_down = bool(newton_viewer.is_key_down("space"))
                except Exception:
                    space_down = False
                if space_down and not space_gripper_held[0]:
                    _space_close()
                elif (not space_down) and space_gripper_held[0]:
                    _space_open()
                try:
                    z_down = bool(newton_viewer.is_key_down("z"))
                except Exception:
                    z_down = False
                if z_down and not newton_z_held[0]:
                    reset_requested[0] = True
                newton_z_held[0] = z_down
                try:
                    x_down = bool(newton_viewer.is_key_down("x"))
                except Exception:
                    x_down = False
                if x_down and not newton_x_held[0]:
                    _toggle_orientation_lock()
                newton_x_held[0] = x_down
                try:
                    v_down = bool(newton_viewer.is_key_down("v"))
                except Exception:
                    v_down = False
                if v_down and not newton_v_held[0]:
                    _vertical_only_press()
                elif (not v_down) and newton_v_held[0]:
                    _vertical_only_release()
                newton_v_held[0] = v_down
                # Continuous EE drive: I/K ±Y, J/L ±X, U/O ±Z (not WASD — camera).
                step = float(KEYBOARD_EE_SPEED_M_S) * float(SIM_DT)
                delta = np.zeros(3, dtype=float)
                try:
                    if newton_viewer.is_key_down("l"):
                        delta[0] += step
                    if newton_viewer.is_key_down("j"):
                        delta[0] -= step
                    if newton_viewer.is_key_down("i"):
                        delta[1] += step
                    if newton_viewer.is_key_down("k"):
                        delta[1] -= step
                    if newton_viewer.is_key_down("u"):
                        delta[2] += step
                    if newton_viewer.is_key_down("o"):
                        delta[2] -= step
                except Exception:
                    delta[:] = 0.0
                driving = float(np.linalg.norm(delta)) > 1e-12
                if driving and not newton_ee_driving[0]:
                    print(
                        "KEYBOARD_EE ON: I/K±Y J/L±X U/O±Z "
                        "(hand pose paused until keys release)",
                        flush=True,
                    )
                if not driving and newton_ee_driving[0]:
                    print("KEYBOARD_EE OFF: hand pose resumes", flush=True)
                newton_ee_driving[0] = driving
                if driving:
                    _apply_keyboard_ee_delta(delta)
            if mujoco_viewer is not None:
                # Sticky key_down toggles per callback (incl. key-repeat) — debounce SPACE.
                try:
                    space_edge = bool(mujoco_viewer.is_key_down("space"))
                except Exception:
                    space_edge = False
                if space_edge:
                    try:
                        mujoco_viewer.key_down["space"] = False
                    except Exception:
                        pass
                    now_space = time.monotonic()
                    if now_space - float(mujoco_space_latched[0] or 0.0) >= 0.28:
                        mujoco_space_latched[0] = now_space
                        if space_gripper_held[0]:
                            _space_open()
                        else:
                            _space_close()
                try:
                    z_down = bool(mujoco_viewer.is_key_down("z"))
                except Exception:
                    z_down = False
                if z_down and not mujoco_z_held[0]:
                    reset_requested[0] = True
                    try:
                        mujoco_viewer.key_down["z"] = False
                    except Exception:
                        pass
                mujoco_z_held[0] = z_down
                try:
                    x_down = bool(mujoco_viewer.is_key_down("x"))
                except Exception:
                    x_down = False
                if x_down and not mujoco_x_held[0]:
                    _toggle_orientation_lock()
                    try:
                        mujoco_viewer.key_down["x"] = False
                    except Exception:
                        pass
                mujoco_x_held[0] = x_down
                try:
                    v_down = bool(mujoco_viewer.is_key_down("v"))
                except Exception:
                    v_down = False
                if v_down and not mujoco_v_held[0]:
                    if vertical_only_held[0]:
                        _vertical_only_release()
                    else:
                        _vertical_only_press()
                    try:
                        mujoco_viewer.key_down["v"] = False
                    except Exception:
                        pass
                mujoco_v_held[0] = v_down
            if space_gripper_held[0]:
                gripper_desired_width = 0.0
            elif space_open_pulse[0]:
                gripper_desired_width = 0.080
                space_open_pulse[0] = False
            elif (
                _backend in ("newton", "mujoco")
                and float(commanded_gripper_width) <= 0.018
                and float(gripper_desired_width) < 0.050
            ):
                # Once pinched shut, ignore small hand-openness jitter so the
                # fingers do not creep open mid-lift (looks like "slipping").
                gripper_desired_width = 0.0
            if release_requested[0]:
                cancel_grasp_control(grasp_primitive, primitive_env, robot_adapter)
                release_gate.reset()
                release_requested[0] = False
                grasp_requested[0] = False
                release_open_until = time.monotonic() + 0.75
                _arm_post_release_protect()
                print("GRASP_CANCELLED_AND_RELEASED: gripper opening; atomic grasp ownership cleared", flush=True)
            if grasp_requested[0] and not can_start_grasp(grasp_primitive):
                grasp_requested[0] = False
                print("GRASP_REQUEST_IGNORED: atomic action/held object owns control", flush=True)
            if grasp_requested[0] and last_target is not None and can_start_grasp(grasp_primitive):
                grasp_requested[0] = False
                release_open_until = 0.0
                ee_position, current_quat = _entity_link_pose(franka, ee_link)
                physical_tcp_position, _ = controlled_link_tcp_pose(ee_position, current_quat, ee_link)
                candidates = _graspable_positions(cubes)
                distances = {item.identifier: round(float(np.linalg.norm(item.position - physical_tcp_position)), 3) for item in candidates}
                selected = select_nearest_graspable(physical_tcp_position, candidates, max_distance=GRASP_SELECTION_RADIUS_M)
                if selected is not None:
                    cube_index = int(selected.identifier.rsplit("-", 1)[1])
                    cube = cubes[cube_index]
                    cube_pos, cube_quat = _entity_pos_quat(cube)
                    plan = plan_bbox_grasp(
                        identifier=selected.identifier,
                        mesh=cube.get_trimesh(prefer_visual=True),
                        object_position=cube_pos,
                        object_quaternion_wxyz=cube_quat,
                        current_link_quaternion_wxyz=current_quat,
                        controlled_link_to_grasp_center_m=controlled_link_to_tcp_offset_m(ee_link),
                        controlled_link_to_grasp_rotation_wxyz=(
                            FR3_LINK7_TO_TOOL_QUAT_WXYZ
                            if ee_link == "fr3_link7" else np.array([1.0, 0.0, 0.0, 0.0])
                        ),
                    )
                    if plan is None:
                        print(f"GRASP_REJECTED: {selected.identifier} has no valid bbox grasp", flush=True)
                    else:
                        print(
                            f"GRASP_TRIGGER: {selected.identifier} @ {np.round(selected.position, 3).tolist()} "
                            f"bbox_width={plan.open_width:.3f} quat={np.round(plan.rotation_wxyz, 3).tolist()} distances_m={distances}",
                            flush=True,
                        )
                        try:
                            result = execute_unisis_grasp_plan(primitive_env, plan)
                        except Exception as exc:
                            primitive_env.sustain_grasp_force = False
                            robot_adapter.open_gripper()
                            print(f"UNISIS_PRIMITIVE_ABORT: {type(exc).__name__}: {exc}", flush=True)
                        else:
                            # Retain the completed lift pose and force-control
                            # ownership until an explicit post-grasp open cycle.
                            grasp_primitive.start_plan(plan)
                            grasp_primitive.phase = GraspPhase.IDLE
                            grasp_primitive.holding = True
                            release_gate.reset()
                            pose, stabilizer, last_target, pinch_trigger = post_grasp_tracking_state(
                                plan,
                                last_target,
                                calibration,
                                pinch_trigger,
                            )
                            object_after = _entity_pos_quat(cube)[0]
                            lift_delta = float(object_after[2] - selected.position[2])
                            print(
                                f"UNISIS_PRIMITIVE_COMPLETE: stable_hold {result} "
                                f"object_z={object_after[2]:.3f} lift_delta={lift_delta:+.3f}",
                                flush=True,
                            )
                else:
                    print(f"GRASP_REJECTED: no reachable graspable object; distances_m={distances}", flush=True)
            now = time.monotonic()
            if last_target is not None and now - last_policy_time >= POLICY_PERIOD_S:
                ee_position = _entity_link_pose(franka, ee_link)[0]
                current, current_fingers = split_control(np.asarray(franka.get_dof_positions(motor_indices), dtype=float), motor_indices)
                current_width = float(sum(current_fingers)) if len(current_fingers) == 2 else last_target.gripper_width
                primitive_was_active = grasp_primitive.active
                primitive_command = grasp_primitive.command(now, ee_position)
                if primitive_was_active and primitive_command is None and grasp_primitive.last_abort_reason is not None:
                    print(f"GRASP_ABORT reason={grasp_primitive.last_abort_reason} tcp={np.round(ee_position, 3).tolist()}", flush=True)
                control_target = runtime_control_target(
                    last_target,
                    primitive=grasp_primitive,
                    primitive_command=primitive_command,
                    current_position=ee_position,
                    current_gripper_width=current_width,
                    force_open=time.monotonic() < release_open_until,
                )
                if primitive_command is not None and primitive_command.phase.value != last_grasp_phase:
                    print(f"GRASP_PHASE {primitive_command.phase.value} target={np.round(primitive_command.position, 3).tolist()} gripper={primitive_command.gripper_width:.3f}", flush=True)
                    last_grasp_phase = primitive_command.phase.value
                elif primitive_command is None:
                    last_grasp_phase = None
                solutions = _ik_candidates(
                    franka,
                    ee_link,
                    control_target,
                    motor_indices,
                    np.asarray(current, dtype=float),
                    report_failures=primitive_command is not None,
                    position_only=False,
                )
                arm = select_continuous_solution(solutions, np.asarray(current, dtype=float), control_target.elbow_preference)
                last_arm_command = np.asarray(arm, dtype=float)
                _publish_franka_overlay(
                    overlay_sender,
                    franka,
                    ee_link,
                    commanded_gripper_width,
                    orientation_locked=orientation_locked[0],
                    orientation_cardinal=locked_cardinal[0] if orientation_locked[0] else last_live_cardinal[0],
                )
                last_policy_time = now
            if not grasp_primitive.holding:
                commanded_gripper_width = advance_gripper_width(
                    commanded_gripper_width,
                    gripper_desired_width,
                    SIM_DT,
                    response_tau_s=gripper_response_tau_s,
                    snap_closed=gripper_snap_closed,
                )
                finger = float(np.clip(commanded_gripper_width * 0.5, 0.0, 0.04))
                franka.control_joint_positions([finger, finger], joint_indices=motor_indices[-2:])
            else:
                finger = float(np.clip(commanded_gripper_width * 0.5, 0.0, 0.04))
            if last_arm_command is not None:
                if grasp_primitive.holding:
                    franka.control_joint_positions(last_arm_command.tolist(), joint_indices=motor_indices[:7])
                    robot_adapter.apply_grasp_force()
                else:
                    franka.control_joint_positions(last_arm_command.tolist(), joint_indices=motor_indices[:7])
            if now - last_status_time > 1.0:
                if last_target is not None:
                    print(
                        f"REAL DEPTH ACTIVE gripper={commanded_gripper_width:.3f} want={gripper_desired_width:.3f}",
                        flush=True,
                    )
                last_status_time = now
            sim.step()
            now = time.monotonic()
            if (
                libero_checker is not None
                and not reset_requested[0]
                and now >= libero_success_cooldown_until
                and now - libero_last_check_mono >= 0.25
            ):
                libero_last_check_mono = now
                try:
                    ok = bool(libero_checker.check(sim, draw_debug_regions=False))
                except Exception as exc:
                    ok = False
                    if not libero_check_error_logged:
                        libero_check_error_logged = True
                        print(f"[libero] check error: {exc}", flush=True)
                if ok:
                    if paper_demo_buffer is not None and paper_trial is not None:
                        saved = paper_demo_buffer.commit_success(run_id=str(paper_trial.run_id))
                        if saved is not None:
                            demo_saved += 1
                        print(
                            f"[libero] SUCCESS ({libero_checker.problem.language}) "
                            f"— {demo_saved}/{demo_target}",
                            flush=True,
                        )
                        if demo_saved >= demo_target:
                            paper_trial.mark_success()
                            break
                        libero_success_cooldown_until = time.monotonic() + 1.5
                        reset_requested[0] = True
                    elif paper_trial is not None:
                        paper_trial.mark_success()
                        print(
                            f"[libero] SUCCESS ({libero_checker.problem.language}) "
                            "— paper trial end",
                            flush=True,
                        )
                        break
                    if libero_auto_reset:
                        libero_success_cooldown_until = time.monotonic() + 1.5
                        reset_requested[0] = True
                        print(
                            f"[libero] SUCCESS ({libero_checker.problem.language}) "
                            "— auto reset to startup scene",
                            flush=True,
                        )
            if paper_trial is not None:
                qpos_now = None
                try:
                    raw_q = franka.get_dof_positions(motor_indices)
                    if hasattr(raw_q, "cpu"):
                        raw_q = raw_q.cpu().numpy()
                    qpos_now = np.asarray(raw_q, dtype=float).reshape(-1)
                except Exception:
                    qpos_now = None
                paper_trial.maybe_log(
                    robot_qpos=qpos_now,
                    object_entities=list(cubes),
                )
                if paper_demo_buffer is not None:
                    front = (
                        _capture_camera_rgb_silent(workspace_cameras.get("top"))
                        if workspace_cameras
                        else None
                    )
                    wrist = (
                        _capture_camera_rgb_silent(workspace_cameras.get("gripper"))
                        if workspace_cameras
                        else None
                    )
                    state_vec = None
                    action_vec = None
                    try:
                        dof = np.asarray(
                            franka.get_dof_positions(motor_indices), dtype=np.float32
                        ).reshape(-1)
                        if dof.size >= 9:
                            state_vec = dof[:9]
                    except Exception:
                        state_vec = qpos_now
                    if last_arm_command is not None:
                        arm = np.asarray(last_arm_command, dtype=np.float32).reshape(-1)
                        finger = float(np.clip(commanded_gripper_width * 0.5, 0.0, 0.04))
                        action_vec = np.concatenate([arm[:7], [finger, finger]])
                    paper_demo_buffer.maybe_add(
                        elapsed_s=paper_trial.elapsed_s,
                        state=state_vec,
                        action=action_vec,
                        front_rgb=front,
                        wrist_rgb=wrist,
                    )
            if _backend == "mujoco" and show_viewer:
                mj_viewer = getattr(scene, "_viewer", None) if scene is not None else None
                if mj_viewer is not None and hasattr(mj_viewer, "is_running") and not mj_viewer.is_running():
                    print("mujoco viewer closed; exiting", flush=True)
                    break
            if robot_visual_hide is not None:
                robot_visual_hide.collapse_poses_if_hidden()
            _capture_undo_snapshot(time.monotonic())
            if ee_probe_line is not None:
                link_position, link_quaternion = _entity_link_pose(franka, ee_link)
                tcp_position, tcp_quaternion = controlled_link_tcp_pose(
                    link_position,
                    link_quaternion,
                    ee_link,
                )
                # Carrying something: aim past it so the disc lands on the
                # surface being targeted for the place, not on the payload.
                ee_probe_line.set_hold_active(
                    grasp_primitive.holding or commanded_gripper_width <= 0.030
                )
                ee_probe_line.update(tcp_position, tcp_quaternion)
                if roll_ring is not None and time.monotonic() - last_roll_ring_time >= ROLL_RING_DRAW_PERIOD_S:
                    roll_ring.update(
                        tcp_position,
                        tcp_quaternion,
                        current_angle_rad=wrist_roll.angle_rad,
                        target_angle_rad=wrist_roll.target_angle_rad,
                        active=orientation_locked[0],
                    )
                    last_roll_ring_time = time.monotonic()
            step += 1
    finally:
        if paper_demo_buffer is not None:
            try:
                paper_demo_buffer.close()
            except Exception as exc:
                print(f"[paper-exp3] lerobot finalize failed: {exc}", flush=True)
        if paper_trial is not None:
            try:
                paper_trial.finalize()
            except Exception as exc:
                print(f"[paper-exp1] finalize failed: {exc}", flush=True)
        if receiver is not None:
            receiver.close()
        overlay_sender.close()
        sim.close_scene()


def main() -> None:
    parser = argparse.ArgumentParser(description="Measured RealSense RGB-D Franka teleoperation in Unisis/Genesis")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--hand", choices=("right",), default=DEFAULT_CONTROL_HAND)
    parser.add_argument("--synthetic", action="store_true", help="Use a built-in measured-format stream; never opens a camera")
    parser.add_argument("--synthetic-grasp", action="store_true", help="Close the synthetic thumb-index pinch to exercise the grasp primitive")
    parser.add_argument("--max-steps", type=int, default=0, help="Stop after N simulation steps (for smoke testing)")
    parser.add_argument("--no-viewer", action="store_true", help="Run Genesis headless")
    parser.add_argument("--debug-gesture", action="store_true", help="Print measured pinch ratio for live trigger diagnosis")
    parser.add_argument("--gesture-grasp", action="store_true", help="Enable pinch gesture auto-grasp/release (default off; press 1 to toggle)")
    args = parser.parse_args()
    run(
        args.port,
        args.hand,
        show_viewer=not args.no_viewer,
        synthetic=args.synthetic or args.synthetic_grasp,
        synthetic_grasp=args.synthetic_grasp,
        max_steps=args.max_steps,
        debug_gesture=args.debug_gesture,
        gesture_grasp=args.gesture_grasp or args.synthetic_grasp,
    )


if __name__ == "__main__":
    main()
