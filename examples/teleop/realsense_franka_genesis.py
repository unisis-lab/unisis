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
from unisis.utils.genesis_ee_probe_line import GenesisEEProbeLine
from unisis.utils.realsense_franka_retarget import (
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
    nudge_franka_target_planar,
    nudge_franka_target_vertical,
    camera_point_to_franka_world,
)
from unisis.utils.realsense_franka_stream import target_from_packet
from unisis.synthesis.utils.engines.grasp.geometry import (
    quat_to_rotmat_wxyz,
    rotmat_to_quat_wxyz,
)
from unisis.synthesis.utils import BaseEnvConfig, GenesisFrankaAdapter, close_gripper
from unisis.synthesis.utils.api.control import execute_joint_path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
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
# Extra cameras share the main viewer's OpenGL thread. Keep them rare so the
# Genesis window stays the priority (~2.5 draws/s total, one camera at a time).
WORKSPACE_CAMERA_PERIOD_S = 0.40
EE_APPROACH_PROBE_LENGTH_M = 3.0
SKELETON_DRAW_PERIOD_S = 1.0 / 12.0
FRANKA_COLUMN_XY = np.array([0.0, 0.0])
KEYBOARD_NUDGE_YAW_DEG = 4.0
KEYBOARD_NUDGE_Z_M = 0.025
WORKSPACE_CAMERA_WINDOW_SIZE = (280, 210)
WORKSPACE_CAMERA_ORDER = ("top", "rear", "gripper")
WORKSPACE_CAMERA_TITLES = {
    "top": "Franka TOP 160x120",
    "rear": "Franka REAR 160x120",
    "gripper": "Franka GRIPPER 160x120",
}


def _add_workspace_cameras(scene, *, gui: bool) -> dict[str, Any]:
    """Three cameras on the same scene. GUI=False: we draw small windows ourselves."""
    del gui
    common = dict(res=WORKSPACE_CAMERA_RES, GUI=False, near=0.02)
    return {
        "top": scene.add_camera(
            pos=(0.45, 0.0, 1.40),
            lookat=(0.45, 0.0, 0.05),
            up=(1.0, 0.0, 0.0),
            fov=50,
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
            fov=70,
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
    # Genesis cameras look along local −Z; Ry(180°) aligns that with hand +Z.
    offset = np.eye(4)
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


_WORKSPACE_WINDOWS: set[str] = set()


def _show_workspace_frame(title: str, rgb: Any) -> None:
    import cv2

    frame = np.asarray(rgb)
    if hasattr(frame, "cpu"):
        frame = frame.cpu().numpy()
    if frame.dtype != np.uint8:
        peak = float(np.nanmax(frame)) if frame.size else 1.0
        frame = (np.clip(frame, 0.0, 1.0) * 255.0).astype(np.uint8) if peak <= 1.5 else frame.astype(np.uint8)
    if frame.ndim == 3 and frame.shape[-1] == 3:
        frame = np.flip(frame, axis=-1)
    if title not in _WORKSPACE_WINDOWS:
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(title, WORKSPACE_CAMERA_WINDOW_SIZE[0], WORKSPACE_CAMERA_WINDOW_SIZE[1])
        _WORKSPACE_WINDOWS.add(title)
    cv2.imshow(title, frame)
    cv2.waitKey(1)


def _render_workspace_cameras(cameras: dict[str, Any] | None, *, name: str) -> bool:
    """Render one named camera into a small OpenCV window. False if viewer is gone."""
    if not cameras or name not in cameras:
        return True
    camera = cameras[name]
    if name == "gripper" and getattr(camera, "_attached_link", None) is not None:
        try:
            camera.move_to_attach()
        except Exception:
            return False
    try:
        result = camera.render(rgb=True)
    except Exception as exc:
        message = str(exc).lower()
        if "already closed" in message or "no current context" in message:
            return False
        raise
    rgb = result[0] if isinstance(result, (tuple, list)) else result
    if rgb is not None:
        _show_workspace_frame(WORKSPACE_CAMERA_TITLES[name], rgb)
    return True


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
            enable_unity_sync=False,
            dt=0.004,
            pd_control_hz=250.0,
            target_update_hz=50.0,
            cartesian_step_size=0.002,
            path_num_waypoints=70,
            joint_path_final_hold_ms=60.0,
            gripper_pre_force_steps=180,
            gripper_post_force_steps=120,
            gripper_sustain_closed_steps=220,
        )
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

    def draw(self, packet: dict[str, Any]) -> None:
        if self._scene is None:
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
                        self._add(self._scene.draw_debug_line(world[start], world[end], radius=0.006, color=color))
        hand = _packet_hand(packet, self._hand)
        if hand is not None:
            # Lock reference to palm centre so the drawn hand sits on the robot origin at first sight.
            if tracking_mode == "palm" and self._palm_reference is None:
                self._palm_reference = np.mean(hand[[0, 5, 9, 13, 17]], axis=0).copy()
            points = [self._to_world(hand[index], reach_scale, tracking_mode) for index in range(21)]
            for point in points:
                self._add(self._scene.draw_debug_sphere(point, radius=0.008, color=COLOR_HAND))
            for start, end in HAND_BONES:
                self._add(self._scene.draw_debug_line(points[start], points[end], radius=0.003, color=COLOR_HAND))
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
        num_waypoints=int(env.config.path_num_waypoints),
    )
    execute_joint_path(
        env,
        approach_path,
        final_hold_ms=float(env.config.joint_path_final_hold_ms),
        control_mode="position",
    )

    print("UNISIS_PRIMITIVE phase=cartesian_descend", flush=True)
    descent_path = adapter.cartesian_push_to_pose(
        target_pos=np.asarray(plan.grasp_position, dtype=float),
        target_quat=np.asarray(plan.rotation_wxyz, dtype=float),
        open_width=float(plan.open_width),
        step_size=float(env.config.cartesian_step_size),
    )
    execute_joint_path(
        env,
        descent_path,
        final_hold_ms=float(env.config.joint_path_final_hold_ms),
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
        step_size=float(env.config.cartesian_step_size),
    )
    execute_joint_path(
        env,
        lift_path,
        final_hold_ms=float(env.config.joint_path_final_hold_ms),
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
    if ee_link == "fr3_hand":
        return 0.1034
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


def make_simulation(simulator_factory=Unisis) -> Unisis:
    """Create an isolated Genesis simulation without the unrelated Unity service."""
    return simulator_factory(backend="genesis", service=None, device=Device.CPU)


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
        StableFrankaTarget(initial_target=seeded_target),
        seeded_target,
        pinch_trigger,
    )


def franka_joint_indices(entity, joint_names: tuple[str, ...]) -> list[int]:
    """Genesis controls accept indices local to the FR3 entity, never scene-global IDs."""
    backend = entity._backend_entity
    return [int(backend.get_joint(name).dofs_idx_local[0]) for name in joint_names]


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
    backend = getattr(entity, "_backend_entity", None)
    if backend is None or not hasattr(backend, "get_qpos"):
        return None
    raw = backend.get_qpos()
    if hasattr(raw, "cpu"):
        raw = raw.cpu().numpy()
    values = np.asarray(raw, dtype=float)
    return values[0].copy() if values.ndim > 1 else values.copy()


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
    arm_joint4_dof = motor_indices[3]
    if full_qpos is not None and len(full_qpos) > arm_joint4_dof:
        for offset in (-0.45, 0.0, 0.45):
            seed = full_qpos.copy()
            seed[arm_joint4_dof] = float(np.clip(target.elbow_preference + offset, -3.03, -0.16))
            seeds.append(seed)
    candidates: list[np.ndarray] = []
    seen: set[tuple[float, ...]] = set()
    failures: list[str] = []
    quat = None if position_only else target.rotation_wxyz.tolist()
    for seed in seeds:
        try:
            kwargs = {"init_qpos": seed} if seed is not None else {}
            result = entity.inverse_kinematics(target.position.tolist(), ee_link, quat, **kwargs)
            arm, _ = split_control(np.asarray(result[0], dtype=float), motor_indices)
            candidate = np.asarray(arm, dtype=float)
            key = tuple(np.round(candidate, 5))
            if len(candidate) == 7 and np.all(np.isfinite(candidate)) and key not in seen:
                seen.add(key)
                candidates.append(candidate)
        except Exception as exc:
            failures.append(str(exc))
            continue
    if report_failures and not candidates:
        print(f"GRASP_IK_HOLD target={np.round(target.position, 3).tolist()} errors={failures[:1]}", flush=True)
    return candidates or [np.asarray(current_arm, dtype=float)]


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
    return {"type": "box", "size": [0.74, 0.74, 0.05], "position": [0.47, 0.0, 0.15], "surface_color": [0.20, 0.25, 0.32], "collision": True, "fixed": True}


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


def _graspable_positions(objects: list[Any]) -> list[GraspableObject]:
    found: list[GraspableObject] = []
    for index, entity in enumerate(objects):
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
    """Send measured Genesis link/TCP state back to the native RGB viewer."""
    links: dict[str, list[float]] = {}
    for name in FRANKA_OVERLAY_LINKS:
        try:
            link = franka.get_link(name)
            if link is not None:
                links[name] = _vector3(link.get_pos()).tolist()
        except Exception:
            continue
    try:
        controlled_link = franka.get_link(ee_link)
        link_position = _vector3(controlled_link.get_pos())
        link_quaternion = _vector4(controlled_link.get_quat())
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
    franka = sim.add_entity({"type": "urdf", "file": str(FRANKA_URDF), "position": [0.0, 0.0, 0.0], "rotation": [1.0, 0.0, 0.0, 0.0], "use_fixed_base": True})
    return franka, graspable, joint_inits


def _target_from_current_ee(franka: Any, ee_link: str, gripper_width: float) -> FrankaHandTarget | None:
    try:
        link = franka.get_link(ee_link)
    except Exception:
        return None
    return FrankaHandTarget(
        _vector3(link.get_pos()),
        _vector4(link.get_quat()),
        float(gripper_width),
        -1.6,
    )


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
    franka_column_xy: np.ndarray | None = None,
    franka_base_z: float = 0.0,
) -> None:
    world_skeleton_origin = np.asarray(skeleton_origin if skeleton_origin is not None else SKELETON_ORIGIN, dtype=float)
    world_palm_lock_origin = np.asarray(palm_lock_origin if palm_lock_origin is not None else PALM_LOCK_ORIGIN, dtype=float)
    column_xy = np.asarray(franka_column_xy if franka_column_xy is not None else FRANKA_COLUMN_XY, dtype=float)
    # TCP XYZ mapping and workspace clip are relative to this pedestal mount.
    base_z = float(franka_base_z)
    base_xy = column_xy[:2].copy()
    sim = make_simulation()
    sim.initialize()
    franka, cubes, joint_inits = add_scene_fn(sim)
    sim.create_scene(
        auto_build=False,
        camera=CameraConfig(camera_pos=camera_pos, camera_lookat=camera_lookat, camera_fov=45, max_FPS=60),
        sim_options=SimOptionsConfig(dt=0.004, gravity=(0.0, 0.0, -9.81)),
        rigid_options=RigidOptionsConfig(iterations=100, ls_iterations=100, noslip_iterations=5, enable_collision=True, enable_joint_limit=True),
        show_viewer=show_viewer,
        enable_unity_sync=False,
    )
    workspace_cameras = _add_workspace_cameras(sim.get_scene(), gui=show_viewer) if show_viewer else None
    if workspace_cameras is not None:
        print(
            "Workspace cameras (same sim): "
            f"{WORKSPACE_CAMERA_TITLES['top']}, {WORKSPACE_CAMERA_TITLES['rear']}, {WORKSPACE_CAMERA_TITLES['gripper']}",
            flush=True,
        )
    sim.build_scene(sync_entity_pose=True)
    apply_libero_initial_joints(joint_inits)
    ee_link = franka.resolve_preferred_link_name(EE_CANDIDATES, "fr3_hand")
    if workspace_cameras is not None:
        camera_link_name, camera_link = _gripper_camera_link(franka, ee_link)
        _attach_gripper_camera(workspace_cameras["gripper"], camera_link, camera_link_name)
        print(f"Gripper camera on {camera_link_name}: between fingers, looking outward", flush=True)
    motor_indices = franka_joint_indices(franka, FRANKA_ARM_JOINTS + FRANKA_FINGER_JOINTS)
    if len(motor_indices) != 9:
        raise RuntimeError("FR3 arm/finger joints are unavailable in the bundled URDF")
    robot_adapter = GenesisFrankaAdapter(
        franka,
        ee_link_name=ee_link,
        fingers_dof=motor_indices[-2:],
        hand_to_grasp_center_local=(0.0, 0.0, controlled_link_to_tcp_offset_m(ee_link)),
        gripper_open_width=0.04,
        joint_names=FRANKA_ARM_JOINTS + FRANKA_FINGER_JOINTS,
        joint_kp=(4500, 4500, 3500, 3500, 2000, 2000, 2000, 1200, 1200),
        joint_kv=(450, 450, 350, 350, 200, 200, 200, 100, 100),
        force_lower=(-87, -87, -87, -87, -12, -12, -12, -100, -100),
        force_upper=(87, 87, 87, 87, 12, 12, 12, 100, 100),
        grasp_force=(-3.0, -3.0),
        default_qpos=READY_ARM.tolist() + [0.04, 0.04],
    )
    robot_adapter.configure_robot()

    receiver: socket.socket | None = None
    overlay_sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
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
    calibration = franka_teleop_calibration_for_mount(base_xy, base_z)
    # Locked orientation keeps one roll DOF; filter it as a scalar angle about
    # the frozen approach axis instead of rebuilding a frame per packet.
    wrist_roll = LockedWristRoll()
    last_packet_time = 0.0
    pose = RelativeFrankaPose(world_anchor=world_skeleton_origin.copy(), calibration=calibration, absolute=True)
    stabilizer = StableFrankaTarget()
    pinch_trigger = PinchTrigger()
    release_gate = HoldingReleaseGate()
    grasp_primitive = GraspPrimitive(
        controlled_link_to_tcp_m=controlled_link_to_tcp_offset_m(ee_link)
    )
    scene = sim.get_scene()
    skeleton = MeasuredSkeletonOverlay(
        scene,
        world_skeleton_origin,
        world_palm_lock_origin,
        calibration.camera_to_robot,
        hand,
    ) if show_viewer else None
    ee_probe_line = None
    if show_viewer and scene is not None:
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
    tracking_mode = "shoulder"
    last_tracking_mode = tracking_mode
    reset_requested = [False]
    grasp_requested = [False]
    release_requested = [False]
    gesture_grasp_enabled = [bool(gesture_grasp)]
    space_gripper_held = [False]
    space_open_pulse = [False]
    primitive_env.cancel_check = lambda: release_requested[0]
    release_open_until = 0.0

    def _toggle_gesture_grasp() -> None:
        gesture_grasp_enabled[0] = not gesture_grasp_enabled[0]
        print(f"GESTURE_GRASP={'ON' if gesture_grasp_enabled[0] else 'OFF'}  (1: toggle)", flush=True)

    def _space_close() -> None:
        space_gripper_held[0] = True
        space_open_pulse[0] = False

    def _space_open() -> None:
        space_gripper_held[0] = False
        space_open_pulse[0] = True

    def _toggle_orientation_lock() -> None:
        if orientation_locked[0]:
            orientation_locked[0] = False
            print("ORIENT UNLOCKED: overall direction follows the palm", flush=True)
            return
        orientation_locked[0] = True
        locked_cardinal[0] = last_live_cardinal[0]
        wrist_roll.release()
        print(f"ORIENT LOCKED: {locked_cardinal[0]} — wrist roll only (X to unlock)", flush=True)

    keyboard_yaw_step_rad = float(np.deg2rad(KEYBOARD_NUDGE_YAW_DEG))

    def _apply_keyboard_nudge(*, yaw_rad: float = 0.0, delta_z: float = 0.0) -> None:
        nonlocal last_target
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

    if show_viewer:
        scene = sim.get_scene()
        viewer = getattr(scene, "viewer", None) if scene is not None else None
        if viewer is not None and hasattr(viewer, "register_keybinds"):
            try:
                from genesis.vis.keybindings import Key, KeyAction, Keybind

                viewer.register_keybinds(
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
                )
                print(
                    "KEYBOARD: X=lock/unlock gripper direction, arrows=nudge EE, "
                    "SPACE hold=close / release=open, G=grasp, U=ungrasp, Z=reset, 1=toggle gesture-grasp",
                    flush=True,
                )
            except Exception as exc:
                print(f"RESET CONTROL unavailable: {exc}", flush=True)
    last_target: FrankaHandTarget | None = None
    last_policy_time = 0.0
    last_status_time = 0.0
    last_camera_time = 0.0
    last_skeleton_time = 0.0
    camera_cycle_index = 0
    last_gesture_debug_time = 0.0
    last_grasp_phase: str | None = None
    last_arm_command = np.asarray(READY_ARM, dtype=float)
    gripper_desired_width = 0.080
    commanded_gripper_width = 0.080
    step = 0
    print(f"Franka Genesis receiver: UDP {port}; source must be realsense-depth; synthetic={synthetic}", flush=True)
    print("Skeleton at Franka body; arm reaches forward from the base; teleop IK follows your right palm", flush=True)
    print(f"GESTURE_GRASP={'ON' if gesture_grasp else 'OFF'}  (start with --gesture-grasp, or press 1)", flush=True)
    if workspace_cameras is not None:
        print(
            f"Workspace cameras stay off the main-viewer hot path: "
            f"{WORKSPACE_CAMERA_RES[0]}x{WORKSPACE_CAMERA_RES[1]}, "
            f"one view every {WORKSPACE_CAMERA_PERIOD_S:.1f}s",
            flush=True,
        )
    try:
        while max_steps <= 0 or step < max_steps:
            if reset_requested[0]:
                reset_physics_scene(sim, franka, motor_indices, joint_inits)
                primitive_env.sustain_grasp_force = False
                robot_adapter.release_grasp_force()
                robot_adapter.configure_robot()
                pose = RelativeFrankaPose(world_anchor=world_skeleton_origin.copy(), calibration=calibration, absolute=True)
                stabilizer = StableFrankaTarget()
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
                orientation_locked[0] = False
                locked_cardinal[0] = "down"
                last_live_cardinal[0] = "down"
                wrist_roll.release()
                last_lock_seq[0] = -1
                reset_requested[0] = False
                grasp_requested[0] = False
                release_requested[0] = False
                release_open_until = 0.0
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
                relative_target = apply_palm_depth_forward(relative_target, palm_depth_m, calibration)
                target = stabilizer.update(
                    controlled_link_target(relative_target, ee_link)
                    if relative_target is not None else None
                )
                if target is not None:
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
            if space_gripper_held[0]:
                gripper_desired_width = 0.0
            elif space_open_pulse[0]:
                gripper_desired_width = 0.080
                space_open_pulse[0] = False
            if release_requested[0]:
                cancel_grasp_control(grasp_primitive, primitive_env, robot_adapter)
                release_gate.reset()
                release_requested[0] = False
                grasp_requested[0] = False
                release_open_until = time.monotonic() + 0.75
                print("GRASP_CANCELLED_AND_RELEASED: gripper opening; atomic grasp ownership cleared", flush=True)
            if grasp_requested[0] and not can_start_grasp(grasp_primitive):
                grasp_requested[0] = False
                print("GRASP_REQUEST_IGNORED: atomic action/held object owns control", flush=True)
            if grasp_requested[0] and last_target is not None and can_start_grasp(grasp_primitive):
                grasp_requested[0] = False
                release_open_until = 0.0
                controlled_link = franka.get_link(ee_link)
                ee_position = _vector3(controlled_link.get_pos())
                current_quat = _vector4(controlled_link.get_quat())
                physical_tcp_position, _ = controlled_link_tcp_pose(ee_position, current_quat, ee_link)
                candidates = _graspable_positions(cubes)
                distances = {item.identifier: round(float(np.linalg.norm(item.position - physical_tcp_position)), 3) for item in candidates}
                selected = select_nearest_graspable(physical_tcp_position, candidates, max_distance=GRASP_SELECTION_RADIUS_M)
                if selected is not None:
                    cube_index = int(selected.identifier.rsplit("-", 1)[1])
                    cube = cubes[cube_index]
                    plan = plan_bbox_grasp(
                        identifier=selected.identifier,
                        mesh=cube.get_trimesh(prefer_visual=True),
                        object_position=_vector3(cube.get_pos()),
                        object_quaternion_wxyz=_vector4(cube.get_quat()),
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
                            object_after = _vector3(cube.get_pos())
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
                ee_position = _vector3(franka.get_link(ee_link).get_pos())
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
                    response_tau_s=GRIPPER_RESPONSE_TAU_S,
                )
                finger = float(np.clip(commanded_gripper_width * 0.5, 0.0, 0.04))
                franka.control_joint_positions([finger, finger], joint_indices=motor_indices[-2:])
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
                else:
                    print("HOLD: waiting for measured RealSense hand", flush=True)
                last_status_time = now
            sim.step()
            if ee_probe_line is not None:
                controlled_link = franka.get_link(ee_link)
                link_position = _vector3(controlled_link.get_pos())
                link_quaternion = _vector4(controlled_link.get_quat())
                tcp_position, tcp_quaternion = controlled_link_tcp_pose(
                    link_position,
                    link_quaternion,
                    ee_link,
                )
                ee_probe_line.update(tcp_position, tcp_quaternion)
            now = time.monotonic()
            if workspace_cameras is not None and now - last_camera_time >= WORKSPACE_CAMERA_PERIOD_S:
                camera_name = WORKSPACE_CAMERA_ORDER[camera_cycle_index % len(WORKSPACE_CAMERA_ORDER)]
                if not _render_workspace_cameras(workspace_cameras, name=camera_name):
                    print("viewer closed; exiting", flush=True)
                    break
                camera_cycle_index += 1
                last_camera_time = now
            step += 1
    finally:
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
