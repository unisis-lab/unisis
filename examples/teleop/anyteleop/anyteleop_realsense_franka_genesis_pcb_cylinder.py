"""AnyTeleop-style RealSense baseline in Genesis (single cylinder or PCB).

This example deliberately contains only the direct visual baseline path:
RealSense RGB-D -> MediaPipe hand detector / dex-retargeting gripper ->
Franka end-effector IK and two finger targets.  It is **not** a full port of
the official AnyTeleop ``show_realtime_retargeting`` app; it reuses the
detector math + Panda vector retargeter, then drives Genesis.  An OpenCV
window ``anyteleop_realsense`` shows RGB + depth + hand overlay so you can
see whether tracking is live.

Default task: pick and release six separated cylinders on a tabletop. Arm targets
use the same image/depth workspace calibration as the working Unisis interface
and absolute hand orientation; no phase constraints, grasp assistance,
quality agent, rollback or curriculum are used. The arm adapter is Genesis IK,
not the paper's CuRobo module. The upstream Panda vector optimizer is unchanged.

Same Unisis ``.venv`` as the other PCB teleop examples.  This process opens
the RealSense itself, so stop ``run_native_demo.sh`` first.

On this Mac the D435 only enumerates under sudo (same as
``run_native_demo.sh``).  Do not use plain ``uv run`` — use the wrapper:

    bash examples/teleop/anyteleop/run_anyteleop_realsense_franka_genesis_pcb_cylinder.sh

Use ``--scene pcb`` to retain the existing PCB scene. In the RGB preview,
``R`` refreshes input calibration and ``Q`` exits. In Genesis, ``S`` toggles recording
and ``Z`` restores this launch's initial robot and object states.
Image X/Y set lateral/height positions; measured depth sets forward reach.
Wrist orientation follows the PnP estimation described in AnyTeleop IV-A,
with fixed camera/world and hand/tool coordinate adapters.

Optional one-time passwordless sudo (mirrors ego ``install_native_demo_nopasswd.sh``):

    bash examples/teleop/anyteleop/install_anyteleop_realsense_nopasswd.sh
"""

from __future__ import annotations

import argparse
import io
import json
import os
import queue
import sys
import tempfile
import threading
import time
import zipfile
from dataclasses import replace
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
from unisis.synthesis.utils.engines.grasp.geometry import (
    quat_to_rotmat_wxyz,
    rotmat_to_quat_wxyz,
)
from unisis.teleop.retarget.franka import (
    FrankaHandTarget,
    apply_palm_depth_forward,
    apply_palm_image_height,
    apply_palm_image_lateral,
    franka_teleop_calibration_for_mount,
)

_REALSENSE_DIR = Path(__file__).resolve().parent.parent / "realsense"
if str(_REALSENSE_DIR) not in sys.path:
    sys.path.insert(0, str(_REALSENSE_DIR))

from realsense_franka_pcb_cylinder import (
    CAMERA_LOOKAT,
    CAMERA_POS,
    PANDA_ARM_JOINTS,
    PANDA_BASE_POS,
    PANDA_BASE_ROT,
    PANDA_EE_CANDIDATES,
    PANDA_FINGER_JOINTS,
    add_pcb_cylinder_scene,
    resolve_panda_mjcf,
)

PROJECTS_ROOT = Path(__file__).resolve().parents[4]
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DEX_RETARGETING_DIR = (
    PROJECTS_ROOT / "Paper/24-ndgl-master/external/dex-retargeting"
)
DEFAULT_HAND_LANDMARKER_TASK = (
    PROJECT_ROOT / "assets" / "mediapipe" / "hand_landmarker.task"
)

# The PCB panda has a 90-degree yaw: its robot-forward direction is Genesis +Y.
PCB_PANDA_BASE_YAW_RAD = np.pi / 2.0
READY_ARM = np.array([0.0, -0.65, 0.0, -2.10, 0.0, 1.45, 0.60])
SIM_DT = 0.004
# Shared image/depth workspace by default. Explicit CLI gain scales input reach.
EE_MOTION_GAIN = 1.0
EE_POSITION_SCALE_ROBOT = np.ones(3)
# Static input calibration, not a reach guarantee for every wrist orientation.
DEFAULT_LATERAL_SPAN_M = 1.4
PREVIEW_STATUS_ROWS = 4
# Raw optical coordinates -> PCB world. Display-right (raw -X) -> world +X,
# toward-camera (raw -Z) -> world +Y, up (raw -Y) -> world +Z.
# This is a proper rotation; mirror correction belongs at the image boundary.
# It is an interface convention, not a measured camera extrinsic.
CAMERA_OPTICAL_TO_PCB_WORLD_ROTATION = np.array(
    [[-1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]], dtype=float
)

# Same MANO alignment as dex-retargeting's official SingleHandDetector.
_OPERATOR2MANO_RIGHT = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], dtype=float)


def camera_optical_delta_to_pcb_world(
    delta_camera_m: np.ndarray,
    *,
    scale_robot: np.ndarray | None = None,
    motion_gain: float | None = None,
) -> np.ndarray:
    """Map a RealSense optical-frame displacement into the PCB Genesis world.

    RealSense optical coordinates are ``+X right, +Y down, +Z away from the
    camera``. This bridge uses an operator-facing mapping: display-right / towards
    camera / up become Genesis +X / +Y / +Z. This is an interface convention,
    not a physical camera-extrinsic calibration or an AnyTeleop equation.
    """
    camera = np.asarray(delta_camera_m, dtype=float).reshape(3)
    upright_camera = np.array([camera[0], -camera[1], camera[2]])
    robot_delta = np.array(
        [-upright_camera[2], upright_camera[0], upright_camera[1]],
        dtype=float,
    )
    gains = (
        EE_POSITION_SCALE_ROBOT
        if scale_robot is None
        else np.asarray(scale_robot, dtype=float).reshape(3)
    )
    gain = float(EE_MOTION_GAIN if motion_gain is None else motion_gain)
    robot_delta = robot_delta * gains * gain
    cosine, sine = np.cos(PCB_PANDA_BASE_YAW_RAD), np.sin(PCB_PANDA_BASE_YAW_RAD)
    world_xy = np.array(
        [
            cosine * robot_delta[0] - sine * robot_delta[1],
            sine * robot_delta[0] + cosine * robot_delta[1],
        ]
    )
    return np.array([world_xy[0], world_xy[1], robot_delta[2]])


def optical_to_world_rotation_for_yaw(base_yaw_rad: float) -> np.ndarray:
    """PCB mount uses yaw=π/2; LIBERO official layouts use yaw=0."""
    delta = float(base_yaw_rad) - float(PCB_PANDA_BASE_YAW_RAD)
    c, s = np.cos(delta), np.sin(delta)
    rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    return rz @ CAMERA_OPTICAL_TO_PCB_WORLD_ROTATION


class WristPositionMap:
    """Share the working Unisis image/depth workspace, without phase assistance."""

    def __init__(
        self,
        wrist_reference,
        ee_reference,
        *,
        width: int,
        fx: float,
        ppx: float,
        lateral_span: float,
        lateral_center: float,
        height: int = 480,
        fy: float | None = None,
        ppy: float | None = None,
        motion_gain: float = 1.0,
        franka_base_xy: np.ndarray | list[float] | None = None,
        franka_base_z: float | None = None,
        base_yaw_rad: float = PCB_PANDA_BASE_YAW_RAD,
    ):
        self.wrist_reference = (
            np.asarray(wrist_reference, dtype=float).reshape(3).copy()
        )
        self.ee_reference = np.asarray(ee_reference, dtype=float).reshape(3).copy()
        depth = float(self.wrist_reference[2])
        if width < 2 or fx <= 0 or depth <= 0 or lateral_span <= 0:
            raise ValueError(
                "Lateral calibration requires positive depth, focal length and span"
            )
        self.width, self.height = width, height
        self.fx, self.fy = float(fx), float(fy if fy is not None else fx)
        self.ppx, self.ppy = float(ppx), float(ppy if ppy is not None else height / 2)
        self.lateral_center = float(lateral_center)
        self.motion_gain = float(motion_gain)
        base_xy = (
            np.asarray(franka_base_xy, dtype=float).reshape(2)
            if franka_base_xy is not None
            else np.array([lateral_center, float(PANDA_BASE_POS[1])], dtype=float)
        )
        base_z = float(PANDA_BASE_POS[2] if franka_base_z is None else franka_base_z)
        self.calibration = franka_teleop_calibration_for_mount(
            base_xy,
            base_z,
            float(base_yaw_rad),
        )
        # Numpy buffers stay mutable inside the frozen dataclass.
        self.calibration.workspace_low[1] = -lateral_span / 2
        self.calibration.workspace_high[1] = lateral_span / 2
        # Table-mount LIBERO: stock reach_z_low_rel≈0.02 leaves the TCP floating
        # above bowls/plates when the hand is at the RealSense image bottom.
        # Drop the floor so image-bottom can drive the EE closer to the tabletop.
        if base_z > 0.35:
            z_floor = -0.08
            ws_low = np.asarray(self.calibration.workspace_low, dtype=float).copy()
            ws_low[2] = min(float(ws_low[2]), float(z_floor))
            self.calibration = replace(
                self.calibration,
                reach_z_low_rel=float(z_floor),
                workspace_low=ws_low,
            )

    def target(self, wrist_camera, *, raw_pixel=None) -> np.ndarray:
        wrist = np.asarray(wrist_camera, dtype=float).reshape(3)
        if raw_pixel is None:
            raw_pixel = [
                self.ppx + self.fx * wrist[0] / wrist[2],
                self.ppy + self.fy * wrist[1] / wrist[2],
            ]
        # Original tracker image-X is the selfie/display convention. Only X
        # is reflected here; height/depth use the measured sensor coordinates.
        image_x = (
            0.5 + (1.0 - float(raw_pixel[0]) / self.width - 0.5) * self.motion_gain
        )
        image_y = 0.5 + (float(raw_pixel[1]) / self.height - 0.5) * self.motion_gain
        target = FrankaHandTarget(
            self.ee_reference.copy(), np.array([1.0, 0.0, 0.0, 0.0]), 0.08, -1.6
        )
        target = apply_palm_image_height(target, image_y, self.calibration)
        target = apply_palm_image_lateral(target, image_x, self.calibration)
        target = apply_palm_depth_forward(
            target,
            float(wrist[2]),
            self.calibration,
            reach_scale=self.motion_gain,
        )
        return target.position.copy()


def panda_gripper_qpos_to_genesis_fingers(panda_qpos: float) -> np.ndarray:
    """Convert the official one-DoF Panda gripper output to Genesis fingers."""
    finger = float(np.clip(panda_qpos, 0.0, 0.04))
    return np.array([finger, finger], dtype=float)


def display_pixel_to_raw_pixel(pixel_xy, width: int, height: int) -> tuple[int, int]:
    """Undo horizontal preview mirroring before sampling aligned sensor depth."""
    x, y = np.rint(np.asarray(pixel_xy, dtype=float)).astype(int)
    return int(np.clip(width - 1 - x, 0, width - 1)), int(np.clip(y, 0, height - 1))


def mirrored_wrist_frame_to_camera(rotation: np.ndarray) -> np.ndarray:
    """Restore physical wrist axes from a selfie-mirrored hand frame.

    The finger axis is a polar vector: undo only the image reflection.
    The fitted palm normal is axial: it additionally changes sign under
    reflection. Flipping the local normal keeps the whole frame in SO(3).
    """
    mirror = np.diag([-1.0, 1.0, 1.0])
    return (
        mirror
        @ np.asarray(rotation, dtype=float).reshape(3, 3)
        @ np.diag([1.0, -1.0, 1.0])
    )


def ee_quaternion_from_hand_frame(
    wrist_camera_rotation: np.ndarray,
    *,
    optical_to_world: np.ndarray | None = None,
) -> np.ndarray:
    """Match Panda +Z (finger extension) to human wrist->middle MCP direction.

    Upstream wrist +X points BACK from middle MCP to wrist, not along fingers.
    Panda +Y is finger opening; +X completes the right-handed tool frame.
    These two fixed rotations adapt coordinate conventions only. There is
    no palm-twist reversal or current-pose-dependent jaw-symmetry selection.
    """
    hand_to_tool = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    cam_world = (
        CAMERA_OPTICAL_TO_PCB_WORLD_ROTATION
        if optical_to_world is None
        else np.asarray(optical_to_world, dtype=float).reshape(3, 3)
    )
    tool = (
        cam_world
        @ np.asarray(wrist_camera_rotation, dtype=float).reshape(3, 3)
        @ hand_to_tool
    )
    return rotmat_to_quat_wxyz(tool)


def camera_registered_wrist_rotation(
    world_points,
    image_points,
    wrist_rotation,
    intrinsics,
    distortion=None,
    *,
    depth_m=None,
    wrist_depth=None,
) -> np.ndarray:
    """Estimate local-wrist -> optical-camera rotation with PnP (AnyTeleop IV-A).

    Convert the MediaPipe wrist-relative world points to the upstream local
    wrist frame, then solve their calibrated projection onto RAW image pixels.
    SQPNP is this reimplementation's solver choice: the paper does not publish
    its exact PnP settings. Depth still provides wrist translation separately.
    Legacy depth_m/wrist_depth arguments are accepted but have no effect;
    neither depth-based rigid registration nor an upstream-frame fallback is used.
    """
    import cv2

    _, _, fx, fy, cx, cy = np.asarray(intrinsics, dtype=float)
    camera = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    points = np.asarray(world_points, dtype=np.float64)
    pixels = np.ascontiguousarray(image_points, dtype=np.float64)
    wrist_frame = np.asarray(wrist_rotation, dtype=np.float64)
    coefficients = (
        np.zeros(5) if distortion is None else np.asarray(distortion, dtype=float)
    )
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or len(points) < 4
        or pixels.shape != (len(points), 2)
        or wrist_frame.shape != (3, 3)
    ):
        raise ValueError("PnP requires matching 3D hand points and 2D pixels")
    if (
        not all(
            np.isfinite(value).all()
            for value in (points, pixels, wrist_frame, camera, coefficients)
        )
        or fx <= 0
        or fy <= 0
    ):
        raise ValueError("PnP inputs must be finite with positive focal lengths")
    local_points = np.ascontiguousarray(points @ wrist_frame)
    try:
        success, rotation_vector, translation = cv2.solvePnP(
            local_points,
            pixels,
            camera,
            coefficients,
            flags=cv2.SOLVEPNP_SQPNP,
        )
    except cv2.error as exc:
        raise ValueError("Hand wrist PnP failed: opencv_error") from exc
    if not success:
        raise ValueError("Hand wrist PnP failed: no_solution")
    if not np.isfinite(rotation_vector).all() or not np.isfinite(translation).all():
        raise ValueError("Hand wrist PnP failed: nonfinite_solution")
    if translation[2, 0] <= 0:
        raise ValueError("Hand wrist PnP failed: behind_camera")
    return cv2.Rodrigues(rotation_vector)[0]


def ee_quaternion_from_wrist_rotation(
    wrist_current_rotation: np.ndarray,
    wrist_reference_rotation: np.ndarray,
    ee_reference_quaternion_wxyz: np.ndarray,
    *,
    camera_to_world_rotation: np.ndarray = CAMERA_OPTICAL_TO_PCB_WORLD_ROTATION,
) -> np.ndarray:
    """Map wrist-relative rotation; the calibration pose has zero rotation.

    This is the Genesis arm adapter, not the dex-retargeting hand optimizer.
    Use the same operator-facing orthogonal basis as translation, without
    an extra tool flip after capturing the actual robot reference pose.
    """
    current = np.asarray(wrist_current_rotation, dtype=float).reshape(3, 3)
    reference = np.asarray(wrist_reference_rotation, dtype=float).reshape(3, 3)
    camera_to_world = np.asarray(camera_to_world_rotation, dtype=float).reshape(3, 3)
    if not np.allclose(camera_to_world.T @ camera_to_world, np.eye(3), atol=1e-6):
        raise ValueError("camera_to_world_rotation must be an orthogonal basis")
    delta_camera = current @ reference.T
    delta_world = camera_to_world @ delta_camera @ camera_to_world.T
    ee_reference = quat_to_rotmat_wxyz(
        np.asarray(ee_reference_quaternion_wxyz, dtype=float).reshape(4)
    )
    return rotmat_to_quat_wxyz(delta_world @ ee_reference)


def physics_steps_due(
    remainder: float, elapsed: float, *, dt: float = SIM_DT, max_steps: int = 25
) -> tuple[int, float]:
    """Advance physics by elapsed time, not by camera-frame count.

    Drop excess debt after a long pause instead of freezing the UI to catch up.
    """
    total = min(max(float(remainder) + float(elapsed), 0.0), dt * max_steps)
    steps = min(int((total + 1e-12) / dt), max_steps)
    return steps, max(0.0, total - steps * dt)


def step_physics_batch(sim: Any, count: int) -> None:
    """Render once per batch, not once per 250 Hz physical substep.

    Genesis viewer.update() rate-limits each call. Updating on every substep
    makes a 25-step catch-up batch block hand tracking for about half a second.
    """
    for index in range(count):
        sim.step(update_visualizer=index == count - 1)


def _load_anyteleop_retargeter(dex_root: Path) -> Any:
    """Load the official Panda-gripper retargeter without changing its model."""
    source_dir = dex_root / "src"
    assets_dir = dex_root / "assets/robots/hands"
    if not (source_dir / "dex_retargeting").is_dir() or not assets_dir.is_dir():
        raise RuntimeError(
            f"dex-retargeting or its assets submodule is missing; expected {dex_root}."
        )
    if str(source_dir) not in sys.path:
        sys.path.insert(0, str(source_dir))

    from dex_retargeting.constants import (  # type: ignore[import-not-found]
        HandType,
        RetargetingType,
        RobotName,
        get_default_config_path,
    )
    from dex_retargeting.retargeting_config import (  # type: ignore[import-not-found]
        RetargetingConfig,
    )

    RetargetingConfig.set_default_urdf_dir(assets_dir)
    config_path = get_default_config_path(
        RobotName.panda, RetargetingType.vector, HandType.right
    )
    return RetargetingConfig.load_from_file(config_path).build()


class _AnyTeleopHandDetector:
    """AnyTeleop SingleHandDetector math on MediaPipe Tasks HandLandmarker.

    Upstream ``single_hand_detector.py`` needs the removed ``mediapipe.solutions`` /
    ``mediapipe.framework`` APIs.  This class keeps the same MANO alignment and
    return layout while using the Tasks API already in the Unisis uv env.
    """

    def __init__(
        self,
        *,
        model_path: Path,
        hand_type: str = "Right",
        min_detection_confidence: float = 0.8,
        min_tracking_confidence: float = 0.8,
        selfie: bool = False,
    ) -> None:
        from mediapipe.tasks.python.core import base_options as base_options_module
        from mediapipe.tasks.python.vision import (
            hand_landmarker as hand_landmarker_module,
        )
        from mediapipe.tasks.python.vision.core import vision_task_running_mode

        if not Path(model_path).is_file():
            raise RuntimeError(f"Hand landmarker model missing: {model_path}")
        options = hand_landmarker_module.HandLandmarkerOptions(
            base_options=base_options_module.BaseOptions(
                model_asset_path=str(model_path)
            ),
            running_mode=vision_task_running_mode.VisionTaskRunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_tracking_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = hand_landmarker_module.HandLandmarker.create_from_options(
            options
        )
        inverse = {"Right": "Left", "Left": "Right"}
        self.detected_hand_type = hand_type if selfie else inverse[hand_type]
        self.operator2mano = (
            _OPERATOR2MANO_RIGHT
            if hand_type == "Right"
            else np.array([[0, 0, -1], [1, 0, 0], [0, -1, 0]], dtype=float)
        )
        self._frame_ts_ms = 0

    @staticmethod
    def parse_keypoint_3d(landmarks: Any) -> np.ndarray:
        keypoint = np.empty([21, 3])
        for i, landmark in enumerate(landmarks):
            keypoint[i] = [landmark.x, landmark.y, landmark.z]
        return keypoint

    @staticmethod
    def parse_keypoint_2d(landmarks: Any, img_size: tuple[int, int]) -> np.ndarray:
        keypoint = np.empty([21, 2])
        for i, landmark in enumerate(landmarks):
            keypoint[i] = [landmark.x, landmark.y]
        return keypoint * np.array([img_size[1], img_size[0]])[None, :]

    @staticmethod
    def estimate_frame_from_hand_points(keypoint_3d_array: np.ndarray) -> np.ndarray:
        assert keypoint_3d_array.shape == (21, 3)
        points = keypoint_3d_array[[0, 5, 9], :]
        x_vector = points[0] - points[2]
        centered = points - np.mean(points, axis=0, keepdims=True)
        _u, _s, v = np.linalg.svd(centered)
        normal = v[2, :]
        x = x_vector - float(np.dot(x_vector, normal)) * normal
        x = x / max(float(np.linalg.norm(x)), 1e-9)
        z = np.cross(x, normal)
        if float(np.dot(z, points[1] - points[2])) < 0.0:
            z *= -1.0
            normal *= -1.0
        return np.stack([x, normal, z], axis=1)

    def detect(
        self, rgb: np.ndarray
    ) -> tuple[int, np.ndarray | None, Any, np.ndarray | None, str]:
        from mediapipe import ImageFormat
        from mediapipe.tasks.python.vision.core import image as mp_image_module

        self._frame_ts_ms = max(self._frame_ts_ms + 1, int(time.monotonic() * 1000))
        mp_image = mp_image_module.Image(
            image_format=ImageFormat.SRGB, data=np.ascontiguousarray(rgb)
        )
        result = self._landmarker.detect_for_video(mp_image, self._frame_ts_ms)
        if not result.hand_landmarks:
            return 0, None, None, None, "no_hand"
        labels = [
            handedness[0].category_name for handedness in (result.handedness or [])
        ]
        desired = -1
        for i, label in enumerate(labels):
            if label == self.detected_hand_type:
                desired = i
                break
        # Tasks API handedness is not always mirrored like solutions Hands;
        # if the preferred label misses but one hand is present, still use it.
        if desired < 0 and len(result.hand_landmarks) == 1:
            desired = 0
        if desired < 0:
            return 0, None, None, None, f"hand_label={labels}"
        keypoint_2d = result.hand_landmarks[desired]
        if not result.hand_world_landmarks:
            return 0, None, None, None, "no_world_landmarks"
        keypoint_3d_array = self.parse_keypoint_3d(result.hand_world_landmarks[desired])
        keypoint_3d_array = keypoint_3d_array - keypoint_3d_array[0:1, :]
        mediapipe_wrist_rot = self.estimate_frame_from_hand_points(keypoint_3d_array)
        joint_pos = keypoint_3d_array @ mediapipe_wrist_rot @ self.operator2mano
        return (
            len(result.hand_landmarks),
            joint_pos,
            keypoint_2d,
            mediapipe_wrist_rot,
            f"ok:{labels[desired] if desired < len(labels) else '?'}",
        )


def _load_anyteleop_hand_detector(
    _dex_root: Path,
    *,
    model_path: Path = DEFAULT_HAND_LANDMARKER_TASK,
) -> _AnyTeleopHandDetector:
    """Build the AnyTeleop-equivalent detector for this Unisis MediaPipe install."""
    return _AnyTeleopHandDetector(
        model_path=model_path, hand_type="Right", selfie=False
    )


def detect_raw_camera_frame(detector: Any, raw_bgr: np.ndarray) -> tuple:
    """Follow upstream non-selfie detection: mirror only the rendered preview.

    The estimate uses raw-image axes; metric camera registration is performed
    later. Do not reflect the inferred wrist merely because the preview flips.
    """
    import cv2

    return detector.detect(cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB))


def bind_recording_key(viewer, commands) -> None:
    """Bind S recording and Z scene reset; execute both in the simulation loop."""
    from genesis.vis.keybindings import Key, KeyAction, Keybind

    viewer.remove_keybind("save_image")
    viewer.register_keybinds(
        Keybind(
            "start/stop data recording",
            Key.S,
            key_action=KeyAction.PRESS,
            callback=lambda: commands.put("toggle_recording"),
            allow_overload=False,
        ),
        overwrite=True,
    )
    viewer.register_keybinds(
        Keybind(
            "restore baseline startup scene",
            Key.Z,
            key_action=KeyAction.PRESS,
            callback=lambda: commands.put("reset_scene"),
            allow_overload=False,
        ),
        overwrite=True,
    )


class DebugSessionRecorder:
    """S toggles lossless, timestamped recording; storage runs off the UI thread."""

    def __init__(self, *, directory=Path("/tmp/anyteleop-recordings"), metadata=None):
        self.directory = Path(directory)
        self.metadata = metadata or {}
        self.recording = False
        self.session = None
        self.error = None
        self.frames_written = 0
        self.thread = None
        self.pending = None

    def toggle(self) -> Path:
        if self.recording:
            return self.stop()
        if self.thread is not None and self.thread.is_alive():
            raise RuntimeError("Previous recording is still flushing")
        self.directory.mkdir(parents=True, exist_ok=True)
        self._make_user_owned(self.directory)
        self.session = Path(
            tempfile.mkdtemp(
                prefix=time.strftime("%Y%m%d-%H%M%S-"),
                dir=self.directory,
            )
        )
        self._make_user_owned(self.session)
        self.pending = queue.Queue(maxsize=32)
        self.error = None
        self.frames_written = 0
        self.started_wall_time = time.time()
        self.started_monotonic = time.monotonic()
        self._manifest(complete=False)
        self.recording = True
        self.thread = threading.Thread(
            target=self._write, name="baseline-recording", daemon=True
        )
        self.thread.start()
        return self.session

    def append(self, payload: dict) -> None:
        if not self.recording:
            return
        if self.error is not None:
            raise RuntimeError("Recording writer failed") from self.error
        # Camera SDK and caller buffers may be reused immediately afterwards.
        owned = {key: np.asarray(value).copy() for key, value in payload.items()}
        try:
            self.pending.put_nowait(owned)
        except queue.Full as exc:
            self.error = RuntimeError("Recording queue full: storage cannot keep up")
            raise RuntimeError(
                "Recording queue full: storage cannot keep up; stop recording"
            ) from exc

    def _write(self):
        try:
            while True:
                payload = self.pending.get()
                if payload is None:
                    break
                path = self.session / f"frame-{self.frames_written:06d}.npz"
                # NPZ-compatible, lossless level-1 compression; avoid slow
                # default compression and disk I/O inside the teleop loop.
                with zipfile.ZipFile(
                    path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1
                ) as output:
                    for key, value in payload.items():
                        data = io.BytesIO()
                        np.save(data, value, allow_pickle=False)
                        output.writestr(key + ".npy", data.getvalue())
                self._make_user_owned(path)
                self.frames_written += 1
        except Exception as exc:
            self.error = exc

    @staticmethod
    def _make_user_owned(path):
        # RealSense runs under sudo on this Mac; the user/Codex must still be
        # able to read private session directories without another sudo call.
        if (
            os.geteuid() == 0
            and os.environ.get("SUDO_UID", "").isdigit()
            and os.environ.get("SUDO_GID", "").isdigit()
        ):
            os.chown(path, int(os.environ["SUDO_UID"]), int(os.environ["SUDO_GID"]))

    def _manifest(self, *, complete):
        path = self.session / "manifest.json"
        path.write_text(
            json.dumps(
                {
                    "format": "lossless_npz_frames_v1",
                    "complete": complete,
                    "started_wall_time": self.started_wall_time,
                    "started_monotonic": self.started_monotonic,
                    "frames_written": self.frames_written,
                    "metadata": self.metadata,
                    "error": None if self.error is None else str(self.error),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        self._make_user_owned(path)

    def stop(self) -> Path | None:
        if not self.recording:
            return self.session
        self.recording = False
        if self.thread.is_alive():
            self.pending.put(None, timeout=10)
        self.thread.join(timeout=10)
        if self.thread.is_alive():
            self.error = RuntimeError("Recording writer did not finish flushing")
        self._manifest(complete=self.error is None)
        if self.error is not None:
            raise RuntimeError(f"Recording incomplete: {self.session}") from self.error
        return self.session


def _franka_dof_indices(franka: Any, names: tuple[str, ...]) -> list[int]:
    backend = franka._backend_entity
    return [int(backend.get_joint(name).dofs_idx_local[0]) for name in names]


def _vector3(value: Any) -> np.ndarray:
    if hasattr(value, "cpu"):
        value = value.cpu().numpy()
    return np.asarray(value, dtype=float).reshape(-1)[:3]


def _vector4(value: Any) -> np.ndarray:
    if hasattr(value, "cpu"):
        value = value.cpu().numpy()
    return np.asarray(value, dtype=float).reshape(-1)[:4]


def _median_depth_m(depth_frame: Any, pixel_xy: np.ndarray) -> float | None:
    x, y = np.rint(np.asarray(pixel_xy, dtype=float)).astype(int)
    width, height = depth_frame.get_width(), depth_frame.get_height()
    values: list[float] = []
    for row in range(max(0, y - 2), min(height, y + 3)):
        for col in range(max(0, x - 2), min(width, x + 3)):
            depth = float(depth_frame.get_distance(col, row))
            if depth > 0.0:
                values.append(depth)
    return float(np.median(values)) if values else None


def _wrist_camera_position_m(
    depth_frame: Any,
    wrist_xy: np.ndarray,
    *,
    mirrored: bool = True,
) -> np.ndarray | None:
    import pyrealsense2 as rs

    if mirrored:
        raw_pixel = display_pixel_to_raw_pixel(
            wrist_xy, depth_frame.get_width(), depth_frame.get_height()
        )
    else:
        raw_pixel = tuple(np.rint(np.asarray(wrist_xy)).astype(int))
    depth_m = _median_depth_m(depth_frame, np.asarray(raw_pixel))
    if depth_m is None:
        return None
    intrinsics = depth_frame.profile.as_video_stream_profile().intrinsics
    return np.asarray(
        rs.rs2_deproject_pixel_to_point(intrinsics, list(raw_pixel), depth_m),
        dtype=float,
    )


def _retarget_gripper(retargeting: Any, hand_points: np.ndarray) -> np.ndarray:
    indices = retargeting.optimizer.target_link_human_indices
    origin_indices, task_indices = indices[0, :], indices[1, :]
    ref_value = hand_points[task_indices, :] - hand_points[origin_indices, :]
    qpos = np.asarray(retargeting.retarget(ref_value), dtype=float).reshape(-1)
    index = retargeting.joint_names.index("panda_finger_joint1")
    return panda_gripper_qpos_to_genesis_fingers(float(qpos[index]))


_HAND_CONNECTIONS = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (0, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (0, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
    (5, 9),
    (9, 13),
    (13, 17),
)


def _draw_hand_overlay(bgr: np.ndarray, image_points: np.ndarray) -> None:
    import cv2

    pts = np.rint(image_points).astype(int)
    for a, b in _HAND_CONNECTIONS:
        cv2.line(bgr, tuple(pts[a]), tuple(pts[b]), (0, 255, 0), 2)
    for xy in pts:
        cv2.circle(bgr, tuple(xy), 3, (0, 0, 255), -1)


def _preview_panel(bgr: np.ndarray, depth_frame: Any, status: str) -> np.ndarray:
    import cv2

    depth = np.asanyarray(depth_frame.get_data())
    depth_vis = cv2.convertScaleAbs(depth, alpha=0.03)
    depth_color = cv2.flip(cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET), 1)
    images = np.hstack([bgr, depth_color])
    lines = (status.splitlines() or [""])[:PREVIEW_STATUS_ROWS]
    # In tracking/no-hand/error states, images MUST start on the same row.
    header = np.zeros(
        (12 + 28 * PREVIEW_STATUS_ROWS, images.shape[1], 3), dtype=np.uint8
    )
    for index, line in enumerate(lines):
        cv2.putText(
            header,
            line,
            (12, 25 + 28 * index),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
    panel = np.vstack([header, images])
    return panel


def _ik_arm_target(
    franka: Any,
    ee_link: str,
    target_position: np.ndarray,
    target_quaternion_wxyz: np.ndarray,
    arm_dofs: list[int],
    diagnostics: dict | None = None,
    reference_arm: np.ndarray | None = None,
) -> np.ndarray | None:
    # Keep the FULL target, as in the working Unisis _ik_candidates interface.
    # When the first numerical solve fails, try its deterministic elbow seed
    # offsets. No hand snapping, task assistance or random live restarts.
    reference = (
        None if reference_arm is None else np.asarray(reference_arm, dtype=float)
    )
    position_limit, rotation_limit = (
        (0.005, 0.05) if reference is None else (0.02, 0.15)
    )
    if reference is not None and hasattr(franka, "get_link"):
        link = franka.get_link(ee_link)
        position_limit = max(
            position_limit,
            float(
                np.linalg.norm(np.asarray(target_position) - _vector3(link.get_pos()))
            ),
        )
        current_q = _vector4(link.get_quat())
        desired_q = np.asarray(target_quaternion_wxyz, dtype=float)
        cosine = abs(float(current_q @ desired_q)) / (
            np.linalg.norm(current_q) * np.linalg.norm(desired_q)
        )
        rotation_limit = max(
            rotation_limit, 2 * float(np.arccos(np.clip(cosine, 0.0, 1.0)))
        )
    seeds = [reference]
    if reference is not None:
        for offset in (-0.45, 0.45):
            seed = reference.copy()
            seed[3] = np.clip(seed[3] + offset, -3.03, -0.16)
            seeds.append(seed)
    candidates = []
    for seed in seeds:
        try:
            options = {} if seed is None else {"init_qpos": seed, "max_samples": 1}
            result = franka.inverse_kinematics(
                np.asarray(target_position).tolist(),
                ee_link,
                np.asarray(target_quaternion_wxyz).tolist(),
                return_error=True,
                max_solver_iters=100,
                **options,
            )
        except Exception as exc:
            if diagnostics is not None:
                diagnostics["reason"] = f"ik_exception:{type(exc).__name__}:{exc}"
            continue
        error = result[1]
        if hasattr(error, "cpu"):
            error = error.cpu().numpy()
        error = np.asarray(error, dtype=float).reshape(-1)
        if error.size != 6 or not np.all(np.isfinite(error)):
            continue
        position_error = float(np.linalg.norm(error[:3]))
        rotation_error = float(np.linalg.norm(error[3:]))
        if diagnostics is not None:
            diagnostics["reason"] = (
                f"ik_hold pos_error={position_error * 1000:.1f}mm "
                f"rot_error={np.rad2deg(rotation_error):.1f}deg"
            )
        # Keep an imperfect solve only if neither residual is worse than the
        # actual current pose (apart from small solver tolerances). This allows
        # progress toward a partly unreachable 6D request, without blindly
        # accepting every finite result or freezing all translation axes.
        if position_error > position_limit or rotation_error > rotation_limit:
            continue
        values = result[0]
        if hasattr(values, "cpu"):
            values = values.cpu().numpy()
        values = np.asarray(values, dtype=float).reshape(-1)
        if not np.all(np.isfinite(values)) or len(values) < len(arm_dofs):
            continue
        candidate = (
            values[arm_dofs] if len(values) > max(arm_dofs) else values[: len(arm_dofs)]
        )
        delta = (
            candidate - reference if reference is not None else np.zeros(len(arm_dofs))
        )
        if reference is not None and np.max(np.abs(delta)) > np.pi:
            if diagnostics is not None:
                diagnostics["reason"] = (
                    f"ik_branch_jump:{np.rad2deg(np.max(np.abs(delta))):.1f}deg:holding_arm"
                )
            continue
        # A reached Cartesian goal outranks a merely nearby joint-space pose.
        # Otherwise a small-motion partial result can keep winning over a
        # later valid elbow seed, leaving the EE trailing behind the hand.
        reached = position_error <= 0.005 and rotation_error <= 0.05
        candidates.append(((not reached, float(delta @ delta)), candidate))
        if position_error <= 0.005 and rotation_error <= 0.05:
            break
    if not candidates:
        return None
    candidate = min(candidates, key=lambda item: item[0])[1]
    if reference is not None:
        delta = candidate - reference
        # One uniform interpolation factor preserves the IK solution direction;
        # independent clipping of each joint can bend the path away from it.
        candidate = reference + delta * min(
            1.0, 0.08 / max(float(np.max(np.abs(delta))), 1e-9)
        )
    return candidate


def sample_baseline_cylinder_positions(
    count: int = 6, *, seed: int | None = None
) -> np.ndarray:
    """Keep the original target and sample separated objects in the table workspace."""
    if not 1 <= count <= 10:
        raise ValueError("cylinder count must be between 1 and 10")
    rng = np.random.default_rng(seed)
    positions = [np.array([0.0, 0.15, 0.895])]
    for _ in range(5000):
        if len(positions) == count:
            return np.asarray(positions)
        candidate = np.array([rng.uniform(-0.30, 0.30), rng.uniform(0.02, 0.34), 0.895])
        if all(np.linalg.norm(candidate[:2] - p[:2]) >= 0.1 for p in positions):
            positions.append(candidate)
    raise ValueError("Unable to sample separated cylinder positions")


def restore_baseline_scene(sim, snapshot, franka, arm_dofs, finger_dofs):
    """Restore startup physics and replace stale servo targets with restored joints."""
    sim.reset_backend_state(snapshot)
    targets = []
    for indices in (arm_dofs, finger_dofs):
        values = franka.get_dof_positions(indices)
        if hasattr(values, "cpu"):
            values = values.cpu().numpy()
        values = np.asarray(values, dtype=float).reshape(-1).copy()
        franka.control_joint_positions(values, joint_indices=indices)
        targets.append(values)
    return tuple(targets)


def build_baseline_scene(
    *,
    scene_name: str = "single-cylinder",
    show_viewer: bool = True,
    cylinder_count: int = 6,
    scene_seed: int | None = None,
) -> tuple[Any, Any, list[Any], str, list[int], list[int]]:
    """Build only the robot/task; no camera, grasp assistance or task policy."""
    if scene_name not in ("single-cylinder", "pcb"):
        raise ValueError(f"Unknown baseline scene: {scene_name}")
    sim = Unisis(backend="genesis", service=None, device=Device.CPU)
    sim.initialize()
    if scene_name == "pcb":
        franka, objects, _ = add_pcb_cylinder_scene(sim)
    else:
        sim.add_entity({"type": "plane", "position": [0.0, 0.0, 0.0]})
        sim.add_entity(
            {
                "type": "box",
                "size": [1.2, 1.0, 0.05],
                "position": [0.0, 0.10, 0.845],
                "fixed": True,
                "surface_color": [0.55, 0.48, 0.40],
                "friction": 0.55,
            }
        )
        positions = sample_baseline_cylinder_positions(cylinder_count, seed=scene_seed)
        objects = [
            sim.add_entity(
                {
                    "id": "baseline_cylinder"
                    if index == 0
                    else f"baseline_cylinder_{index}",
                    "type": "cylinder",
                    "radius": 0.0265,
                    "height": 0.05,
                    "rho": 2700.0,
                    "friction": 0.55,
                    "position": position.tolist(),
                    "rotation": [1.0, 0.0, 0.0, 0.0],
                    "surface_color": [0.25, 0.48, 0.80],
                }
            )
            for index, position in enumerate(positions)
        ]
        franka = sim.add_entity(
            {
                "type": "mjcf",
                "file": resolve_panda_mjcf(),
                "position": PANDA_BASE_POS.tolist(),
                "rotation": PANDA_BASE_ROT,
                "use_fixed_base": True,
                "gravity_compensation": 1.0,
            }
        )
    sim.create_scene(
        auto_build=False,
        camera=CameraConfig(
            camera_pos=CAMERA_POS,
            camera_lookat=CAMERA_LOOKAT,
            camera_fov=45,
            max_FPS=30,
            res=(960, 720),
        ),
        sim_options=SimOptionsConfig(dt=SIM_DT, gravity=(0.0, 0.0, -9.81)),
        rigid_options=RigidOptionsConfig(
            iterations=100,
            ls_iterations=100,
            noslip_iterations=5,
            enable_collision=True,
            enable_joint_limit=True,
        ),
        show_viewer=show_viewer,
        enable_unity_sync=False,
    )
    sim.build_scene(sync_entity_pose=True)
    ee_link = franka.resolve_preferred_link_name(PANDA_EE_CANDIDATES, "hand")
    arm_dofs = _franka_dof_indices(franka, PANDA_ARM_JOINTS)
    finger_dofs = _franka_dof_indices(franka, PANDA_FINGER_JOINTS)
    franka.set_dofs_position(READY_ARM.tolist() + [0.04, 0.04], arm_dofs + finger_dofs)
    franka.set_joint_gains(
        [900.0] * 7 + [1200.0, 1200.0],
        [75.0] * 7 + [100.0, 100.0],
        arm_dofs + finger_dofs,
    )
    # Start above the target. This is initial scene placement, not grasp assistance.
    hover = (
        np.array([0.0, 0.15, 1.10])
        if scene_name == "single-cylinder"
        else np.array([0.40, 0.04, 1.10])
    )
    quaternion = _vector4(franka.get_link(ee_link).get_quat())
    initial_arm = _ik_arm_target(franka, ee_link, hover, quaternion, arm_dofs)
    if initial_arm is None:
        raise RuntimeError("Baseline initial hover pose is not reachable")
    franka.set_dofs_position(
        initial_arm.tolist() + [0.04, 0.04], arm_dofs + finger_dofs
    )
    franka.control_joint_positions(initial_arm, joint_indices=arm_dofs)
    franka.control_joint_positions([0.04, 0.04], joint_indices=finger_dofs)
    return sim, franka, objects, ee_link, arm_dofs, finger_dofs


def build_libero_scene(
    *,
    object_configs: list[dict[str, Any]],
    franka_base_pos: np.ndarray | list[float],
    camera_pos: tuple[float, float, float],
    camera_lookat: tuple[float, float, float],
    hover: np.ndarray | list[float],
    show_viewer: bool = True,
) -> tuple[Any, Any, list[Any], str, list[int], list[int]]:
    """Official LIBERO layout + FR3 URDF (same assets as Unisis RealSense LIBERO demos)."""
    # Late import keeps PCB baseline free of LIBERO path wiring at module load.
    _realsense = Path(__file__).resolve().parent.parent / "realsense"
    _libero = _realsense / "libero"
    for path in (_realsense, _libero):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    from libero_common import (  # noqa: E402
        add_libero_official_scene,
    )
    from realsense_franka_genesis import (  # noqa: E402
        EE_CANDIDATES,
        FRANKA_ARM_JOINTS,
        FRANKA_FINGER_JOINTS,
        apply_libero_initial_joints,
        franka_joint_indices,
    )

    sim = Unisis(backend="genesis", service=None, device=Device.CPU)
    sim.initialize()
    franka, objects, joint_inits = add_libero_official_scene(
        sim, object_configs, franka_base_pos=franka_base_pos
    )
    sim.create_scene(
        auto_build=False,
        camera=CameraConfig(
            camera_pos=camera_pos,
            camera_lookat=camera_lookat,
            camera_fov=45,
            max_FPS=30,
            res=(960, 720),
        ),
        sim_options=SimOptionsConfig(dt=SIM_DT, gravity=(0.0, 0.0, -9.81)),
        rigid_options=RigidOptionsConfig(
            iterations=100,
            ls_iterations=100,
            noslip_iterations=5,
            enable_collision=True,
            enable_joint_limit=True,
        ),
        show_viewer=show_viewer,
        enable_unity_sync=False,
    )
    sim.build_scene(sync_entity_pose=True)
    apply_libero_initial_joints(joint_inits)
    ee_link = franka.resolve_preferred_link_name(EE_CANDIDATES, "fr3_hand")
    motor = franka_joint_indices(franka, FRANKA_ARM_JOINTS + FRANKA_FINGER_JOINTS)
    if len(motor) != 9:
        raise RuntimeError(f"FR3 joints missing for AnyTeleop LIBERO: got {motor}")
    arm_dofs, finger_dofs = motor[:7], motor[7:]
    franka.set_dofs_position(READY_ARM.tolist() + [0.04, 0.04], arm_dofs + finger_dofs)
    franka.set_joint_gains(
        [900.0] * 7 + [1200.0, 1200.0],
        [75.0] * 7 + [100.0, 100.0],
        arm_dofs + finger_dofs,
    )
    hover_xyz = np.asarray(hover, dtype=float).reshape(3)
    quaternion = _vector4(franka.get_link(ee_link).get_quat())
    initial_arm = _ik_arm_target(franka, ee_link, hover_xyz, quaternion, arm_dofs)
    if initial_arm is None:
        # Fall back to READY if hover IK fails (tight LIBERO reach).
        initial_arm = READY_ARM.copy()
    franka.set_dofs_position(
        initial_arm.tolist() + [0.04, 0.04], arm_dofs + finger_dofs
    )
    franka.control_joint_positions(initial_arm, joint_indices=arm_dofs)
    franka.control_joint_positions([0.04, 0.04], joint_indices=finger_dofs)
    return sim, franka, objects, ee_link, arm_dofs, finger_dofs


class LatestRGBDReader:
    """Blocking SDK acquisition independent of physics; keep only newest frames."""

    def __init__(self, pipeline, align, *, config=None):
        self.pipeline = pipeline
        self.align = align
        self.config = config
        self.condition = threading.Condition()
        self.stop = threading.Event()
        self.latest = None
        self.error = None
        self.received = 0
        self.stage = "not started"
        self.last_sdk_error = None
        self.thread = threading.Thread(
            target=self._capture, name="baseline-rgbd", daemon=True
        )

    def start(self, timeout=20):
        self.thread.start()
        self.wait_for_frame(timeout)

    def _capture(self):
        last_received = time.monotonic()
        restarts = 0
        try:
            while not self.stop.is_set():
                try:
                    self.stage = "wait_for_frames"
                    frames = self.pipeline.wait_for_frames(timeout_ms=2000)
                    self.stage = "align.process"
                    frames = self.align.process(frames)
                except RuntimeError as exc:
                    self.last_sdk_error = str(exc)
                    recoverable = any(
                        message in str(exc)
                        for message in (
                            "Frame didn't arrive",
                            "Device disconnected",
                            "No device connected",
                        )
                    )
                    if recoverable and self.config is not None:
                        restarts += 1
                        print(
                            f"[baseline camera] {self.stage}: {exc}; stream recovery {restarts}/5",
                            flush=True,
                        )
                        try:
                            self.pipeline.stop()
                        except RuntimeError:
                            pass
                        if restarts >= 5:
                            raise RuntimeError(
                                f"{self.stage}: {exc}; no RGB-D frames after 5 attempts"
                            ) from exc
                        if self.stop.wait(0.5):
                            break
                        self.stage = "pipeline.start (recovery)"
                        self.pipeline.start(self.config)
                        last_received = time.monotonic()
                        continue
                    if recoverable and time.monotonic() - last_received < 10:
                        continue
                    raise
                self.stage = "checking RGB-D pair"
                if not frames.get_color_frame() or not frames.get_depth_frame():
                    if time.monotonic() - last_received >= 10:
                        raise RuntimeError(
                            "Baseline acquisition did not obtain a complete RGB-D pair"
                        )
                    continue
                last_received = time.monotonic()
                restarts = 0
                with self.condition:
                    self.latest = frames
                    self.received += 1
                    self.condition.notify_all()
        except Exception as exc:
            with self.condition:
                self.error = exc
                self.condition.notify_all()

    def wait_for_frame(self, timeout=10):
        with self.condition:
            ready = self.condition.wait_for(
                lambda: self.latest is not None or self.error is not None, timeout
            )
            if self.error is not None:
                raise RuntimeError(
                    f"Baseline RGB-D acquisition failed at {self.stage}: {self.error}"
                ) from self.error
            if not ready:
                raise RuntimeError(
                    f"Baseline RGB-D acquisition timed out at {self.stage}; "
                    f"complete_pairs={self.received}; last_sdk_error={self.last_sdk_error}; "
                    "Genesis was not started"
                )
            return self.latest

    def take_latest(self):
        with self.condition:
            if self.error is not None:
                raise RuntimeError(
                    f"Baseline RGB-D acquisition failed at {self.stage}: {self.error}"
                ) from self.error
            frames, self.latest = self.latest, None
            return frames

    def close(self):
        self.stop.set()
        # Stop the SDK before joining so a blocked native frame read can exit.
        # Recovery may already have stopped the stream: do not mask its error
        # with the SDK's "stop before start" exception during cleanup.
        if hasattr(self.pipeline, "stop"):
            try:
                self.pipeline.stop()
            except RuntimeError:
                pass
        self.thread.join(timeout=2)


def build_libero_scene_from_yaml_add(
    *,
    add_scene_fn,
    camera_pos: tuple[float, float, float],
    camera_lookat: tuple[float, float, float],
    hover: np.ndarray | list[float],
    show_viewer: bool = True,
    arm_joints: tuple[str, ...] = (
        "joint1",
        "joint2",
        "joint3",
        "joint4",
        "joint5",
        "joint6",
        "joint7",
    ),
    finger_joints: tuple[str, ...] = ("finger_joint1", "finger_joint2"),
    ee_candidates: tuple[str, ...] = ("hand", "link7"),
    ee_fallback: str = "hand",
) -> tuple[Any, Any, list[Any], str, list[int], list[int]]:
    """Same YAML add_scene as the full-method LIBERO teleop (paired Exp1 scenes)."""
    _realsense = Path(__file__).resolve().parent.parent / "realsense"
    if str(_realsense) not in sys.path:
        sys.path.insert(0, str(_realsense))
    from realsense_franka_genesis import (  # noqa: E402
        apply_libero_initial_joints,
        franka_joint_indices,
    )

    sim = Unisis(backend="genesis", service=None, device=Device.CPU)
    sim.initialize()
    franka, objects, joint_inits = add_scene_fn(sim)
    sim.create_scene(
        auto_build=False,
        camera=CameraConfig(
            camera_pos=camera_pos,
            camera_lookat=camera_lookat,
            camera_fov=45,
            max_FPS=30,
            res=(960, 720),
        ),
        sim_options=SimOptionsConfig(dt=SIM_DT, gravity=(0.0, 0.0, -9.81)),
        rigid_options=RigidOptionsConfig(
            iterations=100,
            ls_iterations=100,
            noslip_iterations=5,
            enable_collision=True,
            enable_joint_limit=True,
        ),
        show_viewer=show_viewer,
        enable_unity_sync=False,
    )
    sim.build_scene(sync_entity_pose=True)
    apply_libero_initial_joints(joint_inits)
    ee_link = franka.resolve_preferred_link_name(ee_candidates, ee_fallback)
    motor = franka_joint_indices(franka, arm_joints + finger_joints)
    if len(motor) != 9:
        raise RuntimeError(
            f"Panda joints missing for AnyTeleop YAML LIBERO: got {motor}"
        )
    arm_dofs, finger_dofs = motor[:7], motor[7:]
    franka.set_joint_gains(
        [900.0] * 7 + [1200.0, 1200.0],
        [75.0] * 7 + [100.0, 100.0],
        arm_dofs + finger_dofs,
    )
    hover_xyz = np.asarray(hover, dtype=float).reshape(3)
    quaternion = _vector4(franka.get_link(ee_link).get_quat())
    initial_arm = _ik_arm_target(franka, ee_link, hover_xyz, quaternion, arm_dofs)
    if initial_arm is None:
        initial_arm = np.asarray(
            franka.get_dof_positions(arm_dofs), dtype=float
        ).reshape(-1)
        if hasattr(initial_arm, "cpu"):
            initial_arm = initial_arm.cpu().numpy()
        initial_arm = np.asarray(initial_arm, dtype=float).reshape(-1)
    franka.set_dofs_position(
        initial_arm.tolist() + [0.04, 0.04], arm_dofs + finger_dofs
    )
    franka.control_joint_positions(initial_arm, joint_indices=arm_dofs)
    franka.control_joint_positions([0.04, 0.04], joint_indices=finger_dofs)
    return sim, franka, objects, ee_link, arm_dofs, finger_dofs


def run(
    *,
    dex_retargeting_dir: Path,
    show_viewer: bool = True,
    scene_name: str = "single-cylinder",
    motion_gain: float = 1.0,
    lateral_span: float = DEFAULT_LATERAL_SPAN_M,
    show_preview: bool = True,
    duration: float = 0.0,
    cylinder_count: int = 6,
    scene_seed: int | None = None,
    libero_scene: dict[str, Any] | None = None,
    paper_trial: Any | None = None,
) -> None:
    """Run direct wrist-relative arm control plus upstream finger retargeting."""
    # Genesis creates a hidden Tk application when loading its viewer on macOS.
    # It must own Cocoa initialization BEFORE OpenCV opens a preview window;
    # otherwise Tk calls macOSVersion on OpenCV's NSApplication and aborts.
    # Import only: no scene, camera, or visible viewer is started here.
    import genesis.ext.pyrender.viewer  # noqa: F401

    try:
        import cv2
        import pyrealsense2 as rs
    except ImportError as exc:
        raise RuntimeError(
            "Missing pyrealsense2/opencv in the Unisis uv env "
            "(same env as the other PCB teleop scripts)."
        ) from exc

    retargeting = _load_anyteleop_retargeter(dex_retargeting_dir)
    detector = _load_anyteleop_hand_detector(dex_retargeting_dir)
    pipeline, config = rs.pipeline(), rs.config()
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    try:
        print("[baseline camera] starting RGB-D 640x480@30", flush=True)
        pipeline.start(config)
        print(
            "[baseline camera] pipeline opened; waiting for aligned RGB-D pair",
            flush=True,
        )
    except RuntimeError as exc:
        if "No device connected" in str(exc):
            raise RuntimeError(
                "RealSense reported no device. On this Mac the D435 needs sudo "
                "(same as run_native_demo.sh). Use: bash examples/teleop/"
                "anyteleop/run_anyteleop_realsense_franka_genesis_pcb_cylinder.sh"
            ) from exc
        raise
    align = rs.align(rs.stream.color)
    reader = LatestRGBDReader(pipeline, align, config=config)
    try:
        reader.start()
        first_frames = reader.wait_for_frame()
        print("[baseline] RGB + depth received; starting Genesis", flush=True)
        if show_preview:
            cv2.namedWindow("anyteleop_realsense", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("anyteleop_realsense", 960, 453)
            first_bgr = cv2.flip(
                np.asanyarray(first_frames.get_color_frame().get_data()), 1
            )
            cv2.imshow(
                "anyteleop_realsense",
                _preview_panel(
                    first_bgr, first_frames.get_depth_frame(), "starting Genesis"
                ),
            )
            cv2.waitKey(1)
        if libero_scene is not None:
            scene_name = str(libero_scene.get("name", "libero"))
            base = np.asarray(libero_scene["franka_base_pos"], dtype=float).reshape(3)
            base_yaw = float(libero_scene.get("base_yaw_rad", 0.0))
            optical_to_world = optical_to_world_rotation_for_yaw(base_yaw)
            add_scene_fn = libero_scene.get("add_scene_fn")
            hover = libero_scene.get(
                "hover",
                [float(base[0]) + 0.45, float(base[1]), float(base[2]) + 0.28],
            )
            if callable(add_scene_fn):
                sim, franka, objects, ee_link, arm_dofs, finger_dofs = (
                    build_libero_scene_from_yaml_add(
                        add_scene_fn=add_scene_fn,
                        camera_pos=tuple(libero_scene["camera_pos"]),
                        camera_lookat=tuple(libero_scene["camera_lookat"]),
                        hover=hover,
                        show_viewer=show_viewer,
                    )
                )
            else:
                sim, franka, objects, ee_link, arm_dofs, finger_dofs = (
                    build_libero_scene(
                        object_configs=list(libero_scene["object_configs"]),
                        franka_base_pos=base,
                        camera_pos=tuple(libero_scene["camera_pos"]),
                        camera_lookat=tuple(libero_scene["camera_lookat"]),
                        hover=hover,
                        show_viewer=show_viewer,
                    )
                )
            mount_xy = base[:2].copy()
            mount_z = float(base[2])
            lateral_center = float(base[0])
        else:
            base_yaw = float(PCB_PANDA_BASE_YAW_RAD)
            optical_to_world = CAMERA_OPTICAL_TO_PCB_WORLD_ROTATION
            sim, franka, objects, ee_link, arm_dofs, finger_dofs = build_baseline_scene(
                scene_name=scene_name,
                show_viewer=show_viewer,
                cylinder_count=cylinder_count,
                scene_seed=scene_seed,
            )
            mount_xy = np.array([float(PANDA_BASE_POS[0]), float(PANDA_BASE_POS[1])])
            mount_z = float(PANDA_BASE_POS[2])
            lateral_center = float(PANDA_BASE_POS[0])
    except BaseException:
        reader.close()
        detector._landmarker.close()
        cv2.destroyAllWindows()
        raise

    position_map: WristPositionMap | None = None
    print(
        f"[baseline] scene={scene_name} gain={motion_gain:g} lateral_span={lateral_span:g}m; "
        "shared image X/Y workspace and measured-depth forward reach. "
        "Wrist orientation: AnyTeleop IV-A PnP reimplementation, fixed coordinate adapters. "
        "Thumb/index pinch controls the gripper. Preview: R=recalibrate, Q=quit. Genesis: S=record, Z=restore startup scene.",
        flush=True,
    )
    libero_checker = None
    # Paper trials end on first BDDL success (no auto-reset into a new attempt).
    libero_auto_reset = (
        bool(libero_scene.get("auto_reset_on_success", True))
        if libero_scene is not None
        else False
    ) and paper_trial is None
    scene_yaml = None if libero_scene is None else libero_scene.get("scene_yaml")
    libero_check_enabled = scene_yaml is not None and (
        libero_auto_reset or paper_trial is not None
    )
    libero_success_cooldown_until = 0.0
    libero_last_check_mono = 0.0
    libero_check_error_logged = False
    if libero_check_enabled:
        try:
            from unisis.synthesis.utils.libero_goal_checker import LiberoGoalChecker

            libero_checker = LiberoGoalChecker.from_scene_yaml(scene_yaml)
            mode = (
                "paper-trial (stop on success)"
                if paper_trial is not None
                else "auto-reset on success"
            )
            print(
                f"[libero] goal checker ON: {libero_checker.problem.language} "
                f"| goal={libero_checker.problem.goal} | {mode}",
                flush=True,
            )
        except Exception as exc:
            print(f"[libero] goal checker unavailable: {exc}", flush=True)
            libero_checker = None
    if paper_trial is not None:
        paper_trial.arm_timer()
    started = last_physics_time = last_report_time = time.monotonic()
    remainder = 0.0
    status = "waiting_for_hand"
    frames_seen = 0
    steps_taken = 0
    captures_seen = reader.received
    timings = dict.fromkeys(("detect", "ik", "gui", "physics_viewer"), 0.0)
    recorder = DebugSessionRecorder(
        metadata={
            "scene": scene_name,
            "motion_gain": motion_gain,
            "lateral_span_m": lateral_span,
            "cylinder_count": len(objects),
            "scene_seed": scene_seed,
            "position_mapping": "shared Unisis image/depth workspace",
            "wrist_orientation_estimator": "AnyTeleop IV-A PnP reimplementation / OpenCV SQPNP",
            "orientation_adapter": "fixed camera/world and hand/tool rotations only",
            "arm_dof_indices": arm_dofs,
            "finger_dof_indices": finger_dofs,
            "ee_link": ee_link,
            "image_coordinates": "raw, not mirrored",
            "quaternion_order": "wxyz",
            "robot_coordinates": "Genesis world",
            "sampling": "processed RGB-D frames; camera frame numbers expose skipped frames",
            "libero_scene_yaml": (
                None
                if libero_scene is None
                else str(libero_scene.get("scene_yaml") or "")
            ),
        }
    )

    def dof_values(indices, *, velocity=False):
        value = (
            franka.get_dof_velocities(indices)
            if velocity
            else franka.get_dof_positions(indices)
        )
        if hasattr(value, "cpu"):
            value = value.cpu().numpy()
        return np.asarray(value, dtype=float).reshape(-1)

    commanded_arm = dof_values(arm_dofs).copy()
    commanded_fingers = dof_values(finger_dofs).copy()
    initial_scene_state = sim.get_backend_state()
    recording_commands = queue.SimpleQueue()
    if show_viewer:
        bind_recording_key(sim.get_scene().viewer, recording_commands)
    try:
        while True:
            now = time.monotonic()
            if paper_trial is not None and paper_trial.timed_out():
                paper_trial.mark_timeout_fail()
                prefix = getattr(paper_trial, "log_prefix", "paper-exp1")
                print(
                    f"[{prefix}] TIMEOUT after {paper_trial.elapsed_s:.1f}s — trial fail",
                    flush=True,
                )
                break
            if paper_trial is not None and paper_trial.result is not None:
                break
            if duration > 0 and now - started >= duration:
                break
            if show_viewer and not sim.get_scene().viewer.is_alive():
                break
            # Never block physics waiting for the next 30 Hz camera frame.
            frames = reader.take_latest()
            if frames:
                color_frame, depth_frame = (
                    frames.get_color_frame(),
                    frames.get_depth_frame(),
                )
                if color_frame and depth_frame:
                    frames_seen += 1
                    # Official detector receives raw RGB, not the selfie preview.
                    # Both inferred wrist axes and measured depth use raw optical
                    # coordinates. Mirror only the preview overlay afterwards.
                    raw_bgr = np.asanyarray(color_frame.get_data())
                    bgr = cv2.flip(raw_bgr, 1)
                    detect_started = time.monotonic()
                    _, points, keypoints, wrist_rotation, status = (
                        detect_raw_camera_frame(detector, raw_bgr)
                    )
                    frame_timestamp = time.monotonic()
                    detector_status = status
                    raw_image_points = np.full((21, 2), np.nan)
                    wrist = None
                    target_position = np.full(3, np.nan)
                    target_quaternion = np.full(4, np.nan)
                    arm_target = None
                    ik_diagnostics = {}
                    camera_wrist_rotation = np.full((3, 3), np.nan)
                    timings["detect"] += time.monotonic() - detect_started
                    if (
                        points is not None
                        and keypoints is not None
                        and wrist_rotation is not None
                    ):
                        raw_image_points = detector.parse_keypoint_2d(
                            keypoints, raw_bgr.shape[:2]
                        )
                        image_points = raw_image_points.copy()
                        image_points[:, 0] = bgr.shape[1] - 1 - image_points[:, 0]
                        _draw_hand_overlay(bgr, image_points)
                        wrist = _wrist_camera_position_m(
                            depth_frame, raw_image_points[0], mirrored=False
                        )
                        if wrist is None:
                            status = "no_wrist_depth:holding"
                        else:
                            # Missing frames must not silently redefine the map.
                            # Only startup or explicit R establishes a new origin.
                            if position_map is None:
                                intrinsics = depth_frame.profile.as_video_stream_profile().intrinsics
                                position_map = WristPositionMap(
                                    wrist,
                                    _vector3(franka.get_link(ee_link).get_pos()),
                                    width=depth_frame.get_width(),
                                    fx=intrinsics.fx,
                                    height=depth_frame.get_height(),
                                    fy=intrinsics.fy,
                                    ppy=intrinsics.ppy,
                                    ppx=intrinsics.ppx,
                                    lateral_span=lateral_span,
                                    lateral_center=lateral_center,
                                    motion_gain=motion_gain,
                                    franka_base_xy=mount_xy,
                                    franka_base_z=mount_z,
                                    base_yaw_rad=base_yaw,
                                )
                                print(
                                    f"[baseline] calibrated depth={wrist[2]:.3f}m "
                                    f"image_workspace_width={lateral_span:.3f}m "
                                    f"lateral_center={position_map.lateral_center:.3f}m",
                                    flush=True,
                                )
                            target_position = position_map.target(
                                wrist, raw_pixel=raw_image_points[0]
                            )
                            intrinsics = (
                                depth_frame.profile.as_video_stream_profile().intrinsics
                            )
                            try:
                                camera_wrist_rotation = (
                                    camera_registered_wrist_rotation(
                                        points
                                        @ detector.operator2mano.T
                                        @ wrist_rotation.T,
                                        raw_image_points,
                                        wrist_rotation,
                                        [
                                            intrinsics.width,
                                            intrinsics.height,
                                            intrinsics.fx,
                                            intrinsics.fy,
                                            intrinsics.ppx,
                                            intrinsics.ppy,
                                        ],
                                        intrinsics.coeffs,
                                    )
                                )
                            except ValueError as exc:
                                # A bad observation invalidates this frame, not the
                                # session. Keep the previous arm command; do not
                                # send an invalid pose to IK or fabricate a rotation.
                                status = f"wrist_pnp_hold:{exc}"
                                ik_diagnostics["reason"] = status
                            else:
                                target_quaternion = ee_quaternion_from_hand_frame(
                                    camera_wrist_rotation,
                                    optical_to_world=optical_to_world,
                                )
                                ik_started = time.monotonic()
                                arm_target = _ik_arm_target(
                                    franka,
                                    ee_link,
                                    target_position,
                                    target_quaternion,
                                    arm_dofs,
                                    diagnostics=ik_diagnostics,
                                    reference_arm=commanded_arm,
                                )
                                timings["ik"] += time.monotonic() - ik_started
                                if arm_target is not None:
                                    franka.control_joint_positions(
                                        arm_target, joint_indices=arm_dofs
                                    )
                                    commanded_arm = np.asarray(arm_target).copy()
                                    status = "tracking"
                                else:
                                    status = ik_diagnostics.get(
                                        "reason", "invalid_ik_result:holding_arm"
                                    )
                            actual = _vector3(franka.get_link(ee_link).get_pos())
                            direction = (
                                quat_to_rotmat_wxyz(target_quaternion)[:, 2]
                                if np.isfinite(target_quaternion).all()
                                else np.full(3, np.nan)
                            )
                            actual_direction = quat_to_rotmat_wxyz(
                                _vector4(franka.get_link(ee_link).get_quat())
                            )[:, 2]
                            direction_error = np.rad2deg(
                                np.arccos(
                                    np.clip(
                                        np.dot(direction, actual_direction),
                                        -1.0,
                                        1.0,
                                    )
                                )
                            )
                            status += (
                                f"\ntarget_xyz={np.round(target_position, 3)} "
                                f"actual_xyz={np.round(actual, 3)}"
                                f"\nfinger_target={np.round(direction, 2)} "
                                f"tool_actual={np.round(actual_direction, 2)} "
                                f"axis_error={direction_error:.1f}deg"
                            )
                            # Compare the independent 2D projection with inferred
                            # 3D direction and actual tool direction. A 2D image
                            # alone cannot establish the true 3D hand orientation.
                            # No snapping is applied to hide a tilted estimate.
                            finger_pixel = image_points[9] - image_points[0]
                            finger_pixel /= max(
                                float(np.linalg.norm(finger_pixel)), 1e-9
                            )
                            status += f"\nfinger_image_xy={np.round(finger_pixel, 2)}"
                            fingers = _retarget_gripper(retargeting, points)
                            franka.control_joint_positions(
                                fingers, joint_indices=finger_dofs
                            )
                            commanded_fingers = np.asarray(fingers).copy()
                            status += f" gap={sum(fingers):.3f}m"
                    if recorder.recording:
                        intrinsics = (
                            depth_frame.profile.as_video_stream_profile().intrinsics
                        )
                        actual_fingers = dof_values(finger_dofs)
                        recorder.append(
                            {
                                "timestamp_monotonic": frame_timestamp,
                                "robot_timestamp_monotonic": time.monotonic(),
                                "timestamp_wall_ns": time.time_ns(),
                                "camera_timestamp_ms": color_frame.get_timestamp(),
                                "camera_frame_number": color_frame.get_frame_number(),
                                "raw_bgr": raw_bgr,
                                "depth_m": np.asanyarray(depth_frame.get_data()).astype(
                                    np.float32
                                )
                                * depth_frame.get_units(),
                                "intrinsics": [
                                    intrinsics.width,
                                    intrinsics.height,
                                    intrinsics.fx,
                                    intrinsics.fy,
                                    intrinsics.ppx,
                                    intrinsics.ppy,
                                ],
                                "distortion_coeffs": intrinsics.coeffs,
                                "distortion_model": str(intrinsics.model),
                                "raw_keypoints_xy": raw_image_points,
                                "wrist_rotation_raw": wrist_rotation
                                if wrist_rotation is not None
                                else np.full((3, 3), np.nan),
                                "wrist_rotation_camera_registered": camera_wrist_rotation,
                                "retarget_hand_points": points
                                if points is not None
                                else np.full((21, 3), np.nan),
                                "hand_world_relative_points": (
                                    points @ detector.operator2mano.T @ wrist_rotation.T
                                    if points is not None and wrist_rotation is not None
                                    else np.full((21, 3), np.nan)
                                ),
                                "wrist_optical_m": wrist
                                if wrist is not None
                                else np.full(3, np.nan),
                                "target_xyz": target_position,
                                "target_quat_wxyz": target_quaternion,
                                "ik_candidate_arm": arm_target
                                if arm_target is not None
                                else np.full(len(arm_dofs), np.nan),
                                "ik_accepted": arm_target is not None,
                                "ik_reason": ik_diagnostics.get("reason", "not_run"),
                                "commanded_arm": commanded_arm,
                                "robot_qpos": dof_values(arm_dofs + finger_dofs),
                                "robot_dof_velocities": dof_values(
                                    arm_dofs + finger_dofs, velocity=True
                                ),
                                "actual_xyz": _vector3(
                                    franka.get_link(ee_link).get_pos()
                                ),
                                "actual_quat_wxyz": _vector4(
                                    franka.get_link(ee_link).get_quat()
                                ),
                                "gripper_target_m": commanded_fingers,
                                "gripper_actual_m": actual_fingers,
                                "gripper_target_opening_m": sum(commanded_fingers),
                                "gripper_actual_opening_m": sum(actual_fingers),
                                "object_xyz": np.asarray(
                                    [_vector3(obj.get_pos()) for obj in objects]
                                ),
                                "object_quat_wxyz": np.asarray(
                                    [_vector4(obj.get_quat()) for obj in objects]
                                ),
                                "detector_status": detector_status,
                                "status": status,
                            }
                        )
                    if show_preview:
                        preview_started = time.monotonic()
                        recording_status = (
                            "REC ON | " if recorder.recording else "REC OFF | "
                        )
                        cv2.imshow(
                            "anyteleop_realsense",
                            _preview_panel(bgr, depth_frame, recording_status + status),
                        )
                        timings["gui"] += time.monotonic() - preview_started
            if show_preview:
                preview_started = time.monotonic()
                key = cv2.waitKey(1) & 0xFF
                timings["gui"] += time.monotonic() - preview_started
                if key in (ord("q"), 27):
                    break
                if key == ord("r"):
                    position_map = None
                    status = "recalibrate_on_next_hand_frame"
                # Cocoa/OpenCV can also see the Genesis key event. Only ONE
                # window owns S when the viewer is present; otherwise a press
                # and release can be interpreted as two recording toggles.
                if not show_viewer and key in (ord("s"), ord("S")):
                    recording_commands.put("toggle_recording")
                if not show_viewer and key in (ord("z"), ord("Z")):
                    recording_commands.put("reset_scene")
            while not recording_commands.empty():
                command = recording_commands.get_nowait()
                if command == "reset_scene":
                    commanded_arm, commanded_fingers = restore_baseline_scene(
                        sim,
                        initial_scene_state,
                        franka,
                        arm_dofs,
                        finger_dofs,
                    )
                    position_map = None
                    remainder = 0.0
                    last_physics_time = time.monotonic()
                    status = "scene_reset:startup_layout_restored"
                    if paper_trial is not None:
                        paper_trial.restart_timer(reason="Z reset")
                    print(
                        "[baseline] Z: robot and objects restored to startup state",
                        flush=True,
                    )
                    continue
                path = recorder.toggle()
                action = (
                    "START"
                    if recorder.recording
                    else f"STOP ({recorder.frames_written} frames saved)"
                )
                print(f"[recording] {action}: {path}", flush=True)
            now = time.monotonic()
            count, remainder = physics_steps_due(remainder, now - last_physics_time)
            last_physics_time = now
            physics_started = time.monotonic()
            step_physics_batch(sim, count)
            timings["physics_viewer"] += time.monotonic() - physics_started
            steps_taken += count
            now = time.monotonic()
            if (
                libero_checker is not None
                and count > 0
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
                    if paper_trial is not None:
                        paper_trial.mark_success()
                        print(
                            f"[libero] SUCCESS ({libero_checker.problem.language}) "
                            "— paper trial end",
                            flush=True,
                        )
                        break
                    if libero_auto_reset:
                        commanded_arm, commanded_fingers = restore_baseline_scene(
                            sim,
                            initial_scene_state,
                            franka,
                            arm_dofs,
                            finger_dofs,
                        )
                        position_map = None
                        remainder = 0.0
                        last_physics_time = time.monotonic()
                        libero_success_cooldown_until = time.monotonic() + 1.5
                        status = "libero_success:auto_reset"
                        print(
                            f"[libero] SUCCESS ({libero_checker.problem.language}) "
                            "— auto reset to startup scene",
                            flush=True,
                        )
            if paper_trial is not None:
                try:
                    qpos_now = dof_values(arm_dofs + finger_dofs)
                except Exception:
                    qpos_now = None
                paper_trial.maybe_log(
                    robot_qpos=qpos_now,
                    object_entities=list(objects),
                )
            if now - last_report_time >= 1.0:
                elapsed = now - last_report_time
                print(
                    f"[baseline] camera={frames_seen / elapsed:.1f}Hz "
                    f"capture={(reader.received - captures_seen) / elapsed:.1f}Hz "
                    f"physics={steps_taken / elapsed:.1f}Hz "
                    f"busy_ms={{{', '.join(f'{name}:{spent * 1000:.0f}' for name, spent in timings.items())}}} "
                    f"{status.replace(chr(10), ' | ')}",
                    flush=True,
                )
                frames_seen = steps_taken = 0
                captures_seen = reader.received
                timings = dict.fromkeys(timings, 0.0)
                last_report_time = now
            if count == 0:
                time.sleep(0.001)
    finally:
        if paper_trial is not None:
            try:
                paper_trial.finalize()
            except Exception as exc:
                print(f"[paper-exp1] finalize failed: {exc}", flush=True)
        if recorder.recording:
            try:
                path = recorder.stop()
                print(
                    f"[recording] STOP ({recorder.frames_written} frames saved): {path}",
                    flush=True,
                )
            except RuntimeError as exc:
                print(f"[recording] ERROR: {exc}", flush=True)
        reader.close()
        detector._landmarker.close()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AnyTeleop-style RealSense Panda teleop in Genesis"
    )
    parser.add_argument(
        "--dex-retargeting-dir", type=Path, default=DEFAULT_DEX_RETARGETING_DIR
    )
    parser.add_argument("--no-viewer", action="store_true")
    parser.add_argument(
        "--scene", choices=("single-cylinder", "pcb"), default="single-cylinder"
    )
    parser.add_argument(
        "--cylinder-count",
        type=int,
        default=6,
        help="Tabletop cylinders, 1 to 10 (PCB scene unchanged)",
    )
    parser.add_argument(
        "--scene-seed",
        type=int,
        default=None,
        help="Optional reproducible tabletop placement seed",
    )
    parser.add_argument("--motion-gain", type=float, default=1.0)
    parser.add_argument(
        "--lateral-span",
        type=float,
        default=DEFAULT_LATERAL_SPAN_M,
        help="Static left-to-right workspace span at calibration depth, in metres",
    )
    parser.add_argument("--no-preview", action="store_true")
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Exit after N seconds; 0 means unlimited",
    )
    parser.add_argument(
        "--check-deps",
        action="store_true",
        help="Load upstream retargeter and hand detector without opening camera/simulation",
    )
    args = parser.parse_args()
    if not 1 <= args.cylinder_count <= 10:
        parser.error("--cylinder-count must be between 1 and 10")
    if not np.isfinite(args.motion_gain) or args.motion_gain <= 0:
        parser.error("--motion-gain must be finite and positive")
    if not np.isfinite(args.lateral_span) or args.lateral_span <= 0:
        parser.error("--lateral-span must be finite and positive")
    if not np.isfinite(args.duration) or args.duration < 0:
        parser.error("--duration must be finite and nonnegative")
    if args.check_deps:
        retargeting = _load_anyteleop_retargeter(args.dex_retargeting_dir)
        detector = _load_anyteleop_hand_detector(args.dex_retargeting_dir)
        detector._landmarker.close()
        print(f"Baseline dependencies OK; upstream joints={retargeting.joint_names}")
        return
    run(
        dex_retargeting_dir=args.dex_retargeting_dir,
        show_viewer=not args.no_viewer,
        scene_name=args.scene,
        motion_gain=args.motion_gain,
        lateral_span=args.lateral_span,
        show_preview=not args.no_preview,
        duration=args.duration,
        cylinder_count=args.cylinder_count,
        scene_seed=args.scene_seed,
    )


if __name__ == "__main__":
    main()
