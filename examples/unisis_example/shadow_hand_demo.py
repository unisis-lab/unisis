"""
Shadow Dexterous Hand demo.

- Default mode: periodic finger wave (with optional red-cube wrist IK).
- OpenPose teleop mode: webcam hand landmarks drive finger joints and whole-hand pose.

Examples:
  python -m examples.unisis_example.shadow_hand_demo -v --cpu
  python -m examples.unisis_example.shadow_hand_demo -v --openpose-teleop --teleop-hand right
  uv run python -m examples.unisis_example.shadow_hand_demo --openpose-teleop --teleop-hand right --camera-index 0 --cpu -v
"""

import argparse
import math
import sys
import time

import numpy as np

from unisis import Unisis
from unisis.engine.config import (
    CameraConfig,
    Device,
    RigidOptionsConfig,
    SimOptionsConfig,
    load_default,
)
from unisis.utils import get_example_root, resolve_asset_path_preset

_root = get_example_root(__file__)

SIM_DT = 0.002
# All five finger joints: FF=index MF=middle RF=ring LF=pinky TH=thumb; each finger has multiple joints (flexion+abduction etc.) moving
FINGER_JOINT_NAMES = (
    "FFJ4",
    "FFJ3",
    "FFJ2",
    "FFJ1",  # Index 4
    "MFJ4",
    "MFJ3",
    "MFJ2",
    "MFJ1",  # Middle 4
    "RFJ4",
    "RFJ3",
    "RFJ2",
    "RFJ1",  # Ring 4
    "LFJ5",
    "LFJ4",
    "LFJ3",
    "LFJ2",
    "LFJ1",  # Pinky 5
    "THJ5",
    "THJ4",
    "THJ3",
    "THJ2",
    "THJ1",  # Thumb 5
)
# Flexion joints [0, ~1.57]: neutral 0.75 rad, amplitude 0.6 → obvious fist/open
FINGER_FLEX_NEUTRAL = 0.75
FINGER_FLEX_AMPLITUDE = 0.6
# Abduction etc. small range joints [±0.35]: neutral 0, amplitude 0.28
FINGER_ABDUCT_NEUTRAL = 0.0
FINGER_ABDUCT_AMPLITUDE = 0.28
# Thumb some joints have different ranges, use separate amplitude
FINGER_THUMB_AMPLITUDE = 0.5
FINGER_OMEGA = 2.0 * math.pi * 1.8  # About 1.8 Hz, obvious open/close

# Abduction/small range joints (URDF about ±0.35 rad), others are flexion
FINGER_ABDUCT_NAMES = frozenset(("FFJ4", "MFJ4", "RFJ4", "LFJ4", "LFJ5", "THJ5"))


def _finger_neutral_amplitude(joint_name: str) -> tuple:
    if joint_name in FINGER_ABDUCT_NAMES:
        return (FINGER_ABDUCT_NEUTRAL, FINGER_ABDUCT_AMPLITUDE)
    if joint_name.startswith("TH"):
        return (FINGER_FLEX_NEUTRAL * 0.6, FINGER_THUMB_AMPLITUDE)
    return (FINGER_FLEX_NEUTRAL, FINGER_FLEX_AMPLITUDE)


def _finger_teleop_open_amplitude(joint_name: str) -> tuple:
    # Teleop uses a straighter open pose than the wave demo baseline.
    if joint_name in FINGER_ABDUCT_NAMES:
        return (FINGER_ABDUCT_NEUTRAL, FINGER_ABDUCT_AMPLITUDE * 0.22)
    if joint_name.startswith("TH"):
        return (0.02, 0.95)
    return (0.02, 1.20)


# Shadow hand model scale factor (relative to URDF default size), change this number to adjust whole hand size
HAND_SCALE = 5.0

# IK red cube trajectory (speed and amplitude increased); distance scales with HAND_SCALE
TARGET_DISTANCE_X = 0.08
TARGET_AMP_Y = 0.06
TARGET_OMEGA = 2.0 * math.pi * 2.5  # About 2.5 Hz, significantly accelerated
TARGET_Z_OFFSET_LOW = 0.0
TARGET_Z_OFFSET_HIGH = 0.05
SHADOW_HAND_EE_LINK = "ee_link"
WRIST_JOINT_NAMES = ("WRJ1", "WRJ2")

TELEOP_CAMERA_HZ = 30.0
POSE_ALPHA = 0.35
JOINT_ALPHA = 0.45
TELEOP_GAIN_X = 0.35
TELEOP_GAIN_Y = 0.40
TELEOP_GAIN_Z = 0.00
TELEOP_MAX_STEP_PER_FRAME = 0.03
TELEOP_LOCK_LATERAL = True
TELEOP_HAND_BASE_HEIGHT_SCALE = 0.045
TELEOP_Z_CENTER_SCALE = 0.32
TELEOP_Z_RANGE_DOWN = 0.10
TELEOP_Z_RANGE_UP = 0.05
# Legacy oblique camera (used only to compute teleop front-camera distance = old ||eye - lookat||).
TELEOP_CAMERA_POS = (0.16, -0.13, 0.07)
TELEOP_CAMERA_LOOK_Z_OFFSET = -0.03
TELEOP_CAMERA_FOV = 36
# Teleop only: orbit camera around +Z through hand look-at (degrees). 0 = along -Y; 90 = along +X; 180 = along +Y.
TELEOP_CAMERA_YAW_DEG = 90.0
# Teleop: hand root Z = HAND_BASE_HEIGHT * this (2.0 = float height doubled).
TELEOP_HAND_FLOAT_Z_MULT = 2.0
# Teleop: multiply camera orbit radius (0.5 = pull in 2x / "zoom in one notch").
TELEOP_CAMERA_DIST_MULT = 0.5
# Teleop: lower the camera eye only (m); lookat stays at hand anchor — slightly downward gaze.
TELEOP_CAMERA_EYE_Z_OFFSET = 0.07
# Lock hand root in world and keep viewer camera fixed & close on that point (rotation + fingers still teleop).
TELEOP_LOCK_HAND_WORLD = True
# None -> use [0,0,hand_root_z]; else explicit Genesis world (x,y,z).
TELEOP_FIXED_HAND_WORLD_XYZ = None
# Orbit radius in XY (m) when TELEOP_LOCK_HAND_WORLD; camera looks at fixed hand point.
TELEOP_FIXED_CAM_DIST = 0.22
TELEOP_POSE_GAIN = 1.0
# Coordinate frame transform: MediaPipe camera frame -> Genesis world frame.
# MediaPipe: X=right, Y=down, Z=away-from-camera (depth)
# Genesis:   X=right, Y=depth, Z=up
# Transform T = R_x(-90°): X_mp→X_world, -Y_mp(up)→+Z_world(up), -Z_mp(toward-cam)→-Y_world
# In quaternion form: q_T = [cos(-45°), sin(-45°), 0, 0] = [√2/2, -√2/2, 0, 0]
# Flip TELEOP_FRAME_X_SIGN to -1 if forearm rotation spins the wrong direction.
TELEOP_FRAME_X_SIGN = (
    1.0  # sign on the X component of q_T; flip to -1 to reverse forearm rotation
)
_INV_SQRT2 = 0.7071067811865476
# If Genesis feels like Unity XY motion leaked into Z, try swapping quaternion x/y on set_rotation.
TELEOP_SWAP_QUAT_XY = True
# Top-right inset: perspective 3D skeleton + palm triad (same basis as teleop pose).
TELEOP_INSET3D_W = 240
TELEOP_INSET3D_H = 240
TELEOP_INSET3D_PAD = 10


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def _normalize(v):
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        return None
    return v / n


def _angle_deg(a, b):
    a_n = _normalize(np.asarray(a, dtype=np.float64))
    b_n = _normalize(np.asarray(b, dtype=np.float64))
    if a_n is None or b_n is None:
        return 180.0
    c = _clamp(float(np.dot(a_n, b_n)), -1.0, 1.0)
    return float(np.degrees(np.arccos(c)))


def _rot_to_quat_wxyz(R):
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    qn = np.linalg.norm(q)
    return (q / qn).tolist() if qn > 1e-9 else [1.0, 0.0, 0.0, 0.0]


def _nlerp_quat(q_prev, q_next, alpha):
    q0 = np.asarray(q_prev, dtype=np.float64)
    q1 = np.asarray(q_next, dtype=np.float64)
    if float(np.dot(q0, q1)) < 0.0:
        q1 = -q1
    q = (1.0 - alpha) * q0 + alpha * q1
    n = float(np.linalg.norm(q))
    return (q / n).tolist() if n > 1e-9 else q_prev


def _quat_conjugate(q):
    q = np.asarray(q, dtype=np.float64).flatten()
    return [float(q[0]), float(-q[1]), float(-q[2]), float(-q[3])]


def _quat_inverse(q):
    q = np.asarray(q, dtype=np.float64).flatten()
    n2 = float(np.dot(q, q))
    if n2 < 1e-12:
        return [1.0, 0.0, 0.0, 0.0]
    qc = _quat_conjugate(q)
    return [qc[0] / n2, qc[1] / n2, qc[2] / n2, qc[3] / n2]


def _quat_mul(q1, q2):
    a = np.asarray(q1, dtype=np.float64).flatten()
    b = np.asarray(q2, dtype=np.float64).flatten()
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    q = np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )
    n = float(np.linalg.norm(q))
    return (q / n).tolist() if n > 1e-9 else [1.0, 0.0, 0.0, 0.0]


def _quat_to_euler_xyz(q):
    # Quaternion [w, x, y, z] -> intrinsic XYZ euler (roll, pitch, yaw), radians.
    w, x, y, z = [float(v) for v in q]
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    if abs(sinp) >= 1.0:
        pitch = math.copysign(math.pi / 2.0, sinp)
    else:
        pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def _euler_xyz_to_quat(roll, pitch, yaw):
    cr = math.cos(roll * 0.5)
    sr = math.sin(roll * 0.5)
    cp = math.cos(pitch * 0.5)
    sp = math.sin(pitch * 0.5)
    cy = math.cos(yaw * 0.5)
    sy = math.sin(yaw * 0.5)
    q = np.array(
        [
            cr * cp * cy + sr * sp * sy,  # w
            sr * cp * cy - cr * sp * sy,  # x
            cr * sp * cy + sr * cp * sy,  # y
            cr * cp * sy - sr * sp * cy,  # z
        ],
        dtype=np.float64,
    )
    n = float(np.linalg.norm(q))
    return (q / n).tolist() if n > 1e-9 else [1.0, 0.0, 0.0, 0.0]


def _pick_rpy_component(name, roll, pitch, yaw):
    n = str(name).strip().lower()
    if n == "roll":
        return float(roll)
    if n == "pitch":
        return float(pitch)
    if n == "yaw":
        return float(yaw)
    return 0.0


def _quat_from_axis_angle(axis_xyz, angle_rad):
    axis = _normalize(np.asarray(axis_xyz, dtype=np.float64))
    if axis is None:
        return [1.0, 0.0, 0.0, 0.0]
    half = 0.5 * float(angle_rad)
    s = math.sin(half)
    q = np.array(
        [math.cos(half), axis[0] * s, axis[1] * s, axis[2] * s], dtype=np.float64
    )
    n = float(np.linalg.norm(q))
    return (q / n).tolist() if n > 1e-9 else [1.0, 0.0, 0.0, 0.0]


def _lm_label(idx):
    # 21 hand landmarks -> a..u
    return chr(ord("a") + int(idx))


def _Rx3(a):
    c = math.cos(a)
    s = math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _Ry3(a):
    c = math.cos(a)
    s = math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _palm_R_columns_from_landmarks(lm):
    """Hand-centric basis in MediaPipe camera space; columns [x,y,z] match _extract_target."""
    w = np.array([lm[0].x, lm[0].y, lm[0].z], dtype=np.float64)
    i_mcp = np.array([lm[5].x, lm[5].y, lm[5].z], dtype=np.float64)
    m_mcp = np.array([lm[9].x, lm[9].y, lm[9].z], dtype=np.float64)
    p_mcp = np.array([lm[17].x, lm[17].y, lm[17].z], dtype=np.float64)
    x_axis = _normalize(i_mcp - p_mcp)
    y_axis = _normalize(m_mcp - w)
    if x_axis is None or y_axis is None:
        return None
    z_axis = _normalize(np.cross(x_axis, y_axis))
    if z_axis is None:
        return None
    y_axis = _normalize(np.cross(z_axis, x_axis))
    if y_axis is None:
        return None
    return np.stack([x_axis, y_axis, z_axis], axis=1)


def _draw_mediapipe_hand3d_inset(
    cv2_mod, frame, landmarks, hand_conn, inset_w, inset_h, pad
):
    """
    Renders wrist-centered 3D hand (normalized MP x,y,z) with weak perspective into top-right ROI.
    Red/Green/Orange lines: palm x / y / z from the same orthonormal basis as teleop quaternion.
    """
    h, w_img = frame.shape[:2]
    bw = int(min(inset_w, w_img - 2 * pad))
    bh = int(min(inset_h, h - 2 * pad))
    if bw < 80 or bh < 80 or len(landmarks) < 21:
        return
    x0 = int(w_img - bw - pad)
    y0 = int(pad)
    if x0 < 0 or y0 < 0:
        return

    pts = np.zeros((21, 3), dtype=np.float64)
    for i in range(21):
        pts[i, 0] = float(landmarks[i].x)
        pts[i, 1] = float(landmarks[i].y)
        pts[i, 2] = float(landmarks[i].z)
    pts -= pts[0:1]
    span = float(np.max(np.linalg.norm(pts, axis=1)))
    if span < 1e-9:
        span = 1.0
    scale_k = 0.88 / span
    pts_n = pts * scale_k

    R_hand = _palm_R_columns_from_landmarks(landmarks)
    axis_len = 0.42
    extra = []
    if R_hand is not None:
        for col in range(3):
            extra.append(R_hand[:, col] * axis_len * scale_k)
    extra_n = len(extra)
    if extra_n:
        extras = np.stack(extra, axis=0)
        p_combo = np.vstack([pts_n, extras])
    else:
        p_combo = pts_n

    # Fixed "orbit" so depth reads as 3D (not the live webcam angle).
    Rv = _Ry3(math.radians(-38.0)) @ _Rx3(math.radians(22.0))
    p3 = (Rv @ p_combo.T).T
    z0 = 1.25
    f = float(min(bw, bh)) * 0.92
    cxb = bw * 0.52
    cyb = bh * 0.48
    u = cxb + f * p3[:, 0] / (p3[:, 2] + z0)
    v = cyb + f * p3[:, 1] / (p3[:, 2] + z0)
    margin = 8
    umin, umax = float(np.min(u)), float(np.max(u))
    vmin, vmax = float(np.min(v)), float(np.max(v))
    du = max(umax - umin, 1e-6)
    dv = max(vmax - vmin, 1e-6)
    fit = min((bw - 2 * margin) / du, (bh - 2 * margin) / dv)
    uu = margin + (u - umin) * fit
    vv = margin + (v - vmin) * fit

    roi = frame[y0 : y0 + bh, x0 : x0 + bw]
    if roi.shape[0] != bh or roi.shape[1] != bw:
        return
    sub = np.full((bh, bw, 3), (36, 34, 32), dtype=np.uint8)

    if hand_conn is not None:
        for c in hand_conn:
            si = int(getattr(c, "start", c[0] if isinstance(c, (tuple, list)) else 0))
            ei = int(getattr(c, "end", c[1] if isinstance(c, (tuple, list)) else 0))
            if 0 <= si < 21 and 0 <= ei < 21:
                p0 = (int(uu[si]), int(vv[si]))
                p1 = (int(uu[ei]), int(vv[ei]))
                cv2_mod.line(sub, p0, p1, (88, 210, 88), 2, cv2_mod.LINE_AA)

    for i in range(21):
        cv2_mod.circle(
            sub, (int(uu[i]), int(vv[i])), 3, (60, 230, 255), -1, cv2_mod.LINE_AA
        )
    cv2_mod.circle(
        sub, (int(uu[0]), int(vv[0])), 5, (100, 100, 255), -1, cv2_mod.LINE_AA
    )

    wrist = (int(uu[0]), int(vv[0]))
    axis_colors = [(40, 40, 255), (80, 255, 80), (0, 140, 255)]  # BGR: x, y, z palm
    base = 21
    for i in range(extra_n):
        tip = (int(uu[base + i]), int(vv[base + i]))
        cv2_mod.line(sub, wrist, tip, axis_colors[i], 2, cv2_mod.LINE_AA)

    cv2_mod.putText(
        sub,
        "MP 3D (raw z)",
        (6, 18),
        cv2_mod.FONT_HERSHEY_SIMPLEX,
        0.48,
        (220, 220, 230),
        1,
        cv2_mod.LINE_AA,
    )
    cv2_mod.putText(
        sub,
        "palm: B=x G=y O=z",
        (6, 36),
        cv2_mod.FONT_HERSHEY_SIMPLEX,
        0.42,
        (180, 180, 190),
        1,
        cv2_mod.LINE_AA,
    )
    cv2_mod.putText(
        sub,
        "vs Genesis=separate",
        (6, bh - 10),
        cv2_mod.FONT_HERSHEY_SIMPLEX,
        0.38,
        (140, 150, 160),
        1,
        cv2_mod.LINE_AA,
    )
    roi[:] = sub
    cv2_mod.rectangle(frame, (x0 - 1, y0 - 1), (x0 + bw, y0 + bh), (95, 95, 110), 1)


class OpenPoseHandTeleop:
    """
    Webcam hand teleop backend (OpenPose-style landmarks).
    Uses MediaPipe Hands internally for robust real-time tracking.
    """

    def __init__(self, camera_index: int = 0, hand_label: str = "right"):
        try:
            import cv2  # type: ignore
            import mediapipe as mp  # type: ignore
        except Exception as e:
            raise RuntimeError(
                "Camera teleop requires mediapipe + opencv. "
                "Install with: pip install mediapipe opencv-python"
            ) from e

        self.cv2 = cv2
        self.mp = mp
        self.hand_label = hand_label.lower().strip()
        if self.hand_label not in ("left", "right"):
            raise ValueError("--teleop-hand must be left or right")

        self.cap = cv2.VideoCapture(camera_index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera index {camera_index}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
        self.use_legacy_solutions = bool(hasattr(mp, "solutions"))
        self.drawer = None
        self.hand_conn = None

        if self.use_legacy_solutions:
            self.hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=2,
                model_complexity=1,
                min_detection_confidence=0.55,
                min_tracking_confidence=0.5,
            )
            self.drawer = mp.solutions.drawing_utils
            self.hand_conn = mp.solutions.hands.HAND_CONNECTIONS
        else:
            # New MediaPipe (tasks-only package) fallback.
            from mediapipe.tasks import python as mp_python  # type: ignore
            from mediapipe.tasks.python import vision as mp_vision  # type: ignore

            model_path = self._ensure_hand_task_model()
            base_options = mp_python.BaseOptions(model_asset_path=model_path)
            options = mp_vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=mp_vision.RunningMode.IMAGE,
                num_hands=2,
                min_hand_detection_confidence=0.55,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self.hands = mp_vision.HandLandmarker.create_from_options(options)
            self.hand_conn = mp_vision.HandLandmarksConnections.HAND_CONNECTIONS
            self._mp_vision = mp_vision

    def _ensure_hand_task_model(self) -> str:
        import os
        import urllib.request

        model_dir = os.path.join(os.path.expanduser("~"), ".cache", "unisis")
        os.makedirs(model_dir, exist_ok=True)
        model_path = os.path.join(model_dir, "hand_landmarker.task")
        if os.path.exists(model_path):
            return model_path
        url = (
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
            "hand_landmarker/float16/1/hand_landmarker.task"
        )
        try:
            print(f"[INFO] Downloading hand model to {model_path}")
            urllib.request.urlretrieve(url, model_path)
        except Exception as e:
            raise RuntimeError(
                "MediaPipe tasks backend requires hand_landmarker.task model.\n"
                f"Failed to download from: {url}\n"
                f"Please download manually and place at: {model_path}"
            ) from e
        return model_path

    def _draw_landmarks_tasks(self, frame, landmarks):
        h, w = frame.shape[:2]
        color = (0, 255, 0)
        for lm in landmarks:
            x = int(_clamp(lm.x, 0.0, 1.0) * w)
            y = int(_clamp(lm.y, 0.0, 1.0) * h)
            self.cv2.circle(frame, (x, y), 2, color, -1)
        if self.hand_conn is not None:
            for c in self.hand_conn:
                si = int(
                    getattr(c, "start", c[0] if isinstance(c, (tuple, list)) else 0)
                )
                ei = int(getattr(c, "end", c[1] if isinstance(c, (tuple, list)) else 0))
                if 0 <= si < len(landmarks) and 0 <= ei < len(landmarks):
                    p0 = landmarks[si]
                    p1 = landmarks[ei]
                    x0 = int(_clamp(p0.x, 0.0, 1.0) * w)
                    y0 = int(_clamp(p0.y, 0.0, 1.0) * h)
                    x1 = int(_clamp(p1.x, 0.0, 1.0) * w)
                    y1 = int(_clamp(p1.y, 0.0, 1.0) * h)
                    self.cv2.line(frame, (x0, y0), (x1, y1), (120, 220, 120), 1)

    def close(self):
        try:
            self.hands.close()
        except Exception:
            pass
        try:
            self.cap.release()
        except Exception:
            pass
        try:
            self.cv2.destroyAllWindows()
        except Exception:
            pass

    def _extract_target(self, lm):
        w = np.array([lm[0].x, lm[0].y, lm[0].z], dtype=np.float64)
        i_mcp = np.array([lm[5].x, lm[5].y, lm[5].z], dtype=np.float64)
        m_mcp = np.array([lm[9].x, lm[9].y, lm[9].z], dtype=np.float64)
        p_mcp = np.array([lm[17].x, lm[17].y, lm[17].z], dtype=np.float64)
        palm = (w + i_mcp + m_mcp + p_mcp) * 0.25

        # Full 3D palm orientation from four stable palm points:
        # a(0)=wrist, f(5)=index MCP, j(9)=middle MCP, r(17)=pinky MCP
        # x = norm(f-r), y = norm(j-a), z = norm(x x y), then re-orthonormalize y.
        x_axis = _normalize(i_mcp - p_mcp)
        y_axis = _normalize(m_mcp - w)
        if x_axis is None or y_axis is None:
            quat = [1.0, 0.0, 0.0, 0.0]
        else:
            z_axis = _normalize(np.cross(x_axis, y_axis))
            if z_axis is None:
                quat = [1.0, 0.0, 0.0, 0.0]
            else:
                y_axis = _normalize(np.cross(z_axis, x_axis))
                if y_axis is None:
                    quat = [1.0, 0.0, 0.0, 0.0]
                else:
                    R = np.stack([x_axis, y_axis, z_axis], axis=1)
                    quat = _rot_to_quat_wxyz(R)
        roll, pitch, yaw = _quat_to_euler_xyz(quat)

        # Keep a->c metric only for visual diagnostics.
        p_a = np.array([lm[0].x, lm[0].y, lm[0].z], dtype=np.float64)
        p_c = np.array([lm[2].x, lm[2].y, lm[2].z], dtype=np.float64)
        v_raw = p_c - p_a
        flip_raw = math.atan2(-float(v_raw[2]), -float(v_raw[1]))
        palm_flip_deg = float(np.degrees(flip_raw))

        def p(idx):
            return np.array([lm[idx].x, lm[idx].y, lm[idx].z], dtype=np.float64)

        def finger_curl(mcp_idx, pip_idx, dip_idx, tip_idx):
            # Use two articulation angles (PIP + DIP) for stronger, more stable curl signal.
            # Straight finger ~= 180 deg at both joints -> curl near 0.
            # Bent finger reduces those angles -> curl increases toward 1.
            mcp = p(mcp_idx)
            pip = p(pip_idx)
            dip = p(dip_idx)
            tip = p(tip_idx)
            pip_ang = _angle_deg(mcp - pip, dip - pip)
            dip_ang = _angle_deg(pip - dip, tip - dip)
            # Scale chosen to make visible motion in simulator while staying bounded.
            return _clamp(((180.0 - pip_ang) + (180.0 - dip_ang)) / 140.0, 0.0, 1.0)

        def thumb_curl(cmc_idx, mcp_idx, tip_idx):
            cmc = p(cmc_idx)
            mcp = p(mcp_idx)
            tip = p(tip_idx)
            ang = _angle_deg(cmc - mcp, tip - mcp)
            return _clamp((175.0 - ang) / 80.0, 0.0, 1.0)

        curls = {
            "FF": finger_curl(5, 6, 7, 8),
            "MF": finger_curl(9, 10, 11, 12),
            "RF": finger_curl(13, 14, 15, 16),
            "LF": finger_curl(17, 18, 19, 20),
            "TH": thumb_curl(1, 2, 4),
        }
        debug = {
            "flip_deg": palm_flip_deg,
            "flip_rad_raw": float(flip_raw),
            "point_a_idx": 0,  # a: wrist/palm-bottom
            "point_b_idx": 2,  # c: thumb root
            "dy": float(v_raw[1]),
            "dz": float(v_raw[2]),
            "mp_roll_deg": float(np.degrees(roll)),
            "mp_pitch_deg": float(np.degrees(pitch)),
            "mp_yaw_deg": float(np.degrees(yaw)),
        }
        return palm, quat, curls, debug

    def poll(self):
        ok, frame = self.cap.read()
        if not ok:
            return None
        frame = self.cv2.flip(frame, 1)
        rgb = self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB)
        chosen = None
        if self.use_legacy_solutions:
            result = self.hands.process(rgb)
            if result.multi_hand_landmarks and result.multi_handedness:
                for hand_lm, handed in zip(
                    result.multi_hand_landmarks, result.multi_handedness
                ):
                    label = handed.classification[0].label.lower()
                    if label == self.hand_label:
                        chosen = hand_lm.landmark
                        break
                if chosen is None:
                    chosen = result.multi_hand_landmarks[0].landmark
        else:
            mp_image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
            result = self.hands.detect(mp_image)
            hand_landmarks = result.hand_landmarks or []
            handedness = result.handedness or []
            if hand_landmarks:
                for i, hand_lm in enumerate(hand_landmarks):
                    label = ""
                    if i < len(handedness) and handedness[i]:
                        cat = handedness[i][0]
                        label = (getattr(cat, "category_name", "") or "").lower()
                    if label == self.hand_label:
                        chosen = hand_lm
                        break
                if chosen is None:
                    chosen = hand_landmarks[0]

        status = f"track:{self.hand_label}"
        target = None
        if chosen is not None:
            if self.use_legacy_solutions and self.drawer is not None:
                # Build a temporary object with .landmark for reuse in drawing util.
                class _LM:
                    pass

                tmp = _LM()
                tmp.landmark = chosen
                self.drawer.draw_landmarks(frame, tmp, self.hand_conn)
            else:
                self._draw_landmarks_tasks(frame, chosen)
            target = self._extract_target(chosen)
            # Label all landmarks as a,b,c... so user can point out desired points.
            h, w = frame.shape[:2]
            for i, lm_i in enumerate(chosen):
                if i >= 21:
                    break
                lx = int(_clamp(lm_i.x, 0.0, 1.0) * w)
                ly = int(_clamp(lm_i.y, 0.0, 1.0) * h)
                self.cv2.putText(
                    frame,
                    _lm_label(i),
                    (lx + 4, ly - 4),
                    self.cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (80, 220, 255),
                    1,
                    self.cv2.LINE_AA,
                )
            # Highlight the two points used for palm flip angle in red.
            if target is not None and len(target) >= 4:
                dbg = target[3]
                ia = int(dbg.get("point_a_idx", 2))
                ib = int(dbg.get("point_b_idx", 9))
                if 0 <= ia < len(chosen):
                    pa = chosen[ia]
                    xa = int(_clamp(pa.x, 0.0, 1.0) * w)
                    ya = int(_clamp(pa.y, 0.0, 1.0) * h)
                    self.cv2.circle(frame, (xa, ya), 6, (0, 0, 255), -1)
                if 0 <= ib < len(chosen):
                    pb = chosen[ib]
                    xb = int(_clamp(pb.x, 0.0, 1.0) * w)
                    yb = int(_clamp(pb.y, 0.0, 1.0) * h)
                    self.cv2.circle(frame, (xb, yb), 6, (0, 0, 255), -1)
                if 0 <= ia < len(chosen) and 0 <= ib < len(chosen):
                    self.cv2.line(frame, (xa, ya), (xb, yb), (0, 0, 255), 2)
                flip_deg = float(dbg.get("flip_deg", 0.0))
                self.cv2.putText(
                    frame,
                    f"a->c_flip_deg:{flip_deg:+.1f} ({_lm_label(ia)}-{_lm_label(ib)})",
                    (16, 58),
                    self.cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                    self.cv2.LINE_AA,
                )
                mp_roll = float(dbg.get("mp_roll_deg", 0.0))
                mp_pitch = float(dbg.get("mp_pitch_deg", 0.0))
                mp_yaw = float(dbg.get("mp_yaw_deg", 0.0))
                # Show MediaPipe absolute Euler (diagnostic only; control uses frame-transform quat).
                for line_idx, (label, val) in enumerate(
                    [("mp_R", mp_roll), ("mp_P", mp_pitch), ("mp_Y", mp_yaw)]
                ):
                    self.cv2.putText(
                        frame,
                        f"{label}: {val:+7.1f}",
                        (16, 84 + line_idx * 26),
                        self.cv2.FONT_HERSHEY_SIMPLEX,
                        0.72,
                        (0, 80, 255),
                        2,
                        self.cv2.LINE_AA,
                    )
            status += " detected"
        else:
            status += " missing"

        if chosen is not None and len(chosen) >= 21:
            _draw_mediapipe_hand3d_inset(
                self.cv2,
                frame,
                chosen,
                self.hand_conn,
                TELEOP_INSET3D_W,
                TELEOP_INSET3D_H,
                TELEOP_INSET3D_PAD,
            )

        self.cv2.putText(
            frame,
            status,
            (16, 28),
            self.cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0) if target is not None else (0, 0, 255),
            2,
            self.cv2.LINE_AA,
        )
        self.cv2.imshow("shadow_hand_openpose_teleop", frame)
        self.cv2.waitKey(1)
        return target


def _teleop_joint_targets(joint_names, q_ref, curls, curl_gain=1.0, curl_offset=0.0):
    q = list(q_ref)
    for i, name in enumerate(joint_names):
        finger = name[:2] if len(name) >= 2 else ""
        if finger not in ("FF", "MF", "RF", "LF", "TH"):
            # Keep non-finger joints unchanged.
            continue
        neutral, amp = _finger_teleop_open_amplitude(name)
        c_raw = float(curls.get(finger, 0.0))
        c = _clamp((c_raw - float(curl_offset)) * float(curl_gain), 0.0, 1.0)
        if name in FINGER_ABDUCT_NAMES:
            q[i] = neutral + 0.15 * amp * (c - 0.5)
        else:
            q[i] = neutral + amp * c
    return q


def _apply_hand_joints(entity, q, dof_idx):
    # Dual-path update: hard-set for immediate visible response, plus controller target for stability.
    # This avoids cases where pose sync dominates and finger motion appears frozen.
    try:
        entity.set_dofs_position(q, dof_idx)
    except Exception:
        pass
    entity.control_joint_positions(q, dof_idx)


def main():
    parser = argparse.ArgumentParser(description="Shadow Dexterous Hand Unisis example")
    parser.add_argument("-v", "--vis", action="store_true", help="Show viewer")
    parser.add_argument("-c", "--cpu", action="store_true", help="Use CPU")
    parser.add_argument(
        "--no-client",
        dest="client",
        action="store_false",
        default=True,
        help="Disable Unity sync",
    )
    parser.add_argument(
        "--no-ik",
        dest="ik",
        action="store_false",
        default=True,
        help="Do not show red IK cube and do not perform wrist inverse kinematics",
    )
    parser.add_argument(
        "--openpose-teleop",
        action="store_true",
        help="Use webcam hand landmarks to teleoperate hand pose and fingers",
    )
    parser.add_argument(
        "--teleop-hand",
        choices=("left", "right"),
        default="right",
        help="Which hand to track from webcam in teleop mode",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="Webcam index for teleop mode",
    )
    parser.add_argument(
        "--teleop-fingers-only",
        dest="teleop_full_pose",
        action="store_false",
        default=True,
        help="In teleop mode, disable whole-hand position/orientation and only drive fingers",
    )
    parser.add_argument(
        "--teleop-curl-gain",
        type=float,
        default=1.35,
        help="Finger curl gain in teleop (higher means stronger bend response)",
    )
    parser.add_argument(
        "--teleop-curl-offset",
        type=float,
        default=0.08,
        help="Finger curl deadzone offset in teleop (higher means straighter open hand)",
    )
    args = parser.parse_args()

    cfg = load_default()
    use_cpu = bool(args.cpu)
    if (not use_cpu) and sys.platform == "darwin":
        # Genesis+Metal may fail with some torch builds on macOS
        # (e.g. Unsupported device_type: 8). Fall back to CPU by default.
        print(
            "[WARNING] macOS detected: forcing CPU backend for stability. "
            "Use --cpu explicitly to silence this warning."
        )
        use_cpu = True
    sim = Unisis(
        backend="genesis",
        service=cfg["service"] if args.client else None,
        device=Device.CPU if use_cpu else Device.GPU,
    )
    sim.initialize()
    sim.start_sync()

    sim.add_entity({"type": "plane", "position": [0, 0, 0]})
    # Keep the hand visibly above the ground plane.
    # With large HAND_SCALE, z=0 can bury most geometry under the floor.
    HAND_BASE_HEIGHT = TELEOP_HAND_BASE_HEIGHT_SCALE * HAND_SCALE
    teleop_mode = bool(args.openpose_teleop)
    hand_root_z = float(HAND_BASE_HEIGHT) * (
        float(TELEOP_HAND_FLOAT_Z_MULT) if teleop_mode else 1.0
    )
    teleop_fixed_hand_pos = [0.0, 0.0, float(hand_root_z)]
    if teleop_mode and TELEOP_LOCK_HAND_WORLD:
        if TELEOP_FIXED_HAND_WORLD_XYZ is not None:
            teleop_fixed_hand_pos = [float(x) for x in TELEOP_FIXED_HAND_WORLD_XYZ[:3]]
    entity_spawn_pos = (
        list(teleop_fixed_hand_pos)
        if (teleop_mode and TELEOP_LOCK_HAND_WORLD)
        else [0.0, 0.0, float(hand_root_z)]
    )
    entity = sim.add_entity(
        {
            "type": "urdf",
            "file": resolve_asset_path_preset("shadow_hand", project_root=_root),
            "position": entity_spawn_pos,
            "rotation": [1.0, 0.0, 0.0, 0.0],
            "prioritize_urdf_material": True,
            # Keep hand fixed-base in both modes; teleop updates pose/joints explicitly.
            "fixed": True,
            "merge_fixed_links": False,
            "scale": HAND_SCALE,
        }
    )

    target_entity = None
    if args.ik and not teleop_mode:
        target_entity = sim.add_entity(
            {
                "type": "box",
                "size": [0.015 * HAND_SCALE, 0.015 * HAND_SCALE, 0.015 * HAND_SCALE],
                "position": [
                    TARGET_DISTANCE_X * HAND_SCALE,
                    0.0,
                    HAND_BASE_HEIGHT
                    + (TARGET_Z_OFFSET_LOW + TARGET_Z_OFFSET_HIGH) * 0.5 * HAND_SCALE,
                ],
                "gravity_compensation": 1.0,
                "surface_color": [0.9, 0.2, 0.2],
                "collision": False,
                "tags": ["hidden"],
            }
        )

    if teleop_mode:
        _phi = math.radians(-90.0 + float(TELEOP_CAMERA_YAW_DEG))
        if TELEOP_LOCK_HAND_WORLD:
            _fx, _fy, _fz = teleop_fixed_hand_pos
            _d = float(TELEOP_FIXED_CAM_DIST)
            cam_pos = (
                _fx + _d * math.cos(_phi),
                _fy + _d * math.sin(_phi),
                _fz + float(TELEOP_CAMERA_EYE_Z_OFFSET),
            )
            cam_look = (float(_fx), float(_fy), float(_fz))
        else:
            # Front view, camera height = hand entity Z (Genesis Z-up).
            _cam_z_ref = HAND_BASE_HEIGHT + TELEOP_CAMERA_POS[2]
            _look_z_ref = (
                HAND_BASE_HEIGHT * TELEOP_Z_CENTER_SCALE + TELEOP_CAMERA_LOOK_Z_OFFSET
            )
            _ox, _oy = TELEOP_CAMERA_POS[0], TELEOP_CAMERA_POS[1]
            _oz = _cam_z_ref - _look_z_ref
            _teleop_cam_dist = math.sqrt(_ox * _ox + _oy * _oy + _oz * _oz) * float(
                TELEOP_CAMERA_DIST_MULT
            )
            z_eye = hand_root_z
            cam_pos = (
                _teleop_cam_dist * math.cos(_phi),
                _teleop_cam_dist * math.sin(_phi),
                z_eye + float(TELEOP_CAMERA_EYE_Z_OFFSET),
            )
            cam_look = (0.0, 0.0, z_eye)
    else:
        cam_pos = (0.9 * HAND_SCALE, -0.9 * HAND_SCALE, 0.5 * HAND_SCALE)
        cam_look = (0.0, 0.0, 0.03 * HAND_SCALE)

    _scene_gravity = (
        (0.0, 0.0, 0.0) if teleop_mode else (0.0, 0.0, -9.81)
    )  # teleop: no gravity so fixed-base hand does not sag / drift from g

    sim.create_scene(
        auto_build=False,
        camera=CameraConfig(
            camera_pos=cam_pos,
            camera_lookat=cam_look,
            camera_fov=TELEOP_CAMERA_FOV,
            max_FPS=60,
        ),
        sim_options=SimOptionsConfig(dt=SIM_DT, gravity=_scene_gravity),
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
    sim.build_scene(sync_entity_pose=True)

    # Set shadow hand silver tag for Unity material mapping
    sim.register_entity_tags(entity, ["silver"])

    if entity.get_joint_count() == 0:
        print("[ERROR] Shadow Hand has no joints")
        return

    dof_idx = entity.get_joint_indices(FINGER_JOINT_NAMES)
    if not dof_idx or len(dof_idx) < 5:
        print("[WARNING] Some finger joints not found, using all revolute joints")
        all_names = []
        for i in range(entity.get_joint_count()):
            try:
                name = entity.get_joint_name(i)
                if name:
                    all_names.append(name)
            except Exception:
                pass
        dof_idx = entity.get_joint_indices(all_names) if all_names else []
        n_control = len(dof_idx)
    else:
        n_control = len(dof_idx)

    if not dof_idx:
        print("[ERROR] No joints to control")
        return

    controlled_joint_names = []
    for i, idx in enumerate(dof_idx):
        name = ""
        try:
            name = entity.get_joint_name(int(idx)) or ""
        except Exception:
            pass
        if not name and i < len(FINGER_JOINT_NAMES):
            name = FINGER_JOINT_NAMES[i]
        controlled_joint_names.append(name)

    try:
        entity.set_joint_gains([800.0] * n_control, [80.0] * n_control, dof_idx)
    except Exception:
        pass

    # Each finger joint has its own neutral position and amplitude by type, retrieved by name in loop
    q0 = [0.0] * n_control
    for i in range(n_control):
        jn = controlled_joint_names[i] if i < len(controlled_joint_names) else ""
        if not jn and i < len(FINGER_JOINT_NAMES):
            jn = FINGER_JOINT_NAMES[i]
        n, _ = _finger_neutral_amplitude(jn)
        q0[i] = n

    use_ik = (not teleop_mode) and args.ik and target_entity is not None
    wrist_dof_idx = []
    try:
        entity.get_link(SHADOW_HAND_EE_LINK)
        wrist_dof_idx = entity.get_joint_indices(WRIST_JOINT_NAMES)
    except Exception:
        pass
    if use_ik and (not wrist_dof_idx or len(wrist_dof_idx) < 2):
        use_ik = False
        print(
            "[WARNING] Wrist joints or ee_link not found, IK disabled, only show red cube."
        )
    n_wrist = len(wrist_dof_idx) if wrist_dof_idx else 0
    wrist_pose_fallback = [0.0, 0.0]
    if use_ik and n_wrist >= 2:
        try:
            entity.set_joint_gains([800.0] * n_wrist, [80.0] * n_wrist, wrist_dof_idx)
        except Exception:
            pass

    if teleop_mode:
        teleop_pose_mode = "full-pose" if args.teleop_full_pose else "fingers-only"
        print(
            f"[INFO] Shadow Hand OpenPose teleop: camera={args.camera_index}, "
            f"hand={args.teleop_hand}, mode={teleop_pose_mode}, "
            f"curl_gain={args.teleop_curl_gain:.2f}, curl_offset={args.teleop_curl_offset:.2f}. Ctrl+C to exit."
        )
    elif use_ik:
        print(
            "[INFO] Shadow Hand demo: red IK cube + wrist inverse kinematics + five-finger wave. Ctrl+C to exit."
        )
    else:
        print("[INFO] Shadow Hand demo: five-finger wave. Ctrl+C to exit.")

    teleop = None
    teleop_last_target = None
    teleop_last_poll_t = 0.0
    teleop_debug_last_t = 0.0
    teleop_poll_count = 0
    teleop_detect_count = 0
    teleop_miss_count = 0
    teleop_ref_palm = None
    teleop_ref_quat = None
    teleop_ref_sim_quat = [1.0, 0.0, 0.0, 0.0]
    # Must NOT use hand_root_z * TELEOP_Z_CENTER_SCALE: that re-scales the whole root and
    # yanks the entity from hand_root_z down to ~1/3 height. Keep same offset vs HAND_BASE_HEIGHT
    # as the pre-float design: center = root_z + H*(scale-1).
    if teleop_mode and TELEOP_LOCK_HAND_WORLD:
        teleop_z_center = float(teleop_fixed_hand_pos[2])
        teleop_ref_pos = list(teleop_fixed_hand_pos)
        smoothed_pos = list(teleop_fixed_hand_pos)
    else:
        teleop_z_center = (
            float(hand_root_z) + HAND_BASE_HEIGHT * (TELEOP_Z_CENTER_SCALE - 1.0)
            if teleop_mode
            else HAND_BASE_HEIGHT * TELEOP_Z_CENTER_SCALE
        )
        teleop_ref_pos = [0.0, 0.0, teleop_z_center]
        smoothed_pos = [0.0, 0.0, teleop_z_center]
    smoothed_quat = [1.0, 0.0, 0.0, 0.0]
    smoothed_q = list(q0)
    if teleop_mode:
        teleop = OpenPoseHandTeleop(
            camera_index=args.camera_index,
            hand_label=args.teleop_hand,
        )

    step_count = 0
    try:
        while True:
            t = step_count * SIM_DT
            if teleop_mode and teleop is not None:
                now = time.perf_counter()
                if now - teleop_last_poll_t >= 1.0 / TELEOP_CAMERA_HZ:
                    teleop_last_poll_t = now
                    out = teleop.poll()
                    teleop_poll_count += 1
                    if out is not None:
                        teleop_last_target = out
                        teleop_detect_count += 1
                    else:
                        teleop_miss_count += 1

                if teleop_last_target is not None:
                    palm, quat, curls, teleop_dbg = teleop_last_target
                    if args.teleop_full_pose:
                        if teleop_ref_palm is None:
                            teleop_ref_palm = np.asarray(palm, dtype=np.float64).copy()
                        if teleop_ref_quat is None:
                            teleop_ref_quat = list(quat)
                            teleop_ref_sim_quat = list(smoothed_quat)
                        # Keep quaternion sign continuity to avoid sudden 180deg flips.
                        if (
                            float(np.dot(np.asarray(quat), np.asarray(teleop_ref_quat)))
                            < 0.0
                        ):
                            quat = [
                                -float(quat[0]),
                                -float(quat[1]),
                                -float(quat[2]),
                                -float(quat[3]),
                            ]
                        if TELEOP_LOCK_HAND_WORLD:
                            smoothed_pos = list(teleop_fixed_hand_pos)
                        else:
                            dp = np.asarray(palm, dtype=np.float64) - teleop_ref_palm
                            # Relative mapping around a stable anchor to avoid jump/fly-away.
                            p = [
                                teleop_ref_pos[0] + (-float(dp[2])) * TELEOP_GAIN_X,
                                teleop_ref_pos[1] + (-float(dp[0])) * TELEOP_GAIN_Y,
                                teleop_ref_pos[2] + (-float(dp[1])) * TELEOP_GAIN_Z,
                            ]
                            # Lock lateral axes so the hand does not fly left/right out of frame.
                            # Keep only vertical Z behavior.
                            if TELEOP_LOCK_LATERAL:
                                p[0] = teleop_ref_pos[0]
                                p[1] = teleop_ref_pos[1]
                            # Workspace clamp
                            p[0] = _clamp(p[0], -0.40, 0.40)
                            p[1] = _clamp(p[1], -0.45, 0.45)
                            p[2] = _clamp(
                                p[2],
                                teleop_z_center - TELEOP_Z_RANGE_DOWN,
                                teleop_z_center + TELEOP_Z_RANGE_UP,
                            )
                            # Per-frame speed clamp to suppress sudden jumps on re-detection.
                            d = np.asarray(p, dtype=np.float64) - np.asarray(
                                smoothed_pos, dtype=np.float64
                            )
                            dn = float(np.linalg.norm(d))
                            if dn > TELEOP_MAX_STEP_PER_FRAME and dn > 1e-9:
                                p = (
                                    np.asarray(smoothed_pos, dtype=np.float64)
                                    + d * (TELEOP_MAX_STEP_PER_FRAME / dn)
                                ).tolist()
                            smoothed_pos = (
                                (1.0 - POSE_ALPHA)
                                * np.asarray(smoothed_pos, dtype=np.float64)
                                + POSE_ALPHA * np.asarray(p, dtype=np.float64)
                            ).tolist()
                        # Relative rotation in MediaPipe frame.
                        q_rel_mp = _quat_mul(quat, _quat_inverse(teleop_ref_quat))
                        # Transform to Genesis world frame via T = R_x(+90°).
                        # q_T = [√2/2, +sign*(+√2/2), 0, 0]
                        # Flip TELEOP_FRAME_X_SIGN to -1 if forearm rotation direction is wrong.
                        _qt = [_INV_SQRT2, TELEOP_FRAME_X_SIGN * _INV_SQRT2, 0.0, 0.0]
                        _qt_inv = [
                            _INV_SQRT2,
                            TELEOP_FRAME_X_SIGN * (-_INV_SQRT2),
                            0.0,
                            0.0,
                        ]
                        q_rel = _quat_mul(_qt, _quat_mul(q_rel_mp, _qt_inv))
                        # Optional global gain on relative pose (1.0 = raw).
                        if TELEOP_POSE_GAIN != 1.0:
                            q_rel = _nlerp_quat(
                                [1.0, 0.0, 0.0, 0.0], q_rel, TELEOP_POSE_GAIN
                            )
                        q_target = _quat_mul(q_rel, teleop_ref_sim_quat)
                        smoothed_quat = _nlerp_quat(smoothed_quat, q_target, POSE_ALPHA)
                        entity.set_position(smoothed_pos)
                        q_set = list(smoothed_quat)
                        if TELEOP_SWAP_QUAT_XY:
                            q_set = [q_set[0], q_set[2], q_set[1], q_set[3]]
                        entity.set_rotation(q_set)
                        entity.sync_to_backend()

                    q = _teleop_joint_targets(
                        controlled_joint_names,
                        q0,
                        curls,
                        curl_gain=args.teleop_curl_gain,
                        curl_offset=args.teleop_curl_offset,
                    )
                    smoothed_q = (
                        (1.0 - JOINT_ALPHA) * np.asarray(smoothed_q, dtype=np.float64)
                        + JOINT_ALPHA * np.asarray(q, dtype=np.float64)
                    ).tolist()
                    _apply_hand_joints(entity, smoothed_q, dof_idx)
                    if TELEOP_LOCK_HAND_WORLD and not args.teleop_full_pose:
                        entity.set_position(teleop_fixed_hand_pos)
                        entity.sync_to_backend()
                    if now - teleop_debug_last_t >= 1.0:
                        teleop_debug_last_t = now
                        q_now = None
                        try:
                            q_now = (
                                np.asarray(
                                    entity.get_dof_positions(dof_idx), dtype=np.float64
                                )
                                .flatten()
                                .tolist()
                            )
                        except Exception:
                            q_now = None
                        q_t = smoothed_q[:4]
                        q_c = q_now[:4] if q_now is not None else []
                        print(
                            "[TELEOP] "
                            f"poll={teleop_poll_count} det={teleop_detect_count} miss={teleop_miss_count} "
                            f"mode={'full' if args.teleop_full_pose else 'fingers'} "
                            f"mp_r/p/y={float(teleop_dbg.get('mp_roll_deg', 0.0)):+.1f}/"
                            f"{float(teleop_dbg.get('mp_pitch_deg', 0.0)):+.1f}/"
                            f"{float(teleop_dbg.get('mp_yaw_deg', 0.0)):+.1f} "
                            f"frame_sign={TELEOP_FRAME_X_SIGN:+.0f} "
                            f"curl(FF/MF/RF/LF/TH)="
                            f"{curls['FF']:.2f}/{curls['MF']:.2f}/{curls['RF']:.2f}/{curls['LF']:.2f}/{curls['TH']:.2f} "
                            f"ctrl_dofs={len(dof_idx)} "
                            f"q_tgt4={[round(v, 3) for v in q_t]} "
                            f"q_cur4={[round(v, 3) for v in q_c] if q_c else 'n/a'} "
                            "pose_sync=frame_transform"
                        )
                elif now - teleop_debug_last_t >= 1.0:
                    teleop_debug_last_t = now
                    print(
                        "[TELEOP] no target yet; "
                        f"poll={teleop_poll_count} det={teleop_detect_count} miss={teleop_miss_count}. "
                        "Check camera window/hand visibility."
                    )
                if TELEOP_LOCK_HAND_WORLD and teleop_last_target is None:
                    entity.set_position(teleop_fixed_hand_pos)
                    entity.sync_to_backend()
            else:
                q = list(q0)
                for i in range(min(n_control, len(FINGER_JOINT_NAMES))):
                    name = (
                        controlled_joint_names[i]
                        if i < len(controlled_joint_names)
                        else FINGER_JOINT_NAMES[i]
                    )
                    neutral, amp = _finger_neutral_amplitude(name)
                    phase = i * 0.4
                    q[i] = neutral + amp * math.sin(FINGER_OMEGA * t + phase)

            # As long as there's a red cube, update its position and sync every step to ensure cube moves (doesn't depend on IK availability)
            if (not teleop_mode) and target_entity is not None:
                z_frac = 0.5 + 0.5 * math.sin(TARGET_OMEGA * t - math.pi / 2)
                target_z = (
                    HAND_BASE_HEIGHT
                    + (
                        TARGET_Z_OFFSET_LOW
                        + (TARGET_Z_OFFSET_HIGH - TARGET_Z_OFFSET_LOW) * z_frac
                    )
                    * HAND_SCALE
                )
                target_pos = [
                    TARGET_DISTANCE_X * HAND_SCALE,
                    TARGET_AMP_Y * HAND_SCALE * math.sin(TARGET_OMEGA * t),
                    target_z,
                ]
                target_entity.set_position(target_pos)
                target_entity.set_velocity([0.0, 0.0, 0.0])
                target_entity.sync_to_backend()

            if use_ik and target_entity is not None and n_wrist >= 2:
                try:
                    current_full = entity.get_dof_positions(None)
                    current_full = (
                        np.asarray(current_full).flatten()
                        if current_full is not None
                        else np.zeros(entity.get_joint_count())
                    )
                    n_total = len(current_full)
                    init_q = current_full.reshape(1, n_total).astype(np.float64)
                    result = entity.inverse_kinematics(
                        target_pos,
                        SHADOW_HAND_EE_LINK,
                        dofs_idx_local=list(wrist_dof_idx),
                        init_qpos=init_q,
                    )
                    q_full = np.asarray(result[0], dtype=np.float64).flatten()
                    if len(q_full) >= n_total:
                        q_wrist = [float(q_full[i]) for i in wrist_dof_idx]
                    elif len(q_full) >= n_wrist:
                        q_wrist = q_full[:n_wrist].tolist()
                    else:
                        q_wrist = wrist_pose_fallback
                    entity.control_joint_positions(q_wrist, wrist_dof_idx)
                except Exception as e:
                    if step_count % 500 == 0:
                        print(f"[WARNING] IK failed: {e}")
                    entity.control_joint_positions(wrist_pose_fallback, wrist_dof_idx)

            if not teleop_mode:
                _apply_hand_joints(entity, q, dof_idx)
            sim.step()
            step_count += 1
            time.sleep(SIM_DT)
    except KeyboardInterrupt:
        print("Interrupted")
    finally:
        if teleop is not None:
            teleop.close()
        sim.stop_sync()
        sim.close_scene()
        print("Done.")


if __name__ == "__main__":
    main()
