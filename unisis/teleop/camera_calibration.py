"""Camera calibration geometry. T_A_B maps points from frame B to frame A.

OpenCV cameras use x-right/y-down/z-forward. Distances are metres, joints radians.
No image-based adjustment of camera-to-base translation is performed here.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def _transform(rotation=None, translation=None) -> np.ndarray:
    out = np.eye(4)
    if rotation is not None:
        out[:3, :3] = rotation
    if translation is not None:
        out[:3, 3] = np.asarray(translation).reshape(3)
    return out


def urdf_fk(
    path: Path,
    joints_rad: dict[str, float],
    link: str,
    base: str = "base_link",
) -> np.ndarray:
    """URDF origin Rz(yaw)Ry(pitch)Rx(roll), then local joint rotation."""
    root = ET.parse(path).getroot()
    by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
    chain, cursor, seen = [], link, set()
    while cursor != base:
        if cursor in seen or cursor not in by_child:
            raise ValueError(f"No acyclic URDF chain {base} -> {link}")
        seen.add(cursor)
        joint = by_child[cursor]
        chain.append(joint)
        cursor = joint.find("parent").get("link")
    result = np.eye(4)
    for joint in reversed(chain):
        origin = joint.find("origin")
        xyz = np.fromstring(
            origin.get("xyz", "0 0 0") if origin is not None else "0 0 0", sep=" "
        )
        rpy = np.fromstring(
            origin.get("rpy", "0 0 0") if origin is not None else "0 0 0", sep=" "
        )
        result = result @ _transform(Rotation.from_euler("xyz", rpy).as_matrix(), xyz)
        kind = joint.get("type")
        if kind == "fixed":
            continue
        name = joint.get("name")
        if name not in joints_rad:
            raise ValueError(f"Missing measured joint {name}")
        axis_node = joint.find("axis")
        axis = np.fromstring(
            axis_node.get("xyz", "1 0 0") if axis_node is not None else "1 0 0",
            sep=" ",
        )
        axis /= np.linalg.norm(axis)
        value = float(joints_rad[name])
        if kind in ("revolute", "continuous"):
            result = result @ _transform(Rotation.from_rotvec(axis * value).as_matrix())
        elif kind == "prismatic":
            result = result @ _transform(translation=axis * value)
        else:
            raise ValueError(f"Unsupported joint type {kind}")
    return result


def canonical_corners(
    gray: np.ndarray,
    corners: np.ndarray,
    pattern: tuple[int, int] = (9, 6),
) -> np.ndarray:
    """Orient this 10x7 target by front-face winding AND square colours.

    An even x odd number of squares breaks the 180-degree colour ambiguity.
    Requires the printed top-left outer square to be black and no mirrored input.
    Reversed row/column detection order is corrected; ambiguous images rejected.
    """
    cols, rows = pattern
    if cols % 2 != 1 or rows % 2 != 0:
        raise ValueError("This colour orientation requires odd x even inner corners")
    grid = np.asarray(corners, np.float32).reshape(rows, cols, 2)
    obj = np.array([[c, r] for r in range(rows) for c in range(cols)], np.float32)
    centers = np.array(
        [[c + 0.5, r + 0.5] for r in range(rows - 1) for c in range(cols - 1)],
        np.float32,
    )
    black = np.array(
        [(c + r) % 2 == 0 for r in range(rows - 1) for c in range(cols - 1)]
    )
    candidates = []
    for reverse_rows in (False, True):
        for reverse_cols in (False, True):
            candidate = grid[::-1] if reverse_rows else grid
            candidate = candidate[:, ::-1] if reverse_cols else candidate
            dx, dy = (
                candidate[0, 1] - candidate[0, 0],
                candidate[1, 0] - candidate[0, 0],
            )
            if dx[0] * dy[1] - dx[1] * dy[0] <= 0:
                continue  # back-face or reflected coordinate convention
            h, _ = cv2.findHomography(obj, candidate.reshape(-1, 2))
            if h is None:
                continue
            pixels = cv2.perspectiveTransform(centers[:, None], h).reshape(-1, 2)
            values = cv2.remap(
                gray,
                pixels[:, 0].reshape(-1, 1),
                pixels[:, 1].reshape(-1, 1),
                cv2.INTER_LINEAR,
            ).reshape(-1)
            contrast = float(np.median(values[~black]) - np.median(values[black]))
            candidates.append(
                (contrast, np.ascontiguousarray(candidate.reshape(-1, 1, 2)))
            )
    if not candidates:
        raise ValueError("No valid front-face checkerboard winding candidate found")
    contrast, ordered = max(candidates, key=lambda item: item[0])
    if contrast < 25:
        raise ValueError(
            "Checkerboard colour orientation ambiguous; no pose accepted"
        )
    return ordered


def board_points(
    square_m: float = 0.024, pattern: tuple[int, int] = (9, 6)
) -> np.ndarray:
    points = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    points[:, :2] = np.mgrid[: pattern[0], : pattern[1]].T.reshape(-1, 2) * square_m
    return points


def board_pose(
    corners: np.ndarray,
    K: np.ndarray,
    distortion: np.ndarray,
    square_m: float = 0.024,
    pattern: tuple[int, int] = (9, 6),
) -> tuple[np.ndarray, float]:
    points = board_points(square_m, pattern=pattern)
    ok, rvec, tvec = cv2.solvePnP(
        points,
        np.asarray(corners, np.float32),
        np.asarray(K, float),
        np.asarray(distortion, float),
    )
    if not ok or float(tvec[2, 0]) <= 0:
        raise ValueError("Checkerboard PnP failed or is behind the camera")
    projected = cv2.projectPoints(
        points, rvec, tvec, np.asarray(K, float), np.asarray(distortion, float)
    )[0]
    error = float(
        np.sqrt(
            np.mean(
                np.sum(
                    (projected.reshape(-1, 2) - np.asarray(corners).reshape(-1, 2))
                    ** 2,
                    axis=1,
                )
            )
        )
    )
    return _transform(cv2.Rodrigues(rvec)[0], tvec), error


def _mean_pose(poses: list[np.ndarray]) -> np.ndarray:
    return _transform(
        Rotation.from_matrix(np.stack([p[:3, :3] for p in poses])).mean().as_matrix(),
        np.mean([p[:3, 3] for p in poses], axis=0),
    )


def pose_errors(
    poses: list[np.ndarray], reference: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    errors = [np.linalg.inv(reference) @ p for p in poses]
    return (
        np.array([np.linalg.norm(e[:3, 3]) * 1000 for e in errors]),
        np.array(
            [np.degrees(Rotation.from_matrix(e[:3, :3]).magnitude()) for e in errors]
        ),
    )


def solve_hand_eye(
    mounts: list[np.ndarray],
    boards_in_camera: list[np.ndarray],
    *,
    train_count: int,
) -> dict[str, object]:
    """Fit only training poses; held-out poses independently test fixed-board consistency.

    The 5mm / 2deg gates are explicit engineering thresholds, not an accuracy
    certificate. URDF geometry, motor zero offsets, focus, and board rigidity must
    also be validated physically. No camera config is applied by this function.
    """
    if (
        len(mounts) != len(boards_in_camera)
        or train_count < 8
        or len(mounts) - train_count < 4
    ):
        raise ValueError("Need >=8 training and >=4 held-out pose-image pairs")
    motions = []
    for i in range(train_count):
        for j in range(i):
            relative = np.linalg.inv(mounts[j]) @ mounts[i]
            vector = Rotation.from_matrix(relative[:3, :3]).as_rotvec()
            if np.linalg.norm(vector) > np.deg2rad(5):
                motions.append(vector)
    singular = (
        np.linalg.svd(np.asarray(motions), compute_uv=False)
        if motions
        else np.zeros(3)
    )
    if len(singular) < 2 or singular[1] < 0.1 or singular[1] < 0.12 * singular[0]:
        raise ValueError("Need larger rotations about at least two nonparallel axes")
    gs, cs = mounts[:train_count], boards_in_camera[:train_count]
    r, t = cv2.calibrateHandEye(
        [g[:3, :3] for g in gs],
        [g[:3, 3] for g in gs],
        [c[:3, :3] for c in cs],
        [c[:3, 3] for c in cs],
        method=cv2.CALIB_HAND_EYE_PARK,
    )
    camera = _transform(r, t)
    if not np.isfinite(camera).all():
        raise ValueError("Hand-eye solver produced non-finite values")
    boards = [g @ camera @ c for g, c in zip(mounts, boards_in_camera)]
    board = _mean_pose(boards[:train_count])
    train_t, train_r = pose_errors(boards[:train_count], board)
    hold_t, hold_r = pose_errors(boards[train_count:], board)
    passed = bool(
        max(train_t.max(), hold_t.max()) <= 5 and max(train_r.max(), hold_r.max()) <= 2
    )
    return {
        "T_mount_camera": camera,
        "T_base_board": board,
        "train_count": train_count,
        "heldout_count": len(mounts) - train_count,
        "rotation_motion_singular_values": singular,
        "training_translation_max_mm": float(train_t.max()),
        "training_rotation_max_deg": float(train_r.max()),
        "heldout_translation_max_mm": float(hold_t.max()),
        "heldout_rotation_max_deg": float(hold_r.max()),
        "geometry_gate_passed": passed,
        "status": (
            "candidate_requires_independent_projection_validation"
            if passed
            else "rejected"
        ),
    }


def external_camera_pose(
    T_base_board: np.ndarray, T_camera_board: np.ndarray
) -> np.ndarray:
    return np.asarray(T_base_board) @ np.linalg.inv(T_camera_board)


def genesis_camera_config(
    T_parent_camera: np.ndarray, fy: float, image_size: tuple[int, int] | list[int]
) -> dict[str, object]:
    """Extrinsic + centred pinhole candidate; full K/distortion need separate rectification."""
    pose = np.asarray(T_parent_camera)
    return {
        "pos": pose[:3, 3].tolist(),
        "lookat": (pose[:3, 3] + pose[:3, 2]).tolist(),
        "up": (-pose[:3, 1]).tolist(),
        "fov": math.degrees(2 * math.atan(image_size[1] / (2 * fy))),
        "res": list(image_size),
        "outputs": ["rgb"],
        "calibration_status": "extrinsic_candidate_rectification_and_validation_required",
    }


def validate_stationary_capture(
    before_deg: np.ndarray | list[float],
    after_deg: np.ndarray | list[float],
    frame_time: float,
    before_time: float,
    after_time: float,
) -> None:
    if not before_time <= frame_time <= after_time:
        raise ValueError("No fresh camera frame inside encoder read interval")
    if np.max(np.abs(np.asarray(after_deg) - np.asarray(before_deg))) > 0.3:
        raise ValueError("Arm is moving; stop and support it before capturing")


def rectified_intrinsics(
    K: np.ndarray, image_size: tuple[int, int] | list[int]
) -> np.ndarray:
    """Centred square-pixel pinhole shared by native-size real and sim images."""
    source = np.asarray(K, float)
    focal = float((source[0, 0] + source[1, 1]) / 2)
    return np.array(
        [
            [focal, 0, image_size[0] / 2],
            [0, focal, image_size[1] / 2],
            [0, 0, 1],
        ],
        float,
    )


def rectify_rgb(
    rgb: np.ndarray,
    K: np.ndarray,
    distortion: np.ndarray,
    K_rectified: np.ndarray,
) -> np.ndarray:
    return cv2.undistort(
        rgb,
        np.asarray(K, float),
        np.asarray(distortion, float),
        None,
        np.asarray(K_rectified, float),
    )
