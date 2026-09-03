"""Offline aligned RGB-D frame replay through the MediaPipe hand boundary."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import cv2
import mediapipe as mp
import numpy as np


PALM_INDICES = (0, 5, 9, 13, 17)
FINGER_CHAINS = ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))
FINGER_CHAIN_WEIGHTS = (1.0, 1.4, 1.0, 0.8)
CARDINAL_MIN_LENGTH_RATIO = 0.45
CARDINAL_MARGIN = 1.30
NORMAL_MIN_LATERAL = 0.40
NORMAL_MARGIN = 1.25


def _palm_normal_cardinal(world_landmarks, mediapipe_label: str) -> str | None:
    """Direction the palm faces, used once the fingers foreshorten at the lens."""
    local = np.asarray([[float(p.x), -float(p.y), float(p.z)] for p in world_landmarks], dtype=float)
    if local.shape != (21, 3):
        return None
    normal = np.cross(local[5] - local[17], local[9] - local[0])
    length = float(np.linalg.norm(normal))
    if length < 1e-9:
        return None
    normal = normal / length
    if str(mediapipe_label).lower() == "right":
        normal = -normal
    lateral, vertical = float(normal[0]), float(normal[1])
    if float(np.hypot(lateral, vertical)) < NORMAL_MIN_LATERAL:
        return None
    if abs(lateral) >= abs(vertical) * NORMAL_MARGIN:
        return "right" if lateral > 0.0 else "left"
    if abs(vertical) >= abs(lateral) * NORMAL_MARGIN:
        return "up" if vertical > 0.0 else "down"
    return None


def _image_finger_cardinal(hand_landmarks) -> str | None:
    """Mirror of the live sender: knuckle-chain pointing axis in image pixels."""
    def point(index: int) -> np.ndarray:
        landmark = hand_landmarks[index]
        return np.array([float(landmark.x), float(landmark.y)], dtype=float)

    axis = np.zeros(2, dtype=float)
    for chain, weight in zip(FINGER_CHAINS, FINGER_CHAIN_WEIGHTS):
        for start, end in zip(chain, chain[1:]):
            axis += weight * (point(end) - point(start))
    axis += 0.8 * (point(9) - point(0))
    palm_width = float(np.linalg.norm(point(5) - point(17)))
    if palm_width <= 1e-6:
        return None
    axis = axis / palm_width
    horizontal, vertical = abs(float(axis[0])), abs(float(axis[1]))
    if float(np.linalg.norm(axis)) < CARDINAL_MIN_LENGTH_RATIO:
        return None
    if vertical >= horizontal * CARDINAL_MARGIN:
        return "down" if float(axis[1]) > 0.0 else "up"
    if horizontal >= vertical * CARDINAL_MARGIN:
        return "right" if float(axis[0]) > 0.0 else "left"
    return None


@dataclass(frozen=True)
class PinholeIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    depth_scale_m: float = 0.001

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> "PinholeIntrinsics":
        return cls(
            width=int(value["width"]),
            height=int(value["height"]),
            fx=float(value["fx"]),
            fy=float(value["fy"]),
            cx=float(value["cx"]),
            cy=float(value["cy"]),
            depth_scale_m=float(value.get("depth_scale_m", 0.001)),
        )

    def deproject_native(self, pixel_x: float, pixel_y: float, depth_m: float) -> np.ndarray:
        camera_x = (float(pixel_x) - self.cx) / self.fx * float(depth_m)
        camera_y = (float(pixel_y) - self.cy) / self.fy * float(depth_m)
        return np.array([-camera_x, -camera_y, float(depth_m)], dtype=float)


def _depth_at(depth: np.ndarray, x: int, y: int, scale_m: float) -> float | None:
    height, width = depth.shape
    x0, x1 = max(0, x - 1), min(width, x + 2)
    y0, y1 = max(0, y - 1), min(height, y + 2)
    samples = depth[y0:y1, x0:x1].reshape(-1)
    valid = samples[samples > 0]
    if valid.size == 0:
        return None
    return float(np.median(valid)) * float(scale_m)


def _metric_palm(hand_landmarks, depth: np.ndarray, intrinsics: PinholeIntrinsics) -> np.ndarray | None:
    points = []
    for index in PALM_INDICES:
        landmark = hand_landmarks[index]
        x = int(np.clip(round(landmark.x * (intrinsics.width - 1)), 0, intrinsics.width - 1))
        y = int(np.clip(round(landmark.y * (intrinsics.height - 1)), 0, intrinsics.height - 1))
        depth_m = _depth_at(depth, x, y, intrinsics.depth_scale_m)
        if depth_m is not None:
            points.append(intrinsics.deproject_native(x, y, depth_m))
    return None if len(points) < 2 else np.median(np.asarray(points, dtype=float), axis=0)


def replay_rgbd_frame(
    *,
    rgb_path: str | Path,
    depth_path: str | Path,
    hand_model_path: str | Path,
    intrinsics: PinholeIntrinsics,
) -> dict[str, object]:
    """Detect one RGB image and fuse its local hand geometry with aligned metric depth."""
    bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if bgr is None or depth is None:
        raise ValueError("RGB or depth fixture could not be read")
    if bgr.shape[:2] != (intrinsics.height, intrinsics.width) or depth.shape != (intrinsics.height, intrinsics.width):
        raise ValueError("RGB, depth, and intrinsics dimensions must match")
    if depth.dtype != np.uint16:
        raise ValueError("Depth fixture must be a 16-bit millimetre image")

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(hand_model_path)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.20,
        min_hand_presence_confidence=0.20,
    )
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
        result = detector.detect(mp_image)

    hands: dict[str, list[list[float]]] = {}
    cardinals: dict[str, str] = {}
    for index, world_landmarks in enumerate(result.hand_world_landmarks):
        metric_palm = _metric_palm(result.hand_landmarks[index], depth, intrinsics)
        if metric_palm is None:
            continue
        local = np.asarray([[point.x, -point.y, point.z] for point in world_landmarks], dtype=float)
        local_center = np.mean(local[list(PALM_INDICES)], axis=0)
        fused = metric_palm + local - local_center
        side = result.handedness[index][0].category_name.lower()
        hands[side] = fused.tolist()
        cardinal = _image_finger_cardinal(result.hand_landmarks[index])
        if cardinal is None:
            cardinal = _palm_normal_cardinal(world_landmarks, result.handedness[index][0].category_name)
        if cardinal is not None:
            cardinals[side] = cardinal

    return {
        "timestamp_ms": 0,
        "source": "realsense-depth",
        "hands": hands,
        "body": {},
        "control": {"vertical_offset_m": 0.0, "finger_cardinal": cardinals},
    }
