"""
LeRobotDataset v3 feature schema helpers for Unisis standard recording.

Camera contract (SmolVLA / official SO100 pick-place style):
  - Short keys in the collector: ``top`` / ``front`` / ``wrist`` / ...
  - Full feature keys on disk: ``observation.images.<short>``
  - Never use ``observation.image`` / ``observation.wrist_image`` / empty suffixes.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

# Official-style 6-DoF arm + gripper (SO100/SO101 LeRobot naming).
SO101_STATE_NAMES: Tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
SO101_ACTION_NAMES: Tuple[str, ...] = SO101_STATE_NAMES

# Recommended camera short-keys for VLA pick-place (map as needed per scene).
DEFAULT_VLA_CAMERA_KEYS: Tuple[str, ...] = ("top", "wrist")

_IMAGE_FEATURE_PREFIX = "observation.images."

# Explicitly banned aliases that break LeRobot / SmolVLA loaders.
_FORBIDDEN_CAMERA_KEYS = frozenset(
    {
        "",
        "observation.image",
        "observation.images.",
        "observation.wrist_image",
        "image",
        "wrist_image",
        "images",
    }
)


def normalize_camera_key(key: str) -> str:
    """Return the short camera key used under ``observation.images.<key>``.

    Accepts either ``top`` or ``observation.images.top``.
    """
    if not isinstance(key, str):
        raise TypeError(f"camera key must be str, got {type(key)!r}")
    raw = key.strip()
    if raw in _FORBIDDEN_CAMERA_KEYS:
        raise ValueError(
            f"Invalid camera key {key!r}. Use short names like 'top'/'wrist' "
            f"(features become 'observation.images.<name>')."
        )
    if raw.startswith(_IMAGE_FEATURE_PREFIX):
        short = raw[len(_IMAGE_FEATURE_PREFIX) :]
    else:
        short = raw
    if (
        not short
        or short in _FORBIDDEN_CAMERA_KEYS
        or short.startswith(".")
        or short.endswith(".")
        or "/" in short
        or " " in short
    ):
        raise ValueError(
            f"Invalid camera key {key!r}. Expected a non-empty short name "
            f"(e.g. 'top', 'wrist', 'front'), not a truncated "
            f"'observation.images.' prefix."
        )
    if short.startswith("observation."):
        raise ValueError(
            f"Invalid camera key {key!r}. Do not pass nested observation.* "
            f"aliases; use the short camera name only."
        )
    return short


def normalize_camera_keys(keys: Iterable[str]) -> Tuple[str, ...]:
    """Normalize and de-duplicate camera keys (order preserved)."""
    out: list[str] = []
    seen: set[str] = set()
    for key in keys:
        short = normalize_camera_key(key)
        if short in seen:
            raise ValueError(f"Duplicate camera key after normalize: {short!r}")
        seen.add(short)
        out.append(short)
    if not out:
        raise ValueError("At least one camera key is required for standard recording.")
    return tuple(out)


def image_feature_key(short_key: str) -> str:
    """Full LeRobot feature key for a short camera name."""
    return f"{_IMAGE_FEATURE_PREFIX}{normalize_camera_key(short_key)}"


def build_lerobot_features(
    *,
    state_names: Sequence[str],
    action_names: Optional[Sequence[str]] = None,
    camera_keys: Sequence[str] = DEFAULT_VLA_CAMERA_KEYS,
    image_height: int = 480,
    image_width: int = 640,
    use_videos: bool = True,
    fps: Optional[int] = None,
) -> Dict[str, Dict[str, Any]]:
    """Build a LeRobotDataset ``features`` dict (v3 / SmolVLA compatible).

    Args:
        state_names: Joint / proprio names for ``observation.state``.
        action_names: Names for ``action`` (defaults to ``state_names``).
        camera_keys: Short camera names (``top``, ``wrist``, …).
        image_height / image_width: RGB frame size (H, W).
        use_videos: ``True`` → dtype ``video`` (train-ready mp4); else ``image``.
        fps: Optional per-feature fps annotation (LeRobot v3 often stores this).
    """
    if not state_names:
        raise ValueError("state_names must be non-empty")
    action_names = list(action_names) if action_names is not None else list(state_names)
    if len(action_names) != len(state_names):
        # Allow mismatch only if caller is explicit; still require non-empty.
        if not action_names:
            raise ValueError("action_names must be non-empty")

    cams = normalize_camera_keys(camera_keys)
    if int(image_height) <= 0 or int(image_width) <= 0:
        raise ValueError("image_height and image_width must be positive")

    def _vector_feature(names: Sequence[str]) -> Dict[str, Any]:
        feat: Dict[str, Any] = {
            "dtype": "float32",
            "shape": (len(names),),
            "names": list(names),
        }
        if fps is not None:
            feat["fps"] = int(fps)
        return feat

    features: Dict[str, Dict[str, Any]] = {
        "observation.state": _vector_feature(state_names),
        "action": _vector_feature(action_names),
    }

    for short in cams:
        img: Dict[str, Any] = {
            "dtype": "video" if use_videos else "image",
            "shape": (int(image_height), int(image_width), 3),
            "names": ["height", "width", "channels"],
        }
        if fps is not None:
            img["info"] = {
                "video.fps": float(fps),
                "video.height": int(image_height),
                "video.width": int(image_width),
                "video.channels": 3,
                "video.is_depth_map": False,
                "has_audio": False,
            }
        features[image_feature_key(short)] = img

    return features


def build_so101_vla_features(
    *,
    camera_keys: Sequence[str] = DEFAULT_VLA_CAMERA_KEYS,
    image_height: int = 480,
    image_width: int = 640,
    use_videos: bool = True,
    fps: int = 30,
) -> Dict[str, Dict[str, Any]]:
    """SO101 / SO100-style 6-D state+action + multi-camera video features."""
    return build_lerobot_features(
        state_names=SO101_STATE_NAMES,
        action_names=SO101_ACTION_NAMES,
        camera_keys=camera_keys,
        image_height=image_height,
        image_width=image_width,
        use_videos=use_videos,
        fps=fps,
    )


def validate_step_observation(
    observation: Mapping[str, Any],
    *,
    expected_camera_keys: Sequence[str],
    state_dim: Optional[int] = None,
) -> None:
    """Raise ``ValueError`` if a collector observation breaks the standard contract."""
    cams = normalize_camera_keys(expected_camera_keys)
    payload = observation.get("observation", observation)
    if not isinstance(payload, Mapping):
        raise ValueError("observation must be a mapping or contain key 'observation'")

    if state_dim is not None:
        if "state" not in payload:
            raise ValueError("observation.state missing (expected observation['state'])")
        state = payload["state"]
        try:
            n = len(state)
        except TypeError as exc:
            raise ValueError("observation.state must be a sequence") from exc
        if n != int(state_dim):
            raise ValueError(
                f"observation.state dim {n} != expected state_dim {state_dim}"
            )

    images = payload.get("images", {})
    if not isinstance(images, Mapping):
        raise ValueError("observation.images must be a mapping of short_key -> image")
    missing = [k for k in cams if k not in images]
    if missing:
        raise ValueError(
            f"Missing camera frames for keys {missing}; got {list(images.keys())}"
        )
