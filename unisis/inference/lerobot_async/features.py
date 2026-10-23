"""Feature schemas matching Unisis SO101 LeRobot / SmolVLA recording."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from unisis.engine.data.recording.schema import (
    SO101_ACTION_NAMES,
    SO101_STATE_NAMES,
    build_lerobot_features,
)

# Re-export for callers that only import this module.
__all__ = [
    "SO101_ACTION_NAMES",
    "SO101_STATE_NAMES",
    "build_so101_vla_lerobot_features",
    "pack_so101_raw_observation",
]


def build_so101_vla_lerobot_features(
    *,
    camera_keys: Sequence[str] = ("top", "wrist"),
    image_height: int = 480,
    image_width: int = 640,
) -> Dict[str, Dict[str, Any]]:
    """Dataset-style features sent to the policy server as ``RemotePolicyConfig.lerobot_features``.

    Must match the Unisis recording schema used to train the checkpoint
    (``observation.state`` 6-D + ``observation.images.<cam>``).
    """
    return build_lerobot_features(
        state_names=SO101_STATE_NAMES,
        action_names=SO101_ACTION_NAMES,
        camera_keys=tuple(camera_keys),
        image_height=int(image_height),
        image_width=int(image_width),
        use_videos=False,
        fps=None,
    )


def pack_so101_raw_observation(
    *,
    state: Sequence[float],
    images: Mapping[str, Any],
    task: Optional[str] = None,
) -> Dict[str, Any]:
    """Pack a raw observation dict accepted by LeRobot ``build_dataset_frame``.

    ``state`` is length-6 in ``SO101_STATE_NAMES`` order (radians / grip width as recorded).
    ``images`` maps short camera keys (``top``, ``wrist``) → HxWx3 uint8 RGB.
    """
    state_arr = np.asarray(state, dtype=np.float32).reshape(-1)
    if int(state_arr.size) != len(SO101_STATE_NAMES):
        raise ValueError(
            f"SO101 state must have {len(SO101_STATE_NAMES)} dims, got {state_arr.size}"
        )
    obs: Dict[str, Any] = {
        name: float(state_arr[i]) for i, name in enumerate(SO101_STATE_NAMES)
    }
    for key, image in images.items():
        arr = np.asarray(image)
        if arr.ndim == 4 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 3 or arr.shape[-1] not in (3, 4):
            raise ValueError(f"image {key!r} must be HxWx3, got {arr.shape}")
        if arr.shape[-1] == 4:
            arr = arr[..., :3]
        if arr.dtype != np.uint8:
            if np.issubdtype(arr.dtype, np.floating) and float(np.nanmax(arr)) <= 1.0:
                arr = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
        obs[str(key)] = np.ascontiguousarray(arr)
    if task is not None:
        obs["task"] = str(task)
    return obs


def action_tensor_to_so101_dict(action: Any) -> Dict[str, float]:
    """Map a length-6 action tensor/array to named SO101 joints."""
    import torch

    if isinstance(action, torch.Tensor):
        vec = action.detach().float().cpu().reshape(-1)
        values = [float(vec[i].item()) for i in range(min(len(SO101_ACTION_NAMES), int(vec.numel())))]
    else:
        arr = np.asarray(action, dtype=np.float32).reshape(-1)
        values = [float(arr[i]) for i in range(min(len(SO101_ACTION_NAMES), int(arr.size)))]
    if len(values) != len(SO101_ACTION_NAMES):
        raise ValueError(
            f"action must have {len(SO101_ACTION_NAMES)} dims, got {len(values)}"
        )
    return {name: values[i] for i, name in enumerate(SO101_ACTION_NAMES)}


def so101_dict_to_qpos(action: Mapping[str, float]) -> Tuple[np.ndarray, float]:
    """Split named action into arm(5,) + gripper scalar for Genesis control."""
    arm = np.asarray(
        [float(action[n]) for n in SO101_ACTION_NAMES[:5]], dtype=float
    )
    grip = float(action[SO101_ACTION_NAMES[5]])
    return arm, grip
