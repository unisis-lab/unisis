"""
SmolVLA policy worker (stdin/stdout JSON) for LIBERO robosuite observations.

This is a lightweight subprocess meant to run in the smolvla310 environment.
It does NOT import libero/robosuite envs; it only runs policy inference.

Protocol (one JSON object per line on stdin):
{
  "task": "<instruction string>",
  "obs": {
    "agentview_image": {"shape":[H,W,3], "dtype":"uint8", "data_b64":"..."},
    "robot0_eye_in_hand_image": {"shape":[H,W,3], "dtype":"uint8", "data_b64":"..."},
    "robot0_eef_pos": [3],
    "robot0_eef_quat": [4],   # xyzw
    "robot0_gripper_qpos": [2]
  }
}

Response (one JSON array per line on stdout): list[float] of length 7 (OSC_POSE delta).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
from typing import Any, Dict

import numpy as np


def _quat_xyzw_to_axis_angle(q_xyzw: np.ndarray) -> np.ndarray:
    x, y, z, w = q_xyzw
    n = np.sqrt(x * x + y * y + z * z + w * w) + 1e-12
    x, y, z, w = x / n, y / n, z / n, w / n
    angle = 2.0 * np.arctan2(np.sqrt(x * x + y * y + z * z), w)
    if angle < 1e-8:
        return np.zeros((3,), dtype=np.float32)
    axis = np.array([x, y, z], dtype=np.float32)
    axis /= (np.linalg.norm(axis) + 1e-12)
    return axis * angle


def _decode_array(obj: Dict[str, Any]) -> np.ndarray:
    data = base64.b64decode(obj["data_b64"].encode("utf-8"))
    arr = np.frombuffer(data, dtype=np.dtype(obj["dtype"]))
    return arr.reshape(tuple(obj["shape"]))


def main() -> int:
    parser = argparse.ArgumentParser(description="SmolVLA policy worker (stdin/stdout).")
    parser.add_argument(
        "--model",
        default=os.environ.get("SMOLVLA_MODEL", "HuggingFaceVLA/smolvla_libero"),
        help="LeRobot SmolVLA model id",
    )
    parser.add_argument(
        "--device",
        default=os.environ.get("DEVICE", "mps"),
        help="cpu|mps (default from DEVICE env)",
    )
    parser.add_argument("--action-scale", type=float, default=float(os.environ.get("ACTION_SCALE", "0.05")))
    parser.add_argument("--pos-clip", type=float, default=float(os.environ.get("POS_CLIP", "0.05")))
    parser.add_argument("--rot-clip", type=float, default=float(os.environ.get("ROT_CLIP", "0.30")))
    args = parser.parse_args()

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

    # HuggingFace / tqdm may print "Loading ..." to stdout before our JSON protocol starts.
    # Parent only accepts JSON lines on stdout; route init spam to stderr so it lands in the demo log file.
    _real_out = sys.stdout
    sys.stdout = sys.stderr
    try:
        import torch
        from lerobot.envs.utils import preprocess_observation
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        dev = args.device.lower()
        if dev == "mps":
            if not torch.backends.mps.is_available():
                dev_t = torch.device("cpu")
            else:
                dev_t = torch.device("mps")
        else:
            dev_t = torch.device("cpu")

        policy = SmolVLAPolicy.from_pretrained(args.model).to(dev_t).eval()
        preprocess, postprocess = make_pre_post_processors(
            policy.config,
            args.model,
            preprocessor_overrides={"device_processor": {"device": str(dev_t)}},
        )
    finally:
        sys.stdout = _real_out

    def infer(payload: Dict[str, Any]) -> np.ndarray:
        obs = payload["obs"]
        task_text = payload.get("task") or ""

        agent = _decode_array(obs["agentview_image"])
        wrist = _decode_array(obs["robot0_eye_in_hand_image"])

        eef_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float32).reshape(3)
        eef_quat = np.asarray(obs["robot0_eef_quat"], dtype=np.float32).reshape(4)
        gripper_qpos = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32).reshape(2)
        axis_angle = _quat_xyzw_to_axis_angle(eef_quat)
        state8 = np.concatenate([eef_pos, axis_angle, gripper_qpos], axis=0).astype(np.float32)

        img_tensors = preprocess_observation({"pixels": {"image": agent, "image2": wrist}})
        frame_dict = {
            "observation.images.image": img_tensors["observation.images.image"],
            "observation.images.image2": img_tensors["observation.images.image2"],
            "observation.state": torch.from_numpy(state8).float().unsqueeze(0),
            "task": task_text,
        }
        batch = preprocess(frame_dict)
        # Move tensors to device
        for k, v in list(batch.items()):
            if hasattr(v, "to"):
                batch[k] = v.to(dev_t)
        with torch.inference_mode():
            act = policy.select_action(batch)
            act = postprocess(act)
        if hasattr(act, "detach"):
            act = act.detach().cpu().numpy()
        arr = np.asarray(act)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        arr = arr[:, :7].astype(np.float32)
        arr[:, :6] *= float(args.action_scale)
        arr[:, 0:3] = np.clip(arr[:, 0:3], -float(args.pos_clip), float(args.pos_clip))
        arr[:, 3:6] = np.clip(arr[:, 3:6], -float(args.rot_clip), float(args.rot_clip))
        arr[:, 6] = np.clip(arr[:, 6], -1.0, 1.0)
        return arr[0]

    # Ready banner for parent process (include device so logs can confirm MPS vs CPU)
    sys.stdout.write(json.dumps({"ready": True, "device": str(dev_t)}) + "\n")
    sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
            act7 = infer(payload)
            sys.stdout.write(json.dumps(act7.tolist()) + "\n")
            sys.stdout.flush()
        except Exception as e:
            sys.stdout.write(json.dumps({"error": f"{type(e).__name__}: {e}"}) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

