"""
X-VLA policy worker (stdin/stdout JSON) for LIBERO robosuite observations.

The inference pipeline is copied from ``LIBERO/benchmark_scripts/run_xvla_autopilot_task.py``
``_worker_loop`` (lines building ``gym_obs`` through ``arr[:, :7]`` and chunk length),
except ``eef_ori_mat`` is taken from the JSON payload (``robot0_eef_mat``) because this
process has no ``env`` handle — the parent must send the same matrix as
``env.robots[0].controller.ee_ori_mat`` in the benchmark script.

Protocol (one JSON object per line on stdin)::

    {
      "task": "<language string>",
      "step": 0,
      "obs": {
        "agentview_image": {"shape":[H,W,3], "dtype":"uint8", "data_b64":"..."},
        "robot0_eye_in_hand_image": {...},
        "robot0_eef_pos": [3],
        "robot0_eef_quat": [4],
        "robot0_gripper_qpos": [2],
        "robot0_gripper_qvel": [2],   # optional
        "robot0_joint_pos": [...],    # optional
        "robot0_joint_vel": [...],    # optional
        "robot0_eef_mat": [[...],[...],[...]]   # 3x3, same as robosuite ee_ori_mat
      }
    }

Response (one JSON object per line on stdout)::

    {"chunk": [[7 floats], ...]}   # length <= N_ACTION_STEPS from env/arg

Or ``{"error": "..."}`` on failure.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
from typing import Any, Dict

import numpy as np


def _ensure_leading_batch(obs: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively unsqueeze dim 0 for tensor leaves so LIBERO batch size is 1."""
    import torch

    def _one(x: Any) -> Any:
        if isinstance(x, torch.Tensor):
            if x.dim() >= 1 and x.shape[0] != 1:
                return x.unsqueeze(0)
            if x.dim() == 0:
                return x.unsqueeze(0)
            return x
        if isinstance(x, dict):
            return {k: _one(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return type(x)(_one(v) for v in x)
        return x

    return _one(obs)


def _format_raw_obs_for_lerobot_from_payload(raw_obs: Dict[str, Any]) -> Dict[str, Any]:
    """
    Same structure as ``run_xvla_autopilot_task._format_raw_obs_for_lerobot``,
    but ``mat`` comes from ``robot0_eef_mat`` in the payload (benchmark reads
    ``env.robots[0].controller.ee_ori_mat``).
    """
    images = {
        "image": raw_obs["agentview_image"],
        "image2": raw_obs["robot0_eye_in_hand_image"],
    }
    eef_pos = raw_obs.get("robot0_eef_pos")
    eef_quat = raw_obs.get("robot0_eef_quat")
    eef_mat = None
    if eef_pos is not None:
        if raw_obs.get("robot0_eef_mat") is None:
            raise ValueError(
                "robot0_eef_mat required in payload (parent must send env.robots[0].controller.ee_ori_mat)"
            )
        eef_mat = np.asarray(raw_obs["robot0_eef_mat"], dtype=np.float64).reshape(3, 3)
    gripper_qpos = raw_obs.get("robot0_gripper_qpos")
    gripper_qvel = raw_obs.get("robot0_gripper_qvel")
    joint_pos = raw_obs.get("robot0_joint_pos")
    joint_vel = raw_obs.get("robot0_joint_vel")
    return {
        "pixels": images,
        "robot_state": {
            "eef": {
                "pos": eef_pos,
                "quat": eef_quat,
                "mat": eef_mat,
            },
            "gripper": {
                "qpos": gripper_qpos,
                "qvel": gripper_qvel,
            },
            "joints": {
                "pos": joint_pos,
                "vel": joint_vel,
            },
        },
    }


def _decode_array(obj: Dict[str, Any]) -> np.ndarray:
    data = base64.b64decode(obj["data_b64"].encode("utf-8"))
    arr = np.frombuffer(data, dtype=np.dtype(obj["dtype"]))
    return arr.reshape(tuple(obj["shape"]))


def main() -> int:
    parser = argparse.ArgumentParser(description="X-VLA policy worker (stdin/stdout).")
    parser.add_argument(
        "--model",
        default=os.environ.get("XVLA_MODEL", "lerobot/xvla-libero"),
        help="LeRobot X-VLA model id",
    )
    parser.add_argument(
        "--device",
        default=os.environ.get("DEVICE", "cpu"),
        help="cpu|mps|cuda|auto (default cpu; matches benchmark DEVICE env)",
    )
    parser.add_argument(
        "--n-action-steps",
        type=int,
        default=int(os.environ.get("N_ACTION_STEPS", "30")),
        help="Max horizon rows per policy call (same as benchmark N_ACTION_STEPS)",
    )
    args = parser.parse_args()

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

    n_action_steps = max(1, int(args.n_action_steps))

    _real_out = sys.stdout
    sys.stdout = sys.stderr
    try:
        import torch
        from lerobot.envs.utils import preprocess_observation
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.xvla.modeling_xvla import XVLAPolicy
        from lerobot.policies.xvla.processor_xvla import make_xvla_libero_pre_post_processors
        from lerobot.utils.constants import ACTION

        try:
            import transformers  # noqa: F401
        except ModuleNotFoundError as e:
            raise ModuleNotFoundError(
                "X-VLA requires `transformers` (Florence-2). Install project `libero` extra / lerobot[xvla]."
            ) from e

        num_threads = int(os.environ.get("NUM_THREADS", "0"))
        if num_threads > 0:
            try:
                torch.set_num_threads(num_threads)
                torch.set_num_interop_threads(max(1, num_threads // 2))
            except Exception:
                pass

        device_opt = str(args.device).lower()
        if device_opt == "auto":
            device = torch.device(
                "cuda"
                if torch.cuda.is_available()
                else ("mps" if torch.backends.mps.is_available() else "cpu")
            )
        elif device_opt == "mps":
            if not torch.backends.mps.is_available():
                raise RuntimeError("DEVICE=mps but torch.backends.mps.is_available() is False")
            device = torch.device("mps")
        elif device_opt == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("DEVICE=cuda but torch.cuda.is_available() is False")
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")

        model_id = args.model
        policy = XVLAPolicy.from_pretrained(model_id).to(device).eval()
        policy_pre, policy_post = make_pre_post_processors(
            policy.config,
            model_id,
            preprocessor_overrides={"device_processor": {"device": str(device)}},
        )
        env_pre, env_post = make_xvla_libero_pre_post_processors()
    finally:
        sys.stdout = _real_out

    def infer_one(payload: Dict[str, Any]) -> np.ndarray:
        import torch

        obs_in = payload["obs"]
        task_text_local = str(payload.get("task") or "")
        step_local = int(payload.get("step", -1))

        raw: Dict[str, Any] = {
            "agentview_image": _decode_array(obs_in["agentview_image"]),
            "robot0_eye_in_hand_image": _decode_array(obs_in["robot0_eye_in_hand_image"]),
            "robot0_eef_pos": np.asarray(obs_in["robot0_eef_pos"], dtype=np.float32).reshape(3),
            "robot0_eef_quat": np.asarray(obs_in["robot0_eef_quat"], dtype=np.float32).reshape(4),
            "robot0_eef_mat": np.asarray(obs_in["robot0_eef_mat"], dtype=np.float64).reshape(3, 3),
            "robot0_gripper_qpos": np.asarray(obs_in["robot0_gripper_qpos"], dtype=np.float32).reshape(-1),
        }
        if obs_in.get("robot0_gripper_qvel") is not None:
            raw["robot0_gripper_qvel"] = np.asarray(obs_in["robot0_gripper_qvel"], dtype=np.float32).reshape(-1)
        if obs_in.get("robot0_joint_pos") is not None:
            raw["robot0_joint_pos"] = np.asarray(obs_in["robot0_joint_pos"], dtype=np.float32).reshape(-1)
        if obs_in.get("robot0_joint_vel") is not None:
            raw["robot0_joint_vel"] = np.asarray(obs_in["robot0_joint_vel"], dtype=np.float32).reshape(-1)

        gym_obs = _format_raw_obs_for_lerobot_from_payload(raw)
        lerobot_obs = preprocess_observation(gym_obs)
        lerobot_obs["task"] = [task_text_local]
        lerobot_obs = _ensure_leading_batch(lerobot_obs)
        batch = env_pre(lerobot_obs)
        batch = policy_pre(batch)
        with torch.inference_mode():
            act = policy.select_action(batch)
            act = policy_post(act)
        act = env_post({ACTION: act})[ACTION]
        if isinstance(act, torch.Tensor):
            act = act.detach().float().cpu().numpy()
        arr = np.asarray(act)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[-1] < 7:
            raise ValueError(f"Unexpected action shape after env postprocess: {arr.shape}")
        arr = arr[:, :7].astype(np.float32)
        arr = arr[: max(1, n_action_steps)]
        _ = step_local  # kept for parity with benchmark worker payload
        return arr

    sys.stdout.write(json.dumps({"ready": True, "device": str(device), "n_action_steps": n_action_steps}) + "\n")
    sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
            arr = infer_one(payload)
            chunk = [row.tolist() for row in arr]
            sys.stdout.write(json.dumps({"chunk": chunk}) + "\n")
            sys.stdout.flush()
        except Exception as e:
            sys.stdout.write(json.dumps({"error": f"{type(e).__name__}: {e}"}) + "\n")
            sys.stdout.flush()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
