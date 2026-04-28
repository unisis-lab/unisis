#!/usr/bin/env python3
"""
Start LeRobot Policy gRPC server implementing AsyncInference for unisis to call via RemotePolicyClient.

Dependencies (install as needed):
  uv add lerobot  # or uv add "lerobot[smolvla]"

Example:
  # Terminal 1: start Policy server (SmolVLA)
  uv run python examples/lerobot_policy_server.py --model lerobot/smolvla_base --port 50051

  # Terminal 2: use remote policy with unisis eval
  # In eval script: policy_fn = lambda sim, obs: RemotePolicyClient("localhost", 50051).get_action(obs)
  # Or via CLI: uv run unisis eval your_script.py --remote-policy localhost:50051
"""

from __future__ import annotations

import argparse
import logging
import sys
from typing import Any, Dict

import torch
from lerobot.configs.types import FeatureType, NormalizationMode

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def _identity_dataset_stats_from_config(config) -> dict:
    """
    Build dataset_stats that give identity normalization (mean=0, std=1 or min=0, max=1)
    from policy config. Use when the pretrained checkpoint has no norm stats (e.g. lerobot/smolvla_base).
    """
    stats = {}
    norm_map = getattr(config, "normalization_mapping", {})

    def add_stats(features):
        for key, ft in features.items():
            norm_mode = norm_map.get(ft.type, NormalizationMode.IDENTITY)
            if norm_mode is NormalizationMode.IDENTITY:
                continue
            shape = tuple(ft.shape)
            if ft.type is FeatureType.VISUAL and len(shape) == 3:
                c, h, w = shape
                shape = (c, 1, 1)
            shape = tuple(shape)
            if norm_mode is NormalizationMode.MEAN_STD:
                stats[key] = {
                    "mean": torch.zeros(shape, dtype=torch.float32),
                    "std": torch.ones(shape, dtype=torch.float32),
                }
            elif norm_mode is NormalizationMode.MIN_MAX:
                stats[key] = {
                    "min": torch.zeros(shape, dtype=torch.float32),
                    "max": torch.ones(shape, dtype=torch.float32),
                }

    add_stats(config.input_features)
    add_stats(config.output_features)
    return stats


def _apply_dataset_stats_to_policy(policy, dataset_stats: dict) -> None:
    """Write dataset_stats into the policy's Normalize/Unnormalize buffers (in-place)."""
    device = next(policy.parameters()).device
    for name in ("normalize_inputs", "normalize_targets", "unnormalize_outputs"):
        if not hasattr(policy, name):
            continue
        mod = getattr(policy, name)
        for key, stat_dict in dataset_stats.items():
            buf_attr = "buffer_" + key.replace(".", "_")
            if not hasattr(mod, buf_attr):
                continue
            buf = getattr(mod, buf_attr)
            for stat_name, tensor in stat_dict.items():
                if stat_name in buf:
                    buf[stat_name].data.copy_(tensor.to(device))


def _make_smolvla_obs_to_batch(policy, device):
    """Build obs dict -> batch conversion for SmolVLA (lerobot.constants + batch['task'] API)."""
    import torch
    try:
        # Newer LeRobot exposes constants module
        from lerobot.constants import OBS_STATE  # type: ignore
    except Exception:
        # Older LeRobot versions may not have lerobot.constants; fall back to canonical key.
        OBS_STATE = "observation.state"

    # Use state dim from policy config so batch shape matches normalize_inputs (e.g. 6 for smolvla_base).
    state_feature = getattr(policy.config, "input_features", {}).get(OBS_STATE)
    state_dim = (
        int(state_feature.shape[0])
        if state_feature is not None
        else getattr(policy.config, "max_state_dim", 32)
    )
    image_features = getattr(policy.config, "image_features", None) or [
        "observation.images.camera1",
        "observation.images.camera2",
        "observation.images.camera3",
    ]
    input_features = getattr(policy.config, "input_features", {}) or {}
    # Some SmolVLA variants require tokenized language. Always provide these keys to avoid KeyError.
    needs_lang_tokens = True
    needs_lang_attn = True
    lang_tokens_len = 128
    try:
        ft = input_features.get("observation.language.tokens")
        if ft is not None and hasattr(ft, "shape") and ft.shape:
            lang_tokens_len = int(ft.shape[0])
    except Exception:
        pass

    def _tokenize_task(task: str):
        tok = getattr(policy, "tokenizer", None)
        if tok is None:
            return None
        try:
            enc = tok(
                task,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=tok.model_max_length if hasattr(tok, "model_max_length") else 128,
            )
            return enc
        except Exception:
            return None

    def to_image_tensor(arr, default_shape=(3, 256, 256), device=device):
        if arr is None:
            return torch.zeros((1,) + default_shape, device=device)
        t = torch.tensor(arr, dtype=torch.float32)
        if t.dim() == 2:
            t = t.unsqueeze(0)
        if t.dim() == 3:
            if t.shape[-1] == 3:
                t = t.permute(2, 0, 1)
            t = t.unsqueeze(0)
        if t.shape[2:] != default_shape[1:]:
            t = torch.nn.functional.interpolate(
                t, size=default_shape[1:], mode="bilinear", align_corners=False
            )
        return t.to(device)

    def obs_to_batch(obs: Dict[str, Any]) -> Dict[str, Any]:
        # observation.state
        state_raw = (
            obs.get("observation", {}).get("state")
            or obs.get("state")
            or obs.get("observation.state")
        )
        if state_raw is None:
            state_raw = []
            for k, v in obs.items():
                if isinstance(v, dict) and "position" in v:
                    state_raw.extend(v.get("position", []))
                    state_raw.extend(v.get("velocity", []))
            if not state_raw:
                state_raw = [0.0] * state_dim
        if len(state_raw) > state_dim:
            state_raw = state_raw[:state_dim]
        elif len(state_raw) < state_dim:
            state_raw = state_raw + [0.0] * (state_dim - len(state_raw))
        state = torch.tensor([state_raw], dtype=torch.float32, device=device)

        # Images: keys from config.image_features or camera1/camera2/camera3
        obs_images = (obs.get("observation") or {}).get("images") or {}
        if not isinstance(obs_images, dict):
            obs_images = {}
        batch = {OBS_STATE: state}
        placeholder = torch.zeros((1, 3, 256, 256), device=device)
        for key in image_features:
            short_key = key.split(".")[-1] if "." in key else key
            arr = obs_images.get(short_key) or obs_images.get(key) or obs.get(key)
            img = to_image_tensor(arr, device=device)
            batch[key] = img if arr is not None else placeholder.clone()

        # Language: new SmolVLA uses batch["task"] (string); policy tokenizes internally
        task = (
            obs.get("language_instruction")
            or obs.get("instruction")
            or "pick the block"
        )
        if not task.endswith("\n"):
            task = task + "\n"
        batch["task"] = task
        # Tokenized language under observation.language.* (always provide to avoid KeyError)
        enc = _tokenize_task(task)
        if enc is not None:
            if "input_ids" in enc:
                batch["observation.language.tokens"] = enc["input_ids"].to(device)
            if "attention_mask" in enc:
                batch["observation.language.attention_mask"] = enc["attention_mask"].to(device)
        if "observation.language.tokens" not in batch:
            batch["observation.language.tokens"] = torch.zeros(
                (1, lang_tokens_len), dtype=torch.long, device=device
            )
        if "observation.language.attention_mask" not in batch:
            batch["observation.language.attention_mask"] = torch.ones(
                (1, lang_tokens_len), dtype=torch.bool, device=device
            )
        return batch

    return obs_to_batch


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run LeRobot Policy as AsyncInference gRPC server for unisis."
    )
    parser.add_argument(
        "--model",
        default="lerobot/smolvla_base",
        help="LeRobot model name (e.g. lerobot/smolvla_base)",
    )
    parser.add_argument("--port", type=int, default=50051, help="gRPC server port")
    parser.add_argument("--host", default="0.0.0.0", help="Bind address")
    parser.add_argument(
        "--device",
        default=None,
        help="Device for policy (e.g. cuda, cuda:0, mps, cpu). Default: cuda > mps (Mac) > cpu.",
    )
    args = parser.parse_args()

    try:
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    except ImportError as e:
        logger.error(
            'LeRobot/SmolVLA not installed. Install with: uv add lerobot  # or uv add "lerobot[smolvla]"'
        )
        raise SystemExit(1) from e

    # Resolve device before loading so we can pass device_map and avoid split across GPUs.
    # Prefer: cuda > mps (Apple Silicon) > cpu.
    if args.device is not None:
        device = torch.device(args.device)
    else:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif (
            getattr(torch.backends, "mps", None) is not None
            and torch.backends.mps.is_available()
        ):
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    # device_map: force entire model (including inner VLM) onto one device at load time.
    # HuggingFace/accelerate do not support device_map="mps"; for MPS we load with device_map="cpu"
    # and move to MPS in the block below (parameters/buffers + policy.to(device)).
    if device.type == "cpu":
        device_map = "cpu"
    elif device.type == "mps":
        device_map = "mps"
    else:
        device_map = (
            f"{device.type}:{device.index}"
            if device.index is not None
            else f"{device.type}:0"
        )
    logger.info("Loading policy: %s (device_map=%s)", args.model, device_map)
    try:
        policy = SmolVLAPolicy.from_pretrained(args.model, device_map=device_map)
    except TypeError:
        policy = SmolVLAPolicy.from_pretrained(args.model)
    # Move entire model to target device (for MPS this is the actual move from CPU; for cuda unifies multi-GPU).
    for p in policy.parameters():
        p.data = p.data.to(device)
    for b in policy.buffers():
        b.data = b.data.to(device)
    policy = policy.to(device)
    logger.info("Policy and batch device: %s", device)
    # Pretrained base has no norm stats in checkpoint; fill with identity stats from loaded config.
    dataset_stats = _identity_dataset_stats_from_config(policy.config)
    _apply_dataset_stats_to_policy(policy, dataset_stats)
    policy.eval()
    obs_to_batch = _make_smolvla_obs_to_batch(policy, device)

    from unisis.learning.lerobot_policy_server import run_async_inference_server

    server = run_async_inference_server(
        policy=policy,
        obs_to_batch=obs_to_batch,
        port=args.port,
        host=args.host,
    )
    logger.info(
        "Server ready. Unisis can connect with RemotePolicyClient(%r, %d)",
        args.host if args.host != "0.0.0.0" else "localhost",
        args.port,
    )
    server.wait_for_termination()
    return 0


if __name__ == "__main__":
    sys.exit(main())
