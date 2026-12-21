#!/usr/bin/env python3
"""Serve a trained SmolVLA checkpoint through Unisis's JSON RemotePolicyClient.

The legacy AsyncPolicyClient uses a separate LeRobot 0.6.1 gRPC server;
see README.md and the isolated profiles/lerobot-async environment.

JSON server:
  python -m examples.policies.smolvla_policy_server --model /path/to/checkpoint
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch


def _make_smolvla_obs_to_batch(policy, preprocess):
    """Validate real observations, then use the checkpoint's saved preprocessing."""
    state_shape = tuple(policy.config.input_features["observation.state"].shape)
    images = policy.config.image_features
    empty_cameras = {
        f"observation.images.empty_camera_{i}"
        for i in range(policy.config.empty_cameras)
    }

    def obs_to_batch(obs):
        nested = obs.get("observation", {})
        state = torch.as_tensor(
            obs.get("observation.state", nested.get("state", obs.get("state", []))),
            dtype=torch.float32,
        )
        if tuple(state.shape) != state_shape or not torch.isfinite(state).all():
            raise ValueError(f"Expected finite robot state with shape {state_shape}")
        task = obs.get("task", obs.get("language_instruction", obs.get("instruction")))
        if not isinstance(task, str) or not task.strip():
            raise ValueError("A nonempty task instruction is required")
        batch = {"observation.state": state, "task": task}
        nested_images = nested.get("images", {})
        for key, feature in images.items():
            if key in empty_cameras:
                continue  # These padding slots are declared by the checkpoint itself.
            value = obs.get(key, nested_images.get(key, nested_images.get(key.split(".")[-1])))
            image = np.asarray(value)
            channels, height, width = feature.shape
            if (
                image.shape != (height, width, channels)
                or not np.issubdtype(image.dtype, np.integer)
                or np.any(image < 0)
                or np.any(image > 255)
            ):
                raise ValueError(f"Expected RGB integers in [0,255] for {key}, shape {(height, width, channels)}")
            batch[key] = torch.from_numpy(image.astype(np.uint8)).permute(2, 0, 1).float() / 255
        return preprocess(batch)

    return obs_to_batch


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Trained checkpoint directory or Hub repo, including saved processors")
    parser.add_argument("--port", type=int, default=50051)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--device", default="auto", help="auto, cpu, mps or cuda")
    args = parser.parse_args()

    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    from unisis.policies.json_rpc.server import run_async_inference_server
    from unisis.workflows.policies.lerobot import _validate_processors
    from unisis.workflows.training.devices import resolve_device

    directory = Path(args.model).expanduser()
    if not directory.is_dir():
        from huggingface_hub import snapshot_download

        directory = Path(snapshot_download(
            args.model, allow_patterns=["config.json", "model.safetensors", "policy_*"],
        ))
    _validate_processors(directory)
    device = resolve_device(args.device, "smolvla")
    config = SmolVLAConfig.from_pretrained(directory)
    config.device = device
    config.load_vlm_weights = False  # Full policy checkpoints include the backbone weights.
    preprocess, postprocess = make_pre_post_processors(
        config, pretrained_path=str(directory),
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    policy = SmolVLAPolicy.from_pretrained(directory, config=config, strict=True)
    server = run_async_inference_server(
        policy=policy,
        obs_to_batch=_make_smolvla_obs_to_batch(policy, preprocess),
        postprocess_action=postprocess,
        port=args.port,
        host=args.host,
    )
    try:
        server.wait_for_termination()
    finally:
        server.stop(2).wait()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
