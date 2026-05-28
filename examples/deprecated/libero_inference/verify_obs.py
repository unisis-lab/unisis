#!/usr/bin/env python
"""
Diagnostic script: Compare pi05ENV observations with lerobot/libero dataset observations to verify consistency of image/image2, state, and preprocessing.
After running, it will generate images and state information for env/dataset under output_root.

Note: LiberoProcessorStep performs a 180° flip on images to match robosuite/LIBERO rendering conventions (their original images may be upside down).
Genesis rendering in the view is already upright, and flipping would invert it. Therefore, for Genesis, after LiberoProcessorStep we flip back again,
so that saved env images match dataset image orientation, and images fed to the policy during inference are consistent with the training set.
"""

import os

import numpy as np
import torch

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.envs.utils import preprocess_observation
from lerobot.policies.factory import make_pre_post_processors
from lerobot.processor.env_processor import LiberoProcessorStep
from lerobot.processor.pipeline import PolicyProcessorPipeline
from pi05ENV import ENV

output_root = "./verify_data"
os.makedirs(output_root, exist_ok=True)


def save_image_tensor(tensor, path):
    """(B,C,H,W) or (C,H,W) float [0,1] -> save as PNG for visual comparison"""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    if tensor.dim() == 4:
        tensor = tensor[0]
    if tensor.dim() == 3:
        # (C,H,W) -> (H,W,C)
        arr = tensor.permute(1, 2, 0).cpu().numpy()
        arr = np.clip(arr, 0, 1)
        plt.imsave(path, arr)
    plt.close("all")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "mps")
    model_id = "HuggingFaceVLA/smolvla_libero"
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    policy = SmolVLAPolicy.from_pretrained(model_id).to(device).eval()
    preprocess, _ = make_pre_post_processors(
        policy.config,
        model_id,
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )
    env_preprocessor = PolicyProcessorPipeline(steps=[LiberoProcessorStep()])

    # 1) Take a frame from the dataset
    dataset = LeRobotDataset("lerobot/libero")
    episode_index = 0
    from_idx = dataset.meta.episodes["dataset_from_index"][episode_index]
    frame_index = from_idx
    frame = dict(dataset[frame_index])

    batch_dataset = preprocess(frame)
    # In the dataset, observation.images keys are image / image2 (if present)
    if "observation.images.image" in batch_dataset:
        save_image_tensor(
            batch_dataset["observation.images.image"],
            os.path.join(output_root, "verify_dataset_image.png"),
        )
        with open(
            os.path.join(output_root, "verify_dataset_image_shape.txt"), "w"
        ) as f:
            f.write(str(batch_dataset["observation.images.image"].shape))
    if "observation.images.image2" in batch_dataset:
        save_image_tensor(
            batch_dataset["observation.images.image2"],
            os.path.join(output_root, "verify_dataset_image2.png"),
        )
        with open(
            os.path.join(output_root, "verify_dataset_image2_shape.txt"), "w"
        ) as f:
            f.write(str(batch_dataset["observation.images.image2"].shape))
    if "observation.state" in batch_dataset:
        with open(os.path.join(output_root, "verify_dataset_state.txt"), "w") as f:
            f.write(f"shape: {batch_dataset['observation.state'].shape}\n")
            f.write(f"state[0]: {batch_dataset['observation.state'][0].tolist()}\n")

    # 2) Use the same frame's state to reset environment (if applicable), then take env observation and apply the same preprocessing
    libero_root = os.environ.get(
        "LIBERO_ASSET_ROOT",
        "/Users/shiinarikka/PycharmProjects/TestGenesis/test/Resource/libero_inference_asset",
    )
    env = ENV(
        show_viewer=False,
        image_resolution=(256, 256),
        dt=0.002,
        LIBERO_ASSET_ROOT=libero_root,
    )
    env.reset()
    obs_env = env.get_observations()
    arm_img = obs_env["images"]["arm"]
    top_img = obs_env["images"]["top"]
    arm_np = (arm_img.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    top_np = (top_img.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

    # Consistent with inference: image=agentview(top), image2=eye_in_hand(arm)
    observation = {
        "pixels": {"image": top_np, "image2": arm_np},
        "robot_state": obs_env["robot_state"],
    }
    observation = preprocess_observation(observation)
    observation = env_preprocessor.process_observation(observation)
    # Genesis rendering is already upright; LiberoProcessorStep's flip would invert it. To match dataset visual orientation, flip back again before saving/feeding to preprocess.
    for key in list(observation.keys()):
        if key.startswith("observation.images.") and hasattr(observation[key], "flip"):
            observation[key] = torch.flip(observation[key], dims=[2, 3])
    observation["task"] = frame.get("task", frame.get("language_instruction", ""))

    batch_env = preprocess(observation)

    if "observation.images.image" in batch_env:
        save_image_tensor(
            batch_env["observation.images.image"],
            os.path.join(output_root, "verify_env_image.png"),
        )
        with open(os.path.join(output_root, "verify_env_image_shape.txt"), "w") as f:
            f.write(str(batch_env["observation.images.image"].shape))
    if "observation.images.image2" in batch_env:
        save_image_tensor(
            batch_env["observation.images.image2"],
            os.path.join(output_root, "verify_env_image2.png"),
        )
        with open(os.path.join(output_root, "verify_env_image2_shape.txt"), "w") as f:
            f.write(str(batch_env["observation.images.image2"].shape))
    if "observation.state" in batch_env:
        with open(os.path.join(output_root, "verify_env_state.txt"), "w") as f:
            f.write(f"shape: {batch_env['observation.state'].shape}\n")
            f.write(f"state[0]: {batch_env['observation.state'][0].tolist()}\n")

    # 3) Optional: also save a "swapped" version to help you check if swapping image/image2 is better
    observation_swap = {
        "pixels": {"image": arm_np, "image2": top_np},
        "robot_state": obs_env["robot_state"],
    }
    observation_swap = preprocess_observation(observation_swap)
    observation_swap = env_preprocessor.process_observation(observation_swap)
    observation_swap["task"] = observation["task"]
    batch_env_swap = preprocess(observation_swap)
    if "observation.images.image" in batch_env_swap:
        save_image_tensor(
            batch_env_swap["observation.images.image"],
            os.path.join(output_root, "verify_env_swap_image.png"),
        )
    if "observation.images.image2" in batch_env_swap:
        save_image_tensor(
            batch_env_swap["observation.images.image2"],
            os.path.join(output_root, "verify_env_swap_image2.png"),
        )

    print("Done. Check:")
    print("  verify_dataset_image.png / verify_dataset_image2.png  (dataset)")
    print(
        "  verify_env_image.png / verify_env_image2.png           (env: image=top, image2=arm)"
    )
    print(
        "  verify_env_swap_image.png / verify_env_swap_image2.png (env: image=arm, image2=top)"
    )
    print("  verify_*_state.txt for state shapes and values.")


if __name__ == "__main__":
    main()
