import os

os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
LIBERO_ASSET_ROOT = "/Users/shiinarikka/PycharmProjects/TestGenesis/test/Resource/libero_assest"
model_id = "lerobot/pi05_libero_finetuned"
model_id = "HuggingFaceVLA/smolvla_libero"
# Whether to test with dataset (replay frames and run policy per frame)
test_with_dataset = True

# Environment selection: True for UnisisENV with Unity sync, False for pi05ENV (Genesis only)
USE_UNISIS_ENV = True

# Action scale when postprocess output does not match pi05ENV expected scale (see loop below)
ACTION_SCALE = 0.01

import torch
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.envs.utils import preprocess_observation
from lerobot.processor.pipeline import PolicyProcessorPipeline

# Dynamic environment import based on USE_UNISIS_ENV
if USE_UNISIS_ENV:
    from UnisisENV import UnisisENV as ENV

    print("Using UnisisENV with Unity sync")
else:
    from pi05ENV import ENV

    print("Using pi05ENV (Genesis only)")
from lerobot.policies.pi05 import PI05Policy
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from genesis import GenesisException
from tqdm import tqdm


def show_iamge(image_tensor):
    import matplotlib.pyplot as plt
    img = image_tensor.squeeze(0)
    img_np = img.numpy()
    img_hwc = np.transpose(img_np, (1, 2, 0))
    img_hwc = np.clip(img_hwc, 0, 1)
    plt.figure(figsize=(6, 6))
    plt.imshow(img_hwc)
    plt.axis('off')
    plt.title(f"Image Shape: {img_hwc.shape}")
    plt.tight_layout()
    plt.show()


device = torch.device("cuda" if torch.cuda.is_available() else "mps")

if model_id == "HuggingFaceVLA/smolvla_libero":
    policy = SmolVLAPolicy.from_pretrained(model_id).to(device).eval()
elif model_id == "lerobot/pi05_libero_finetuned":
    policy = PI05Policy.from_pretrained(model_id).to(device).eval()
else:
    raise ValueError(f"Unknown model_id: {model_id}")

preprocess, postprocess = make_pre_post_processors(
    policy.config,
    model_id,
    preprocessor_overrides={"device_processor": {"device": str(device)}},
)

# Env-specific pre/post processors
from lerobot.processor.env_processor import LiberoProcessorStep

env_preprocessor = PolicyProcessorPipeline(steps=[LiberoProcessorStep()])
env_postprocessor = PolicyProcessorPipeline(steps=[])

# load a lerobotdataset
dataset = LeRobotDataset(
    "lerobot/libero",
    video_backend="pyav",
)
print(dataset)
print("finish dataset")

# pick an episode
episode_index = 0

# each episode corresponds to a contiguous range of frame indices
from_idx = dataset.meta.episodes["dataset_from_index"][episode_index]
to_idx = dataset.meta.episodes["dataset_to_index"][episode_index]

print(from_idx, to_idx)
# get a single frame from that episode (e.g. the first frame)
frame_index = from_idx
frame = dict(dataset[frame_index])

batch = preprocess(frame)
task = ""
init_state = []
with torch.inference_mode():
    print("Input batch keys:", list(batch.keys()))
    for key, value in batch.items():
        print(f"  {key}: {value.shape if hasattr(value, 'shape') else type(value)}")
    show_iamge(batch["observation.images.image"].cpu())
    pred_action = policy.select_action(batch)
    pred_action = postprocess(pred_action)
    print("Predicted action:", pred_action)
    print("Predicted action shape:", pred_action.shape)
    init_state = batch["observation.state"][0]
    print(init_state)
    task = batch["task"][0]
    print(task)

# Run simulation with pi05ENV
print("\n" + "=" * 50)
print(f"Starting {model_id} simulation")
print("=" * 50)

# Init env
env_kwargs = {
    "show_viewer": not torch.cuda.is_available(),
    "image_resolution": (256, 256),
    "dt": 0.002,
    "LIBERO_ASSET_ROOT": LIBERO_ASSET_ROOT
}
# Add Unisis-specific parameter if using UnisisENV
if USE_UNISIS_ENV:
    env_kwargs["enable_unity_sync"] = True

env = ENV(**env_kwargs)
print("Env initialized")

# Reset env for initial observation
obs = env.reset()
print("Env reset done")

# Test with dataset actions

if test_with_dataset:
    env.main_camera.start_recording()
    env.top_camera.start_recording()
    env.arm_camera.start_recording()
    try:
        for frame_index in range(from_idx, to_idx):
            frame = dict(dataset[frame_index])

            batch = preprocess(frame)

            with torch.inference_mode():
                pred_action = policy.select_action(batch)
                show_iamge(batch["observation.images.image"].cpu())
                show_iamge(batch["observation.images.image2"].cpu())
                pred_action = postprocess(pred_action)
                pred_action[:6] = pred_action[:6] * ACTION_SCALE
                print("Predicted action shape:", pred_action.shape)
                print("Predicted action:", pred_action)
                env.step(pred_action)
                print(env.ee_link.get_pos())
                print(env.E_current_ee_pos)
    except KeyboardInterrupt:
        print("\nCtrl+C detected, loop stopped, exiting.")
    except GenesisException as e:
        print(f"\nGenesisException: {e}\nExiting.")
    env.main_camera.stop_recording(save_to_filename='./inference_dataset_main.mp4', fps=20)
    env.top_camera.stop_recording(save_to_filename='./inference_dataset_top.mp4', fps=20)
    env.arm_camera.stop_recording(save_to_filename='./inference_dataset_arm.mp4', fps=20)
    exit(0)
# Run simulation loop
num_steps = 1000
print(f"\nRunning {num_steps} steps...")

env.main_camera.start_recording()
env.top_camera.start_recording()
env.arm_camera.start_recording()

try:
    for step in tqdm(range(num_steps)):
        # Convert env observation to policy format (arm/top -> image/image2, LIBERO-style)
        arm_img = obs['images']['arm']  # (C, H, W), float32, [0, 1]
        top_img = obs['images']['top']  # (C, H, W), float32, [0, 1]

        # To (H, W, C) uint8 [0, 255]
        arm_img_np = (arm_img.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        top_img_np = (top_img.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

        # Build LIBERO-style observation (image=agentview/top, image2=eye_in_hand/arm)
        observation = {
            "pixels": {
                "image": top_img_np,
                "image2": arm_img_np,
            },
            "robot_state": obs["robot_state"],
        }

        # 3. preprocess_observation to LeRobot format
        observation = preprocess_observation(observation)

        # 4. Env-specific preprocessing (LiberoProcessorStep)
        observation = env_preprocessor.process_observation(observation)
        # 4.1 Flip images back so policy input matches training (Genesis is upright; LiberoProcessorStep flips for robosuite)
        for key in list(observation.keys()):
            if key.startswith("observation.images.") and hasattr(observation[key], "flip"):
                observation[key] = torch.flip(observation[key], dims=[2, 3])

        # 5. Add task to observation (PI05 needs it)
        observation["task"] = task

        # 6. Policy preprocessing and forward
        batch = preprocess(observation)
        with torch.inference_mode():
            pred_action = policy.select_action(batch)
            pred_action = postprocess(pred_action)

        # Ensure action is 7D (no gripper)
        if isinstance(pred_action, torch.Tensor):
            if pred_action.dim() > 1:
                pred_action = pred_action.squeeze()
            if pred_action.shape[0] > 7:
                pred_action = pred_action[:7]
            pred_action = pred_action.to(env.device)
        else:
            pred_action = torch.tensor(pred_action[:7], device=env.device, dtype=torch.float32)

        # Scale action to match pi05ENV delta (meters)
        pred_action[:6] = pred_action[:6] * ACTION_SCALE

        obs = env.step(pred_action)

        # Log every 10 steps
        if step % 10 == 0 or step == num_steps - 1:
            tqdm.write(f"action: {pred_action.cpu().numpy() if isinstance(pred_action, torch.Tensor) else pred_action}")
except KeyboardInterrupt:
    print("\nCtrl+C detected, loop stopped, exiting.")
except GenesisException as e:
    print(f"\nGenesisException: {e}\nExiting.")
except Exception as e:
    print(f"\nException: {e}\nExiting.")
env.main_camera.stop_recording(save_to_filename=f'./inference_{model_id.split("/")[1]}_main.mp4', fps=20)
env.top_camera.stop_recording(save_to_filename=f'./inference_{model_id.split("/")[1]}_top.mp4', fps=20)
env.arm_camera.stop_recording(save_to_filename=f'./inference_{model_id.split("/")[1]}_arm.mp4', fps=20)

# Clean up resources if using UnisisENV
if USE_UNISIS_ENV:
    env.close()

print("\nSimulation done.")
