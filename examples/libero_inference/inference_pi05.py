import os
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import torch
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.envs.utils import preprocess_observation
from lerobot.processor.pipeline import PolicyProcessorPipeline
from pi05ENV import ENV
# Swap this import per-policy
from lerobot.policies.pi05 import PI05Policy
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

def show_iamge(image_tensor):
    import matplotlib.pyplot as plt
    # --- Core processing steps ---

    # 1. Remove batch dimension
    # Method A: use squeeze (recommended if batch size is 1)
    img = image_tensor.squeeze(0)
    # Method B: use indexing img = image_tensor[0]

    # 2. Convert Tensor to NumPy array
    img_np = img.numpy()

    # 3. Transpose from (C, H, W) -> (H, W, C)
    # np.transpose args: source indices for new dims: 0->2, 1->0, 2->1
    img_hwc = np.transpose(img_np, (1, 2, 0))

    # 4. (Optional) Handle value range
    # If data is normalized (0~1), skip this step.
    # If data is -1~1 (e.g. GAN or some preprocessing), convert back to 0~1:
    # img_hwc = (img_hwc + 1) / 2
    # If data is Tensor on GPU, call .cpu() first.

    # Ensure data in [0, 1] for plt.imshow (if float)
    # If data is uint8 (0-255), plt handles it; typically DL output is float.
    img_hwc = np.clip(img_hwc, 0, 1)

    # --- Display image ---
    plt.figure(figsize=(6, 6))
    plt.imshow(img_hwc)
    plt.axis('off')  # Turn off axes
    plt.title(f"Image Shape: {img_hwc.shape}")
    plt.tight_layout()
    plt.show()

# load a policy
model_id = "lerobot/pi05_libero_finetuned"
model_id = "HuggingFaceVLA/smolvla_libero"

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

# Create env-specific preprocessor and postprocessor
# PI05 policy expects robot_state as a flat state vector (observation.state)
# Use LiberoProcessorStep from env_processor, which outputs 8-dim state (PI05 expectation)
# rather than the xvla version (20-dim state)
from lerobot.processor.env_processor import LiberoProcessorStep

env_preprocessor = PolicyProcessorPipeline(steps=[LiberoProcessorStep()])
env_postprocessor = PolicyProcessorPipeline(steps=[])

# load a lerobotdataset
dataset = LeRobotDataset("lerobot/libero")
print(dataset)
print("finish dataset")

# Check control mode: LeRobot dataset meta/info.json has no control_mode by default;
# if the dataset author added custom fields, you can check like this:
control_mode_from_dataset = dataset.meta.info.get("control_mode")
if control_mode_from_dataset is not None:
    print(f"Dataset control_mode: {control_mode_from_dataset}")
else:
    print(
        "No control_mode in dataset meta. "
        "Control mode is an env parameter; at eval time it is set by env (relative/absolute)."
    )
# When using create_libero_envs for eval, control mode comes from env config, e.g. --env.control_mode=absolute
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
task = "pick up the box"
init_state = []
with torch.inference_mode():
    print("Input batch keys:", list(batch.keys()))
    for key, value in batch.items():
        print(f"  {key}: {value.shape if hasattr(value, 'shape') else type(value)}")
    # show_iamge(batch["observation.images.image"].cpu())
    pred_action = policy.select_action(batch)
    # use your policy postprocess, this post process the action
    # for instance unnormalize the actions, detokenize it etc..
    pred_action = postprocess(pred_action)
    print("Predicted action:", pred_action)
    print("Predicted action shape:", pred_action.shape)
    init_state = batch["observation.state"][0]
    print(init_state)
    # task = batch["task"][0]
    # print(task)


# Run simulation with pi05ENV
print("\n" + "=" * 50)
print("Starting pi05ENV simulation")
print("=" * 50)

# Initialize environment
env = ENV(show_viewer=False, image_resolution=(224, 224), dt=0.01)
print("Environment initialized")

# Reset env to get initial observation
# obs = env.reset(init_state)
obs = env.reset()
print("Environment reset done")

# Test actions with dataset
test_with_dataset = True
if test_with_dataset:
    env.main_camera.start_recording()
    env.arm_camera.start_recording()
    env.top_camera.start_recording()
    for frame_index in range(from_idx, to_idx):
        # frame_index = from_idx
        frame = dict(dataset[frame_index])

        batch = preprocess(frame)

        with torch.inference_mode():
            print("Input batch keys:", list(batch.keys()))
            for key, value in batch.items():
                print(f"  {key}: {value.shape if hasattr(value, 'shape') else type(value)}")
            pred_action = policy.select_action(batch)
            # use your policy postprocess, this post process the action
            # for instance unnormalize the actions, detokenize it etc..
            # show_iamge(batch["observation.images.image"].cpu())
            pred_action = postprocess(pred_action)
            pred_action = pred_action * 0.01  # scale down for testing
            pred_action[:, 1] = -pred_action[:, 1]  # flip y axis for testing
            print("Predicted action shape:", pred_action.shape)
            print("Predicted action:", pred_action)
            env.step(pred_action)
            print(env.ee_link.get_pos())
            print(env.E_current_ee_pos)

    env.main_camera.stop_recording(save_to_filename='./inference_dataset_main.mp4', fps=60)
    env.arm_camera.stop_recording(save_to_filename='./inference_dataset_arm.mp4', fps=60)
    env.top_camera.stop_recording(save_to_filename='./inference_dataset_top.mp4', fps=60)

    exit(0)
# Run simulation loop
num_steps = 1000
print(f"\nRunning {num_steps} steps of simulation...")

env.main_camera.start_recording()

for step in range(num_steps):
    # Convert env observation to policy-expected format
    # See debug_lerobot_eval.py for reference
    # 1. Convert images from (C, H, W) float32 [0,1] to (H, W, C) uint8 [0,255]
    # Use arm and top cameras as image and image2 (LIBERO-like)
    arm_img = obs['images']['arm']  # (C, H, W), float32, [0, 1]
    top_img = obs['images']['top']  # (C, H, W), float32, [0, 1]

    # Convert to (H, W, C) and uint8
    arm_img_np = (arm_img.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    top_img_np = (top_img.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

    # 2. Build robot state (LIBERO-like format)
    # From qpos: first 7 joint positions, last 2 are gripper
    # qpos_cpu = obs['qpos'].cpu().numpy() if isinstance(obs['qpos'], torch.Tensor) else obs['qpos']
    # joint_pos = qpos_cpu[:7]  # (7,)
    # gripper_qpos = qpos_cpu[7:9] if len(qpos_cpu) > 7 else np.array([0.04, 0.04], dtype=np.float32)  # (2,)

    # Build LIBERO-like observation
    # Note: LiberoProcessorStep expects all tensors to have batch dim (B, ...); add batch dim to arrays
    observation = {
        "pixels": {
            "image": arm_img_np,  # Main camera (like agentview_image)
            "image2": top_img_np,  # Wrist camera (like robot0_eye_in_hand_image)
        },
        "robot_state": obs["robot_state"]
        # "robot_state": {
        #     "eef": {
        #         "pos": np.zeros((1, 3), dtype=np.float32),  # (1, 3) - add batch dim
        #         "quat": np.array([[0, 0, 0, 1]], dtype=np.float32),  # (1, 4) - add batch dim
        #         "mat": np.eye(3, dtype=np.float32)[np.newaxis, :, :],  # (1, 3, 3) - add batch dim
        #     },
        #     "gripper": {
        #         "qpos": gripper_qpos[np.newaxis, :],  # (1, 2) - add batch dim
        #         "qvel": np.zeros((1, 2), dtype=np.float32),  # (1, 2) - add batch dim
        #     },
        #     "joints": {
        #         "pos": joint_pos[np.newaxis, :],  # (1, 7) - add batch dim
        #         "vel": np.zeros((1, 7), dtype=np.float32),  # (1, 7) - add batch dim
        #     },
        # }
    }

    # 3. Convert to LeRobot format with preprocess_observation
    observation = preprocess_observation(observation)

    # 4. Apply env-specific preprocessing (LiberoProcessorStep)
    # Use process_observation, not __call__ directly
    observation = env_preprocessor.process_observation(observation)

    # 5. Add task to observation (PI05 needs task)
    # task is extracted to complementary_data by preprocess
    observation["task"] = task  # Adjust task description as needed

    # 6. Apply policy preprocessing
    batch = preprocess(observation)
    # Predict action with policy
    with torch.inference_mode():
        pred_action = policy.select_action(batch)
        pred_action = postprocess(pred_action)

    # Ensure action is 7-dim (excluding gripper if present)
    if isinstance(pred_action, torch.Tensor):
        if pred_action.dim() > 1:
            pred_action = pred_action.squeeze()
        # Take first 7 dims if action has more
        if pred_action.shape[0] > 7:
            pred_action = pred_action[:7]
        # Ensure on correct device
        pred_action = pred_action.to(env.device)
    else:
        # If numpy, convert to torch tensor
        pred_action = torch.tensor(pred_action[:7], device=env.device, dtype=torch.float32)

    # Optional: limit per-step displacement to 3cm (0.03m)
    # max_delta_pos = 0.03
    # pred_action[:3] = torch.clamp(pred_action[:3], -max_delta_pos, max_delta_pos)

    # Optional: limit per-step rotation to ~5 deg (~0.08 rad)
    # max_delta_rot = 0.08
    # pred_action[3:6] = torch.clamp(pred_action[3:6], -max_delta_rot, max_delta_rot)

    pred_action[:6] = pred_action[:6] * 0.01  # scale down for testing
    pred_action[1] = -pred_action[1]  # flip y axis for testing

    # Execute action
    obs = env.step(pred_action)
    print("Predicted action:", pred_action)

    # Print every 10 steps
    if step % 10 == 0 or step == num_steps - 1:
        print(
            f"Step {step + 1}/{num_steps}: action = {pred_action.cpu().numpy() if isinstance(pred_action, torch.Tensor) else pred_action}")

env.main_camera.stop_recording(save_to_filename='./video.mp4', fps=60)

print("\nSimulation finished!")
