#!/usr/bin/env python3
"""
Quick inference test - verify model can output Action
"""

import torch
import torchvision.transforms as transforms
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
from PIL import Image
from transformers import AutoTokenizer


def print_info(message):
    print(f"ℹ️  {message}")


def print_success(message):
    print(f"✅ {message}")


def main():
    print("=" * 70)
    print("SmolVLA Quick Inference Test")
    print("=" * 70)

    # 1. Load model
    print("\n📥 Loading model (will be fast if already downloaded)...")
    policy = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base")
    policy.eval()
    print("✅ Model loading complete")

    # 2. Prepare inputs
    print("\n📝 Preparing test inputs...")

    # Create test image
    image = Image.new("RGB", (640, 480), color=(100, 150, 200))
    language_instruction = "pick up the red block"

    # Convert image format
    transform = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
        ]
    )

    image_tensor = transform(image)  # [3, 256, 256]

    # Create correct batch format (3 views + state)
    # state dimension: according to config, max is max_state_dim (usually 32)
    # Create a simple state vector (e.g., 7 joint positions)
    state_dim = 7  # Simulate 7-joint robot
    state = torch.zeros(1, state_dim)  # [1, 7]

    # Manually create language tokens (processor format is complex)
    print_info("Creating language tokens...")
    tokenizer = AutoTokenizer.from_pretrained(policy.config.vlm_model_name)
    # Ensure ends with newline (required by processor)
    language_text = language_instruction + "\n"
    lang_tokens = tokenizer(
        language_text,
        return_tensors="pt",
        padding="max_length",
        max_length=policy.config.tokenizer_max_length,
        truncation=True,
    )

    # Create complete batch
    batch = {
        "observation.images.camera1": image_tensor.unsqueeze(0),  # [1, 3, 256, 256]
        "observation.images.camera2": image_tensor.unsqueeze(0),  # [1, 3, 256, 256]
        "observation.images.camera3": image_tensor.unsqueeze(0),  # [1, 3, 256, 256]
        "observation.state": state,  # [1, state_dim]
        OBS_LANGUAGE_TOKENS: lang_tokens["input_ids"],  # [1, max_length]
        OBS_LANGUAGE_ATTENTION_MASK: lang_tokens[
            "attention_mask"
        ].bool(),  # [1, max_length] - must be bool
    }

    # Move to correct device
    device = next(policy.parameters()).device
    batch = {
        k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()
    }

    print_success("Input preparation complete")

    print("✅ Input preparation complete")
    print(f"   - Images: 3 views, each {image_tensor.shape}")
    print(f"   - State: {state.shape} (simulated robot state)")
    print(f"   - Language instruction: '{language_instruction}'")

    # 3. Execute inference
    print("\n🔄 Executing inference...")
    print("   Using select_action method (will handle preprocessing automatically)...")

    with torch.no_grad():
        try:
            # Use select_action, it will handle language tokenization etc.
            if hasattr(policy, "select_action"):
                action = policy.select_action(batch)
                output = {"action": action}
            else:
                # If no select_action, try direct forward (needs complete preprocessing)
                output = policy.forward(batch)

            print("\n✅ Inference successful!")
            print("=" * 70)

            if isinstance(output, dict):
                print(f"Output keys: {list(output.keys())}")

                if "action" in output:
                    action = output["action"]
                    print(f"\n🎯 Action info:")
                    print(f"   - Shape: {action.shape}")
                    print(f"   - Data type: {action.dtype}")
                    print(f"   - Value range: [{action.min():.4f}, {action.max():.4f}]")
                    print(f"   - First 10 values: {action.flatten()[:10].tolist()}")

                    print("\n" + "=" * 70)
                    print("✅ Success! Model can output Action!")
                    print("=" * 70)
                    return True
                else:
                    print(f"\nOutput content: {output}")
            else:
                print(f"\nOutput type: {type(output)}")
                if hasattr(output, "shape"):
                    print(f"Output shape: {output.shape}")
                    print(f"First 10 values: {output.flatten()[:10].tolist()}")
                    print("\n✅ Success! Model can output results!")
                    return True

        except Exception as e:
            print(f"\n❌ Inference failed: {e}")
            import traceback

            traceback.print_exc()
            return False


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
