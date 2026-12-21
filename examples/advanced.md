# Advanced examples and references

Run commands from the repository root. For small control examples, see the
[example index](README.md).

## Robot and scene demos

| Location | Contents |
| --- | --- |
| `basic/` | Recording and video API examples |
| `lab/` | Tabletop and laboratory YAML scenes |
| `robot/ik/` | UR5 and humanoid IK |
| `robot/locomotion/` | Go2, G1 and H1 policies; checkpoint and backend requirements vary |
| `robot/runners/` | Locomotion policy helpers |
| `teleop/agentic/` | Laya MLX / LLM planning |
| `teleop/webcam/`, `teleop/realsense/`, `teleop/anyteleop/` | Camera and hardware integrations; see [teleop](teleop/) |

Native Newton H1 and cable demos, and the pinned [Microduck runtime](robot/microduck/),
are backend references rather than portable Unisis examples.

## Synthesis and data generation

These Genesis workflows use `UnisisBaseEnv` and the assets submodule:

| Location | Purpose |
| --- | --- |
| `synthesis/scene_yaml/` | Scene configurations and `load_scene_yaml.py` |
| `synthesis/primitives/` | Control, grasp, contact and placement primitives |
| `synthesis/demo/` | Multi-stage tasks; `run.sh` provides a launcher menu |
| `synthesis/recorder/` | Task-dataset recording and replay |
| `synthesis/agent/` | Check generated task scripts, record, merge and replay datasets |
| `synthesis/libero/` | LIBERO-derived Genesis tasks and multi-worker trial runs |

```sh
uv run python -m examples.synthesis.scene_yaml.load_scene_yaml --scene-yaml examples/lab/franka_0_cube.yaml --steps 20
uv run python -m examples.synthesis.demo.franka_alphabet_soup_basket_demo
```

Scene YAML files contain relative asset paths. Preserve those paths when reusing a
scene. Dataset action units and camera conventions must match the selected robot
adapter; they are not interchangeable with native LIBERO observations/actions.

## Training and evaluation

| | Genesis synthesis | Native LIBERO |
| --- | --- | --- |
| Environment | Root simulation environment | Isolated `profiles/libero` |
| Record | `synthesis/{recorder,agent,libero}/record_*.py` | `unisis collect --runtime libero` |
| Train | `synthesis/train/train_smolvla_lerobot.py` | `unisis train --runtime lerobot-training` |
| Evaluate | `synthesis/eval/eval_smolvla_{libero,agent}.py` | `unisis eval --runtime libero` |

JSON workflow configs are in `workflows/`; dependency profiles are in
`profiles/libero`, `profiles/smolvla` and `profiles/lerobot-training` at the project
root. See [policy examples](policies/) for π0.5 and SO101 async inference.

```sh
uv run --project profiles/libero --locked unisis eval --config examples/workflows/eval-libero-pi05.json --run-dir outputs/pi05-libero
```

Synthesis evaluation requires a complete SmolVLA checkpoint with saved processors.
Use workflow adapters for other policy families.

### SmolVLA training

The training entry uses the official LeRobot CLI. LIBERO example:

```sh
uv run --extra train --with 'lerobot[smolvla]>=0.7.1' python -m examples.synthesis.train.train_smolvla_lerobot \
  --dataset.repo_id=lerobot/libero \
  --dataset.use_imagenet_stats=false \
  --policy.path=lerobot/smolvla_base \
  --policy.device=cuda --policy.empty_cameras=1 \
  --policy.train_expert_only=true --policy.freeze_vision_encoder=true \
  --policy.train_state_proj=true --policy.push_to_hub=false \
  --rename_map='{"observation.images.image":"observation.images.camera1","observation.images.image2":"observation.images.camera2"}' \
  --output_dir=outputs/train/smolvla_libero --job_name=smolvla_libero_batch64 \
  --steps=100000 --batch_size=64 --num_workers=4 --seed=1000 \
  --log_freq=200 --save_freq=20000 --env_eval_freq=0 --trackio.enable=false
```

Use `--dataset.root` for a local dataset, `--policy.path` for a local checkpoint,
and `--resume=true --config_path=<checkpoint>/pretrained_model/train_config.json`
to resume.
For offline execution, set `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1`
before starting Python. See `--help` for options. Camera names, action units and
controller conventions must match the checkpoint; this is not a SO101 preset.
