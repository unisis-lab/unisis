# AgenticRobotic keyboard teleop

Load a Scene YAML and control one robot's end effector in the Genesis viewer.
The default scene has a Franka arm and a small wood-colored block on the ground.

From the repository root:

```bash
uv run python examples/AgenticRobotic/keyboard_teleop.py
```

Load another YAML with `--scene-yaml PATH`. If it contains multiple robots, add
`--robot NAME`. Robot entities must use `robot: true` and a supported
`robot_adapter`; the first version uses the Genesis backend and includes a
Franka scene. Set translation speed with `--speed METERS_PER_SECOND`.

| Key | Action (Genesis world frame) |
| --- | --- |
| Up / Down | Forward / back (`+X` / `-X`) |
| Left / Right | Left / right (`+Y` / `-Y`) |
| N / M | Up / down (`+Z` / `-Z`) |
| Space | Toggle gripper open / closed |
| Esc | Quit |

Click the Genesis viewer before using the keys. Multiple movement keys can be
held together. The controller keeps the initial end-effector orientation and
commands small IK steps at 50 Hz. Unreachable steps are skipped; this simple
interface controls gripper opening and closing without an autonomous grasp
routine.

`TeleopAction(delta_xyz=(dx, dy, dz), gripper="keep")` in `teleop.py` is the
fixed command interface. `delta_xyz` is a per-update translation in meters in
the Genesis world frame; `gripper` is `"keep"`, `"open"`, or `"close"`.
`TeleopController.apply(action)` submits the targets, and the caller advances
the simulation afterward.

## Local AI teleop

On an Apple Silicon Mac, install the optional Laya MLX dependency:

```bash
uv sync --extra agentic-robotic
```

The AI runner defaults to the `aac6fef/laya-multilingual-mlx` checkpoint. On
first use, `laya-mlx` downloads its weights from Hugging Face; later runs use
the cached files. The model is only loaded when the AI runner starts.

```bash
uv run --extra agentic-robotic python examples/AgenticRobotic/run_ai_teleop.py \
  --task "把夹爪移动到木块上方" \
  --trace output/agentic_robotic/decisions.jsonl
```

`--scene-yaml`, `--robot`, `--max-decisions` and `--step-ms` are also available.
Press Esc in the Genesis viewer to stop early. Each decision reads the current
end-effector pose, measured gripper opening, and object poses. Laya selects one
of nine fixed actions: six 5 mm translations, open, close, or hold. The runner
validates the selected action, submits it through `TeleopController`, advances
the scene, and passes execution feedback into the next decision. A failed
model request holds position; repeated model failures stop the run.
Each console update shows the selected action and the probability of every
available action.

Every object is labelled with its scene YAML `name` (else `id`), so
`wood_block` is what the model sees — not its numeric Genesis id. Give objects
descriptive ids and word the task around them. Laya does not read or reason
over the task: one forward pass scores each of the nine action descriptions
against the state, so the axes and offset signs live in `ai/actions.py` and the
question in `ai/laya_mlx_backend.py` stays a single short sentence. Keep the
whole question head under `head_max_len` tokens (256 for the current
checkpoint), otherwise the instruction is truncated first.

The backend interface is `DecisionBackend.decide(DecisionRequest) -> Decision`
in `ai/contracts.py`. The model consumes simulator state, not camera images.
This first action set only translates the gripper and opens or closes it; it
does not plan wrist rotations or a complete grasp.
