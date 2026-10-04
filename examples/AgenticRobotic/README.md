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
Franka scene. Set translation speed with `--speed METERS_PER_SECOND` and
rotation speed with `--rotation-speed RADIANS_PER_SECOND` (default: 0.5).

| Key | Action (translation in Genesis world frame) |
| --- | --- |
| Up / Down | Forward / back (`+X` / `-X`) |
| Left / Right | Left / right (`+Y` / `-Y`) |
| N / M | Up / down (`+Z` / `-Z`) |
| J / K | Rotate about the end effector's local Z axis (positive / negative) |
| Space | Toggle gripper open / closed |
| Esc | Quit |

Click the Genesis viewer before using the keys. Multiple movement keys can be
held together, including translation and rotation. J and K cancel each other
when held together. The controller holds the current target orientation when
neither rotation key is pressed and commands small IK steps at 50 Hz.
Unreachable steps are skipped; this simple interface controls gripper opening
and closing without an autonomous grasp
routine.

Keyboard closing first uses position control for one second of simulation time,
then continuously applies the adapter's configured grasp force until opened.
For Franka, the default is -3 N per finger. Override it with
`robot_adapter_kwargs.grasp_force: [-5.0, -5.0]` on the robot entity in the scene
YAML if needed. Opening clears the force and cancels any pending force activation.

`TeleopAction(delta_xyz=(dx, dy, dz), gripper="keep", delta_yaw_rad=0.0)` in
`teleop.py` is the fixed command interface. `delta_xyz` is a per-update translation in meters in
the Genesis world frame; `gripper` is `"keep"`, `"open"`, or `"close"`.
`delta_yaw_rad` is a per-update rotation in radians about the end effector's
local Z axis, using the right-hand rule. Its default of zero preserves
orientation.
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

## LLM teleop

Use `--backend llm` to replace Laya with an OpenAI-compatible chat model.
This path uses the existing `unisis.utils.llm_config.LLMConfig` and chat client;
it does not require the `agentic-robotic` extra or MLX. The default backend
remains `laya`.

Configure all three environment variables with your provider's values:

```bash
export UNISIS_LLM_BASE_URL="<OpenAI-compatible API base URL>"
export UNISIS_LLM_MODEL="<model name>"
export UNISIS_LLM_API_KEY="<your API key>"
export UNISIS_LLM_TIMEOUT_S="30"

uv run python examples/AgenticRobotic/run_ai_teleop.py \
  --backend llm \
  --task "把夹爪移动到 wood_block 上方 10 厘米处" \
  --max-decisions 100 \
  --trace output/agentic_robotic/llm_decisions.jsonl
```

Alternatively, use the existing local, gitignored `unisis/ai.yaml` configuration
with `ai.base_url`, `ai.model`, `ai.api_key`, and optionally `ai.timeout_s`.
If the variables are stored in a local `.env` file, launch with
`uv run --env-file .env python examples/AgenticRobotic/run_ai_teleop.py`
followed by the same arguments above; `--env-file` belongs after `run`.
The simulator dependencies are still required.

The LLM receives the task, current TCP position, IK link pose, gripper opening,
object poses, offsets relative to the TCP, previous execution feedback, and the
last four decision turns. It returns `action_id` and a short `reason` as JSON. The backend
validates that action against the same nine choices; the runner executes it and
collects fresh feedback. Reasons appear in the console and JSONL trace. Action
probabilities are omitted because a generated explanation is not a calibrated
action distribution. Invalid output or a failed request uses the runner's
existing failure handling, stopping after three consecutive model errors.
The viewer is pumped while waiting for the API; Esc prevents the pending
decision from executing, though the request may take until its timeout to end.

`observation.tcp_position` is the adapter's grasp-center position, computed as
the IK link position plus its rotated local tool offset using
`hand_pose_to_grasp_center`. For the default Franka, the local offset from
`hand` is `[0, 0, 0.103]` meters. The LLM uses this TCP position and
`object_offsets_from_tcp_xyz_m` for alignment; `end_effector_position` still
describes the IK link origin for diagnostics. IK control and Laya's link-based
state remain unchanged. Execution feedback's `actual_delta_xyz` is measured
at the IK link origin. Object positions remain reference positions, so TCP
conversion does not add object surface heights.

Start with moving above a named object to evaluate task understanding and
feedback. Each 5 mm move costs a model request, so this interface is best for
initial experiments, not fast control. `--step-ms` controls simulation advance
per action, not API latency. `hold` keeps the current targets; it does not end
the run automatically or verify task success. Object centers alone do not
describe grasp points, geometry, or contact, so a complete pick-and-place task
will need richer observation and higher-level, locally executed skills.
