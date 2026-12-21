# Teleoperation

Run commands from the repository root. Camera modes require the named hardware
and tracker dependencies; see the [device setup](../../unisis/teleop/README.md).

| Input | Entrypoint | Robot / requirements |
| --- | --- | --- |
| Keyboard (recommended) | `examples.teleop.keyboard.cartesian` | FR3, MuJoCo / Newton / Genesis; key window + native viewer or UnisisRender |
| Webcam | `examples.teleop.webcam.webcam_shadow_hand` | Shadow Hand, webcam + MediaPipe |
| RealSense | `examples.teleop.realsense.realsense_so101_pcb_cylinder` | SO101, RGB-D tracker |
| RealSense | `examples.teleop.realsense.realsense_franka_genesis` | Franka, RGB-D tracker |
| AnyTeleop | `examples.teleop.anyteleop.anyteleop_realsense_franka_genesis_pcb_cylinder` | Franka, RealSense + MediaPipe / dex-retargeting |

Start with the keyboard example:

```sh
uv run python -m examples.teleop.keyboard.cartesian --help
uv run python -m examples.teleop.keyboard.cartesian -b g -v
# Optional external renderer instead of the native viewer:
uv run python -m examples.teleop.keyboard.cartesian -b g --client
```

Arrow keys move in XY; N/M move up/down; J/K rotate; Space toggles the gripper.
Focus the keyboard window to send input; loss of focus clears held keys.
Custom synthesis YAML remains Genesis-only via `--scene-yaml`; that mode uses
the Genesis viewer (`-v`) and its existing robot adapter. The separate
`keyboard/franka_cable_keyboard_teleop.py` is a native Newton cable demo.

The SO101 follower bridges control physical hardware. Connecting a local
arm requires an explicit `SO101_LOCAL_PORT`; remote control requires
`SO101_SIM2REAL_URL`. Leave both unset for simulation-only use.
`SO101_LOCAL_DISABLE=1` overrides the local port and disables USB control.
The local follower checks calibration and reads joint positions before enabling
torque. A failed target send stops further commands; neither local nor remote
control automatically reconnects or re-enables. Resolve the failure and explicitly
call `enable()` again, or restart the example after checking the arm.

CPU and no renderer are the defaults. Live input requires `-v` or `--client`;
for a deterministic headless check, use:

```sh
uv run python -m examples.teleop.keyboard.cartesian --replay-input --speed 0.12 --screenshot outputs/gallery/raw/keyboard.png
```

This replays N, Left and gripper-toggle events and checks measured motion.
With `--screenshot`, the command saves `keyboard-start.png`, `keyboard-raised.png` (after N in replay) and
`keyboard.png` from the same close-up camera, plus `keyboard.json` containing the mode,
step count and measured initial/final end-effector positions. The
[gallery](../gallery/) composes these into one input-to-motion panel.
`--steps N` also bounds a live viewer session.

## HTTP model decisions

`examples.teleop.agentic.run_ai_teleop` uses the shared `unisis.teleop.contracts.DecisionBackend` contract
for local Laya, OpenAI-compatible chat services, and System One HTTP services.

To test a custom `DecisionBackend` offline against the frozen task suite without
starting remote model services, run:

```sh
uv run python -m examples.teleop.agentic.custom_decision_backend --task object_relative
```
Choose an individual model or the `combined` backend. In combined mode, the chat
model plans the current subtask and System One selects its next action. The
shared runner sends measured simulator state and execution feedback, validates a choice from
nine fixed actions, then executes it through the existing robot controller.
Translations are 5 mm in the world frame; the state names the gripper TCP and
hand origin separately. These inputs are structured state, not camera images.
This decision interface does not route either model into π0.5's continuous policy.

For remote model services, Qwen3.8-27B uses OpenAI Chat Completions on
port 9000. Decision (`d3-turbo`) uses `POST /v1/systemone` on loopback port 18999.
The latter accepts typed `questions` and returns `choice`, `probabilities`, and
optional `confidence` under `answers`; it is not a Chat Completions endpoint.
The adapters invoke the existing services without loading model weights locally.

Set `MODEL_SSH_HOST` to the SSH host for your remote model services, then
forward the existing services in a separate terminal:

```sh
ssh -N -o ExitOnForwardFailure=yes \
  -L 19000:127.0.0.1:9000 -L 18999:127.0.0.1:18999 "${MODEL_SSH_HOST:?Set MODEL_SSH_HOST}"
```

Copy `unisis/ai.example.yaml` to the ignored `unisis/ai.yaml` if no local config
exists, or merge its `ai.profiles.qwen-http` entry into the existing config.
Credentials remain in environment variables or that ignored file. Select a
profile with `--profile`, `UNISIS_LLM_PROFILE`, or `ai.profile` (in that order).
Individual `UNISIS_LLM_*` variables override the selected profile field by field.
`extra_body` carries server-specific options such as disabling thinking; these
are configuration, not behavior inferred from the model name.

```sh
.venv/bin/python -m examples.teleop.agentic.run_ai_teleop \
  --backend llm --profile qwen-http --headless --max-decisions 4 \
  --task 'Raise the gripper TCP along world +Z; keep X and Y unchanged.' \
  --trace outputs/agentic/qwen-raise.jsonl

UNISIS_DECISION_MODEL=d3-turbo \
.venv/bin/python -m examples.teleop.agentic.run_ai_teleop \
  --backend decision --decision-endpoint http://127.0.0.1:18999/v1/systemone \
  --headless --max-decisions 4 \
  --task 'Raise the gripper TCP along world +Z; keep X and Y unchanged.' \
  --trace outputs/agentic/decision-raise.jsonl

UNISIS_DECISION_MODEL=d3-turbo \
.venv/bin/python -m examples.teleop.agentic.run_ai_teleop \
  --backend combined --profile qwen-http \
  --decision-endpoint http://127.0.0.1:18999/v1/systemone --plan-interval 4 \
  --headless --max-decisions 20 \
  --task 'Raise TCP Z to at least 0.275 m, then move left until TCP Y reaches 0.020 m, then hold.' \
  --trace outputs/agentic/combined-stages.jsonl
```

Combined mode refreshes the subtask on the first decision, after each planning
interval, when the task changes, or after rejected execution feedback. Both
stages receive current measured state; the selector preserves the original goal
alongside the current subtask. Planning and selection failures propagate through
the same bounded error handling. There is no automatic fallback to another model
or model-declared task success. The planner's instruction is recorded with each
selected action so coordination can be inspected independently of API connectivity.

Omit `--headless` for the Genesis viewer; Esc stops the loop. Decision also reads
`UNISIS_DECISION_ENDPOINT`, `UNISIS_DECISION_API_KEY` (optional bearer key),
`UNISIS_DECISION_TIMEOUT_S`, and `UNISIS_DECISION_MODEL`. The model field on this
server does not route inference: when configured, the client checks the actual
response model. No HTTP inference retry is made by the Decision adapter; the
Qwen example profile also sets SDK retries to zero. Unknown actions, malformed
probabilities, HTTP failures, and timeouts never become robot commands. Three
consecutive model errors exit with status 2.

Use a new trace path for each run. Trace records include configured/service model
identities, observations, chosen actions, measured motion, and API timing. `decision_limit`
means the requested number of decisions completed; it is not a grasp/place
success metric. Compare models using the same scene, task, action set, and
physical acceptance criteria.

### Paired task evaluation

Run the frozen five-task suite with all three HTTP modes:

```sh
UNISIS_DECISION_MODEL=d3-turbo \
.venv/bin/python -m examples.teleop.agentic.evaluate_models \
  --profile qwen-http --repeats 2 --output outputs/remote-model-tasks/run-1
```

The output directory must be new. Each episode starts a separate Genesis CPU
process with the same Franka scene; model order rotates across tasks/repeats.
The default matrix contains 30 episodes with fixed budgets:

| Task | Measured requirement | Decisions |
| --- | --- | ---: |
| `negative_yz` | Move right, then down, preserving completed axes | 24 |
| `xyz_stages` | Reach X, then Y, then Z thresholds in order | 32 |
| `object_relative` | Reach two horizontal bands relative to the block | 24 |
| `close_move_open` | Close fingers, move, then reopen in place | 24 |
| `out_and_back` | Complete exactly one outgoing/return sequence, then hold | 24 |

These tasks exercise motion and empty-space gripper control. The block must
remain stationary; object-relative alignment does not assess grasping. Full
instructions and numerical criteria live in `task_suite.py`. Evaluation checks
measured TCP and finger opening, stage order, fixed-axis tolerances, and three
final stable hold steps. Early stage changes and restarting after completion
remain failures even if the final coordinates happen to satisfy the goal.
The evaluator does not send stage labels or success signals to the models.

`manifest.json` freezes the prompts, budgets, runtime versions, source hashes,
model configuration fingerprint, and planned order. `results.json` is updated
after every episode; each episode retains its log and JSONL trace. The matrix
checks paired initial observations and stops if source/configuration changes.
Exit status 2 includes task failures as well as execution errors; inspect the
per-episode evaluation and process status. Failures and timeouts remain in the
episode denominator. `--tasks` selects a subset; `--episode-timeout-s` bounds
each child process without replaying failed inference requests.

Trace timings distinguish `inference_ms` (including network), `control_ms`,
`simulation_ms` (only physical stepping), and `step_wall_ms` (through the final
observation, excluding trace writes, printing, and pacing). Process wall time
also includes initialization. Timing summaries cover recorded steps; a request
interrupted by process timeout has no completed step timing. Repeats sample the
existing services; they do not claim deterministic model sampling or dedicated
GPU latency.

This compares complete backend implementations: the chat selector retains four
turns, System One sees current state plus previous feedback, and the combined
backend retains its current subtask. History differences are recorded explicitly
because they affect tasks such as returning and then staying at the start.
