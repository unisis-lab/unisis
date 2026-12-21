# Policy examples

## π0.5 in Genesis

Checkpoint: [lerobot/pi05-libero](https://huggingface.co/lerobot/pi05-libero),
revision `9ba5431256f4136a01c224ab0307b0d3035cc92c`.
It expects two RGB views, eight state values and a task instruction, and returns
seven normalized actions. This Franka checkpoint is not compatible with SO101.

Weights are about 9.35 GB. The tokenizer requires access to
[google/paligemma-3b-pt-224](https://huggingface.co/google/paligemma-3b-pt-224)
and local `hf auth login`. Keep tokens out of configs.

```sh
# Check the cache, or explicitly download:
uv run python -m examples.policies.prepare_pi05
uv run python -m examples.policies.prepare_pi05 --download
uv sync --project profiles/pi05 --locked

# Check the scene without loading a model:
uv run python -m examples.policies.pi05_genesis --check-scene --output outputs/pi05-genesis-check
# Run with cached weights:
uv run python -m examples.policies.pi05_genesis --steps 280 --device cpu --output outputs/pi05-genesis/seed-0 --screenshot outputs/pi05-genesis/seed-0/overview.png
```

Use `--device mps` on Apple Silicon or `--device cuda` on NVIDIA hardware.
The model runs in the isolated `pi05` environment; Genesis stays in the root
environment. Inference does not download weights.

The root and PI05 environments use PyTorch 2.15 with LeRobot 0.7.
The example config selects `options.noise_device="cpu"`: a dedicated CPU
generator draws standard-normal float32 noise once per action chunk and passes
it to LeRobot's official `select_action(noise=...)` API. The model runs on the
selected device. This avoids depending on the
[MPS sampling implementation changed in PyTorch 2.13](https://github.com/pytorch/pytorch/pull/182386).
Use `--seed 0` to set the episode seed, or `--noise-device policy` to compare
against native policy-device sampling. Matching seeds alone do not guarantee
identical model outputs across PyTorch versions or hardware.

The rigid-placement task adapter maps actions to ±0.05 m translation and ±0.5 rad
rotation through Genesis IK, not LIBERO's OSC dynamics. It also converts camera,
grasp-center and finger conventions. The default scene is alphabet soup. Other
scenes must declare one positive BDDL `In` goal for a rigid object and an explicit
receiver region; articulated tasks and compound goals require their own adapter.
The gripper follows LIBERO's position-actuator targets at each 2 ms physics
step, including its command ramp, damping and force limits. It uses the dedicated
`LiberoPolicyEvalEnv`; generic replay's constant grasp-force mode has different
control semantics. The arm continues to use Genesis IK and joint position control.

The simulation Panda asset also has different hand/finger geometry from native
LIBERO. Its physical grasp point is 6.5 mm farther along the hand axis at the
same arm joints. Observations and control use that same physical point; changing
only the reported TCP offset would not align the underlying collision geometry.

The policy environment checks canonical LIBERO object assets for the native
inertia selection. Older `*_unisis_visual.xml` files counted visual meshes toward
mass and inertia after moving collision geometry to group 3. Check or regenerate
these assets with the native profile:

```sh
uv run --project profiles/libero --locked python -m examples.policies.convert_libero_assets --check
uv run --project profiles/libero --locked python -m examples.policies.convert_libero_assets --in-place
```

The converter preserves geometry, contact parameters and explicit inertias. It
only accepts standard rigid-object conversions and rejects custom edits; scene,
articulated and mirrored assets have separate contracts. Episode metadata includes
SHA256 hashes of the actual top-level entity XML files, including the resolved
Panda preset; included XML, mesh and texture dependencies are not hashed.

Outputs under `outputs/pi05-genesis/` include `report.json`, `trace.jsonl`,
camera PNGs and `initial_observation.npz`. Success requires release and one
second of stable placement, in addition to the LIBERO region predicate.
The report records the seed, noise source, and each CPU noise chunk's SHA256.
`--output` changes the directory; each check or episode requires a fresh directory.

`--client` enables UnisisRender streaming. `--screenshot-source unity --client`
uses client RGB for the overview; model inputs still use physics cameras.
See [capture requirements](../../docs/rendering.md#camera-output).

## π0.5 in Newton / Steel

Use the same cached official checkpoint, scene, observations and normalized actions:

```sh
uv run --extra newton python -m examples.policies.pi05_newton --check-scene --output outputs/pi05-newton-check
uv run --extra newton python -m examples.policies.pi05_newton --device mps --seed 0 --output outputs/pi05-newton/seed-0
```

The simulation runs on CPU with explicit Steel selection; `--device` selects the
model's inference device. The policy entrypoint selects Steel's `rows` drive mode
to enforce full actuator effort limits and reserves 1024 articulation constraint
rows for this scene's dense object/ground contacts. Capacity overflow and nonfinite
physics abort the episode. The repository's general Newton solver default is unchanged.

The Newton policy entrypoint defaults to the official `ControllerOperationalSpace`,
which controls the grasp point with joint torques at 500 Hz. `--arm-controller ik`
selects the previous IK and joint-position path for comparison; Genesis continues
to use IK. The report and policy contract identify the selected controller.
Newton's OSC differs from native
robosuite in orientation error, nullspace projection and Coriolis compensation;
this remains an experimental simulation transfer.

The gripper uses the same 2 ms
LIBERO target ramp, passive damping, armature and 20 N force limit as the Genesis
adapter. Steel CPU does not support joint dry friction: this transfer explicitly
sets finger frictionloss to zero and records the difference in its output.
Robot gravity compensation preserves scene gravity for the objects. Front and
moving wrist images come from Newton's renderer; the imported floor preserves its
authored texture and collider. Rendering and contact dynamics still differ from
native LIBERO, so this is a simulation transfer, not a native benchmark result.

Policy cameras retain ambient lighting by default. `--newton-lighting directional`
enables Newton's official single directional light for controlled comparisons;
it does not reconstruct LIBERO's two positional lights. `--newton-lighting ambient`
selects the baseline explicitly. Reports record each camera's light direction and
shadow setting. Lighting changes RGB without changing physics, and needs live
policy evaluation before drawing conclusions about task performance.

The completion criterion remains model-commanded release followed by one second
of stable placement inside the native goal region. Each seed needs its own output
directory; loading, stepping, or a region hit while holding the object is insufficient.

## Native LIBERO

The scene exporter supports `--suite`, `--task-id`, `--initial-state-index`,
`--seed`, `--output` and `--reference-output`. It selects the scene template by
the native task name, uses the native language instruction, and copies the actual
BDDL source with its hash. The defaults still select `libero_object` task 0.
Other tasks require explicit output paths. Use separate reference directories
and scene filenames:

```sh
for state in 1 2; do
  uv run --project profiles/libero --locked python -m examples.policies.export_libero_scene \
    --initial-state-index "$state" --seed 0 \
    --output "outputs/pi05-initial-states/state-$state.yaml" \
    --reference-output "outputs/pi05-initial-states/reference-$state"
done
uv run --extra newton python -m examples.policies.pi05_batch \
  --backend newton --device mps --seeds 0 1 2 \
  --scenes outputs/pi05-initial-states/state-1.yaml outputs/pi05-initial-states/state-2.yaml \
  --output outputs/pi05-initial-states/evaluation-1
```

The batch reuses one model worker and gives each scene/seed its own directory.
Nonempty episode outputs are rejected before model loading. Task timeouts remain
failed outcomes and the batch exits with code 2; runtime errors abort without
retrying stateful actions. `--backend genesis` uses the same batch interface.
The report's `native_reference.initial_state_index` identifies the imported
initial state; `seed` selects policy noise and, by default, simulator randomness.
Use `--simulation-seed 0` to hold simulator randomness fixed while varying policy
seeds. Some native initial states differ only
slightly, so inspect their actual poses before making layout-generalization claims.

For a native-versus-Newton comparison, export the same tasks and use the same
policy-noise seeds, execution horizon, instruction and step limit:

```sh
for task in 1 4 7; do
  uv run --project profiles/libero --locked python -m examples.policies.export_libero_scene \
    --suite libero_object --task-id "$task" --initial-state-index 0 --seed 0 \
    --output "outputs/pi05-cross-task/scenes/object-$task-state-0.yaml" \
    --reference-output "outputs/pi05-cross-task/native-reference/object-$task-state-0"
done
uv run --project profiles/libero --locked python -m examples.policies.pi05_libero_batch \
  --scenes outputs/pi05-cross-task/scenes/object-1-state-0.yaml \
    outputs/pi05-cross-task/scenes/object-4-state-0.yaml \
    outputs/pi05-cross-task/scenes/object-7-state-0.yaml \
  --seeds 0 1 2 --device mps --execution-horizon 10 --steps 280 \
  --output outputs/pi05-cross-task/native-validation-1
uv run --extra newton python -m examples.policies.pi05_batch \
  --backend newton --arm-controller osc --simulation-seed 0 \
  --scenes outputs/pi05-cross-task/scenes/object-1-state-0.yaml \
    outputs/pi05-cross-task/scenes/object-4-state-0.yaml \
    outputs/pi05-cross-task/scenes/object-7-state-0.yaml \
  --seeds 0 1 2 --device mps --noise-device cpu --execution-horizon 10 --steps 280 \
  --output outputs/pi05-cross-task/newton-validation-1
```

Run the model batches sequentially on hosts with limited memory. The native
runner uses each scene's recorded native reset seed and initial-state index;
`--seeds` varies only policy noise. Add `--check-scene` to its command, with a
fresh output directory, to validate resets and native stepping without a model.
It records LIBERO's first goal/termination signal separately, then continues
through the official environment API to measure commanded release, finger
opening of at least 0.07 m, and object motion at most 0.001 m per control tick for
20 consecutive ticks. It leaves the native physics horizon and success predicate
unchanged and verifies that subsequent steps advance without an automatic reset.
This stricter placement measurement is distinct from the native benchmark's
first-success metric. Timeouts remain failed trials; runtime errors abort.

Regenerate the scene from native LIBERO, or evaluate in native LIBERO:

```sh
uv sync --project profiles/libero --locked
uv run --project profiles/libero --locked python -m examples.policies.export_libero_scene
uv run --project profiles/libero --locked unisis eval --config examples/workflows/eval-libero-pi05.json --run-dir outputs/pi05-libero
```

LIBERO may download benchmark assets on first use, separately from model weights.

## SO101 legacy async inference (LeRobot 0.6.1)

This example retains LeRobot 0.6.1's gRPC protocol in an explicit, isolated
runtime. The main environment and PI05 use LeRobot 0.7; its Zenoh-based
`lerobot-policy-server` is a different protocol and cannot serve this client.
There is no automatic downgrade or fallback when running from the main environment.

```sh
uv sync --project profiles/lerobot-async --locked
uv run --project profiles/lerobot-async --locked python -m examples.policies.so101_purple_die_lerobot_async --smoke
```

This tests transport with a mock server. Live inference requires a trained SO101
checkpoint matching the camera names and motor normalization. In a separate
LeRobot **0.6.1** server environment with the checkpoint's policy dependencies:

```sh
python -m lerobot.async_inference.policy_server --host=127.0.0.1 --port=8080
```

Pass `--server-address=127.0.0.1:8080` and the server-side checkpoint path to the
client, keeping the same `uv run --project profiles/lerobot-async --locked` prefix;
see its `--help`. Use a trusted network or an SSH tunnel.
Simulation is headless by default; `-v` opens the native viewer and `--client`
enables UnisisRender.

Run the legacy queue and receiver regressions in that runtime as well:

```sh
uv run --project profiles/lerobot-async --locked python -m unittest discover -s tests -p test_async_policy_queue.py
uv run --project profiles/lerobot-async --locked python -m unittest discover -s tests -p test_audit_regressions.py
```

These legacy-only tests are explicitly skipped in the LeRobot 0.7 environment;
the main suite checks that incompatible use fails before opening a connection.

## JSON policy server

`smolvla_policy_server.py` serves `unisis.policies.json_rpc.RemotePolicyClient`, not the
SO101 async client. Its protocol is `unisis.json_policy`; deploy matching client
and server versions.

For a self-contained closed-loop check without downloading checkpoint weights, run:

```sh
uv run python -m examples.policies.json_rpc_closed_loop -b g --steps 35
```

`--model` must identify a trained checkpoint with saved processors.
Requests contain `observation.state`, `observation.images.<camera>` and `task`.
Images must match the checkpoint's HWC dimensions with RGB integers in [0,255].
The message limit is 64 MiB.
