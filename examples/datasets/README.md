# LeRobot recording and replay

From the repository root, record a dataset, then replay it to check the result:

```sh
uv run python -m examples.datasets.lerobot_franka record
uv run python -m examples.datasets.lerobot_franka replay
```

By default, the example uses Genesis on CPU without a viewer and records
60 frames at 20 Hz. The Franka arm moves sideways while its gripper closes.
No model weights or Hugging Face Hub access are needed.

Use `--frames` to change the duration, `-v` for the native viewer, and `--client`
for UnisisRender streaming. Existing datasets are not overwritten; choose another
`--output` for a new recording.

## Data

The dataset is saved to `outputs/datasets/local/franka_motion`.

| Field | Contents |
| --- | --- |
| `observation.state` | 7 arm angles (rad), 2 finger positions (m) |
| `action` | Absolute targets in the same named 9-joint order |
| `observation.images.front` | 640 × 480 RGB, H.264 video |

`unisis_episode.json` records the scene, backend, joint order and timing needed
for replay. Observations are captured before their paired actions; each action
is held for 25 physics steps of 0.002 s.

## Verification

Replay uses the same backend and scene, decodes RGB, and compares recorded and
replayed joint states. Error limits are 0.0001 rad for arm joints and 0.00001 m
for fingers. A mismatch fails the run.

Verification results are saved to `outputs/lerobot-franka/`: `record.png`,
`replay.png`, `report.json`, and `replay-errors.npz`. Use `--evidence` to choose
a different directory.

For MuJoCo, use matching arguments for both commands; replace `m` with `n`
for Newton:

```sh
uv run python -m examples.datasets.lerobot_franka record -b m --output outputs/datasets-m --evidence outputs/lerobot-franka-m
uv run python -m examples.datasets.lerobot_franka replay -b m --output outputs/datasets-m --evidence outputs/lerobot-franka-m
```

## Other recording paths

- [Basic recorder](../basic/record_lerobot.py): camera-and-action API example.
- [Synthesis](../synthesis/recorder/): task recording and replay.
- [Teleoperation](../teleop/): SO101 recording and episode replay.
- [Gallery](../gallery/): compose recorded and replayed images.

With `record_clock="wall"`, short gaps repeat samples; a backlog over one second
fails the episode rather than dropping time.
