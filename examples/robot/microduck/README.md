# Microduck

Uses the upstream [microduck-rl-genesis](https://github.com/Macmachi/microduck-rl-genesis)
runtime at `8d69de4f0bf29495db973eee1dd138540d4adf74`, including its BAM actuator
and ONNX walking policy. MuJoCo and Newton policy ports are not supported.

The isolated profile uses Genesis 1.2.2; do not install its requirements into
the main Genesis 1.7.0 environment.

## Prepare

The checkout includes robot meshes and three ONNX models of about 790 KB each.
Code is Apache-2.0; robot MJCF/meshes have a separate CC BY-NC-SA license.
See upstream `LICENSE` and `NOTICE`.

```sh
git clone https://github.com/Macmachi/microduck-rl-genesis.git outputs/dependencies/microduck-rl-genesis
git -C outputs/dependencies/microduck-rl-genesis checkout 8d69de4f0bf29495db973eee1dd138540d4adf74
uv sync --project profiles/microduck --locked
```

## Run

From the repository root:

```sh
uv run --project profiles/microduck --locked python -m examples.robot.microduck.run --upstream outputs/dependencies/microduck-rl-genesis --seconds 10 -v
```

- `--velocity 0.15 0 0.5`: forward m/s, lateral m/s, yaw rad/s. Use `0 0 0` to stand.
- `--vis --keyboard`: W/S change forward speed, A/D change yaw, Space stops.
- `--gpu`: opt into GPU; CPU is the default.
- `--client`: stream to UnisisRender.
- `--screenshot` and `--report`: save a render and motion measurements.
- `--seconds`: bound the run. Falls and numerical resets fail it.

The runner does not download files. To check the upstream observation contract:

```sh
uv run --project profiles/microduck --locked python outputs/dependencies/microduck-rl-genesis/tests/test_obs_contract.py
```
