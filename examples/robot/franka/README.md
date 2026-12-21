# Franka

Run from the repository root. Use `-b m|n|g` for MuJoCo, Newton or Genesis.

## Pick-and-place

```sh
uv run python -m examples.robot.franka.pick_place_cube -b g -v --keep-open --output outputs/pick-place/g.json
```

A 5 cm cube is lifted at least 8 cm, transported, released and checked for one
second within 2.5 cm XY / 1 cm Z of the target. Failures exit nonzero;
`--output` saves the trajectory, including partial runs.

This task uses CPU and the native viewer, without UnisisRender.
Omit `-v --keep-open` for headless execution; `--slow 2` slows viewer playback.

## IK tracking

```sh
uv run python -m examples.robot.franka.ik -b g -v
uv run python -m examples.robot.franka.ik -b g --steps 30
uv run --extra newton python -m examples.robot.franka.ik -b n --newton-solver steel --steps 30
```

Defaults: CPU, 500 steps, no renderer connection. Use `--gpu` for GPU,
`--client` for UnisisRender, `--steps 0` to run until exit, and
`--screenshot` to save an image.

Newton accepts `--newton-solver auto|xpbd|mujoco|steel`. Steel is experimental
and supports CPU or CUDA; macOS runs its CPU path. The default remains `auto`.
See the [Newton solver notes](../../README.md#newton-solvers).

## Related examples

- [Tactile fingers](../../sensors/tactile/franka_demo.py)
- [Keyboard teleoperation](../../teleop/keyboard/cartesian.py)
- [RealSense teleoperation](../../teleop/realsense/realsense_franka_genesis.py)
- [Manipulation tasks](../../synthesis/demo/)
- [Policy inference](../../policies/)
