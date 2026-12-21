# SO101

Run from the repository root. Use `-b m|n|g` for MuJoCo, Newton or Genesis.

## Joint control and reaching

```sh
uv run python -m examples.robot.so101.joint_control -v
uv run python -m examples.robot.so101.joint_control --steps 300
uv run python -m examples.robot.so101.joint_control -b g -v --task reach --steps 301
```

Defaults: Genesis CPU, 500 steps. All six joint commands use radians, including
the revolute gripper; they are not LeRobot normalized motor commands.
The model is `assets/SO101/so101_new_calib.urdf`.

The reach task holds its target for one second and checks a 15 mm position
tolerance. Both modes check joint tracking within 0.15 rad.

Use `--gpu` for GPU or `--client --steps 3000` for UnisisRender streaming.
`--screenshot` saves physics RGB; `--screenshot-source unity --client` requests
client RGB and requires the [capture protocol](../../../docs/rendering.md#camera-output).

## Pick-and-place

```sh
uv run python -m examples.robot.so101.pick_place_cube -b g -v --keep-open --output outputs/so101-pick-place/g.json
```

The task moves a 30 mm cube from A to B. It checks a lift of at least 25 mm,
elevated transport, and one second of released placement within 15 mm XY / 5 mm Z
of B. Failures exit nonzero; `--output` saves the trajectory.

This task uses CPU, with no UnisisRender connection. Omit `-v --keep-open` for
headless execution. Newton's CPU solver is substantially slower.

The first run caches convex jaw decomposition under
`outputs/so101-pick-place/model/`; source assets are unchanged.

## Related examples

- [RealSense arm control](../../teleop/realsense/realsense_so101_pcb_cylinder.py)
- [Purple die scene with top/wrist cameras](../../teleop/realsense/realsense_so101_purple_die.py)
- [Record teleoperation](../../teleop/realsense/realsense_so101_purple_die_body_record.py)
- [SmolVLA asynchronous inference](../../policies/): `--smoke` tests mock transport; live inference needs a matching trained checkpoint.
