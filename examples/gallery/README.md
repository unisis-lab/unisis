# Example gallery

Compose completed simulation runs into `outputs/gallery/examples.png`.
The composer uses Pillow, NumPy and Matplotlib. Prepare the
[Microduck runtime](../robot/microduck/) before running its command.

## Generate inputs

Run from the repository root:

```sh
uv run python -m examples.robot.so101.joint_control --steps 300 --screenshot outputs/gallery/raw/so101.png
uv run python -m examples.robot.franka.ik -b g --steps 300 --screenshot outputs/gallery/raw/franka.png
uv run python -m examples.sensors.camera.robot_views
uv run python -m examples.sensors.tactile.grasp_sphere
uv run python -m examples.teleop.keyboard.cartesian --replay-input --speed 0.12 --screenshot outputs/gallery/raw/keyboard.png
uv run --project profiles/microduck --locked python -m examples.robot.microduck.run --upstream outputs/dependencies/microduck-rl-genesis --seconds 5 --screenshot outputs/gallery/raw/microduck.png
uv run python -m examples.gallery.compose --tactile-run outputs/tactile-sphere
```

Outputs include `multiview.png`, `robots.png`, `tactile.png`, `teleop.png`
and their measurement plots. Source images remain in `outputs/gallery/raw/`
or the corresponding run directory. Repeated runs replace outputs.

## Optional panels

Complete the [dataset](../datasets/) and [policy](../policies/) examples first:

```sh
uv run python -m examples.gallery.compose --tactile-run outputs/tactile-sphere --dataset-run outputs/lerobot-franka --policy-run outputs/pi05-genesis-verified
```

This adds `dataset.png`, `dataset-trajectory.png` and `policy.png`.
The policy panel requires a successful released-placement report. Keep each
run's images, trace and report together; composition does not download models.

Use `--font` to select a typeface and `--microduck-report` to select a walking
report (default: `outputs/microduck/report.json`).
