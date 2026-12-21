# Teleop devices

Runnable examples and keyboard controls: [examples/teleop](../../examples/teleop/).

## RealSense input

Start the tracker from the separate `ego-human-demonstration` checkout:

```bash
export MSTELEOP_TRACKER=/path/to/ego-human-demonstration/run_native_demo.sh
bash "$MSTELEOP_TRACKER"
```

It sends measured hand/body packets to `127.0.0.1:8765`
with `source=realsense-depth`. Then, from the Unisis repository root:

```bash
uv run python -m examples.teleop.realsense.realsense_franka_pcb_cylinder
uv run python -m examples.teleop.realsense.realsense_so101_pcb_cylinder
uv run python -m examples.teleop.realsense.realsense_shadow_hand_pcb_cylinder
```

## SO101 physical follower

Leave `SO101_LOCAL_PORT` and `SO101_SIM2REAL_URL` unset for simulation-only use.
`SO101_LOCAL_DISABLE=1` disables local USB control even when a port is set.

For a local Feetech follower, stop other USB controllers first, then set its port:

```bash
SO101_LOCAL_PORT=/dev/tty.usbmodemYOUR_DEVICE \
  uv run python -m examples.teleop.realsense.realsense_so101_purple_die_body_record --record 50
```

This sends simulated joint targets to the real arm. No leader arm is used.
The driver checks calibration and reads feedback before enabling torque.
For remote control, set `SO101_SIM2REAL_URL` instead; local USB takes priority.
Use a trusted network or a secure tunnel.

A send failure stops commands. After checking the arm, explicitly re-enable the
driver or restart; it does not automatically reconnect.

## Observe a real arm in simulation

With the robot PC's state server and teleoperation bridge running:

```bash
SO101_STATE_URL="http://<robot-pc-lan-ip>:9870" \
  uv run python -m examples.teleop.realsense.realsense_so101_purple_die
```

This reads `GET /state`; it does not command the real arm. Arm values convert
from degrees to radians and gripper values from normalized 0–100 to simulation
radians. When state is stale or unreachable, control falls back to the
RealSense/keyboard path. Optional settings: `SO101_STATE_ROBOT_ID`, `SO101_STATE_HZ`.
