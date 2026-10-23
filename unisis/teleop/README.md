# unisis.teleop

Library code for teleop: input devices + retarget to robots.
Runnable demos live under `examples/teleop/`.

## Start RealSense tracker (camera side)

Must run **before** any RealSense-UDP Unisis demo. From the
`ego-human-demonstration` repo:

```bash
cd /Users/wt/Documents/Projects/ego-human-demonstration
bash run_native_demo.sh
```

Sends measured hand/body packets to `127.0.0.1:8765`
(`source=realsense-depth`).

## Then run a Unisis demo (CPU)

From the Unisis repo root, for example:

```bash
uv run python examples/teleop/realsense/realsense_franka_pcb_cylinder.py
uv run python examples/teleop/realsense/realsense_so101_pcb_cylinder.py
uv run python examples/teleop/realsense/realsense_shadow_hand_pcb_cylinder.py
```

More entries: `examples/teleop/README.md`.

## Layout here

| Path | Role |
|------|------|
| `devices/realsense/` | UDP packet → target boundary (`stream_franka`, `stream_shadow`) |
| `retarget/franka.py` | Franka / arm XYZ + multi-level orientation (approach lock + wrist roll) |
| `retarget/shadow.py` | Dexterous-hand retarget |
| `retarget/g1_upper_body.py` | G1 upper-body retarget |
| `devices/so101_remote/` | Real↔sim SO101 joints (HTTP state follow + UDP command) |
| `devices/keyboard/` etc. | Placeholders for other modalities |

## SO101 paper path: body → sim → USB follower (no leader)

Stop `lerobot-teleoperate` first (exclusive USB on the white follower).

```bash
# Terminal A — camera tracker (outside Unisis)
bash /Users/wt/Documents/Projects/ego-human-demonstration/run_native_demo.sh

# Terminal B — Unisis (sim IK drives follower)
bash scripts/run_so101_purple_die_body_teleop.sh
```

Flow: RealSense UDP (`source=realsense-depth`, port 8765) → Genesis SO101 IK →
`SO101_LOCAL_PORT` Feetech. Keyboard EE still works. Leader arm is unused.
On exit, local driver disables torque so the arm can be moved by hand.

## SO101 real arm → sim follow (observation)

Robot PC serves documented `GET /state` / `/events` (robo-server). On this Mac:

```bash
# Robot PC must already run: python server.py --host 0.0.0.0 --port 9870
# and bridge.py wrapping teleoperate/record.

SO101_STATE_URL=http://192.168.31.104:9870 \
  uv run python examples/teleop/realsense/realsense_so101_purple_die.py
```

When status is `live`, Genesis SO101 joints track the follower (deg → rad, gripper
`normalized_0_100` → sim gripper rad). `stale` / unreachable keeps the last teleop
path (RealSense / keyboard). Optional: `SO101_STATE_ROBOT_ID`, `SO101_STATE_HZ`.

## SO101 keyboard → remote real arm

Documented robo-server `GET /state` is **observation only** (real → readers).
Unisis publishes the **same `state.joints` schema** over UDP so a robot-PC
bridge can drive the follower:

```bash
# Robot PC (lerobot env): receive commands
python examples/teleop/so101_follower_udp_command_bridge.py --udp-port 9871

# This Mac: mock ingest self-test (optional)
uv run python -m unisis.teleop.devices.so101_remote.mock_server

# This Mac: SO101 teleop with remote publish
SO101_CMD_HOST=<robot-pc-lan-ip> SO101_CMD_PORT=9871 \
  uv run python examples/teleop/realsense/realsense_so101_purple_die.py
```

Units match the README: arm joints in **deg**, gripper **normalized_0_100**,
plus `position_rad` for the first five joints.
