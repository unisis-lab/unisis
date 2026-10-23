"""Robot-PC companion: UDP joint commands → LeRobot SO101 follower ``send_action``.

Run on the machine that owns ``/dev/ttyACM*`` (same host as robo-server).
Receives protocol-aligned state JSON from Unisis sim (``SO101_CMD_HOST``).

Example (lerobot conda):

    python examples/teleop/so101_follower_udp_command_bridge.py \\
      --udp-port 9871 \\
      --robot.port=/dev/ttyACM0 \\
      --robot.id=d6012_follower_arm

Without lerobot installed, ``--dry-run`` only prints converted ``*.pos`` actions.
"""
from __future__ import annotations

import argparse
import json
import socket
import time
from typing import Any


SO101_JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)


def state_to_action(state: dict[str, Any]) -> dict[str, float]:
    joints = state.get("joints") or {}
    action: dict[str, float] = {}
    for name in SO101_JOINT_NAMES:
        entry = joints.get(name) or {}
        if "position" not in entry:
            raise KeyError(f"missing joints.{name}.position")
        action[f"{name}.pos"] = float(entry["position"])
    return action


def main() -> None:
    parser = argparse.ArgumentParser(
        description="UDP SO101 command bridge → LeRobot follower send_action"
    )
    parser.add_argument("--udp-host", default="0.0.0.0")
    parser.add_argument("--udp-port", type=int, default=9871)
    parser.add_argument("--robot-id", default="d6012_follower_arm")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--robot.port", dest="robot_port", default="/dev/ttyACM0")
    parser.add_argument("--robot.id", dest="robot_lerobot_id", default=None)
    args = parser.parse_args()
    robot_id = args.robot_lerobot_id or args.robot_id

    follower = None
    if not args.dry_run:
        try:
            from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        except ImportError as exc:
            raise SystemExit(
                "lerobot not importable; use --dry-run on this machine or run "
                "inside the lerobot conda env"
            ) from exc
        cfg = SO101FollowerConfig(port=args.robot_port, id=robot_id)
        follower = SO101Follower(cfg)
        follower.connect()
        print(f"connected follower id={robot_id} port={args.robot_port}", flush=True)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((args.udp_host, int(args.udp_port)))
    sock.settimeout(1.0)
    print(
        f"listening UDP {args.udp_host}:{args.udp_port} for protocol state JSON",
        flush=True,
    )
    last_seq = -1
    try:
        while True:
            try:
                raw, addr = sock.recvfrom(65535)
            except socket.timeout:
                continue
            try:
                payload = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            state = payload.get("state") if isinstance(payload.get("state"), dict) else payload
            if not isinstance(state, dict) or "joints" not in state:
                continue
            if state.get("robot_id") and state["robot_id"] != robot_id:
                continue
            seq = int(state.get("sequence") or 0)
            if seq and seq <= last_seq:
                continue
            last_seq = seq
            try:
                action = state_to_action(state)
            except KeyError:
                continue
            if args.dry_run or follower is None:
                print(
                    f"from {addr} seq={seq} action={ {k: round(v, 2) for k, v in action.items()} }",
                    flush=True,
                )
                continue
            follower.send_action(action)
    except KeyboardInterrupt:
        pass
    finally:
        sock.close()
        if follower is not None:
            try:
                follower.disconnect()
            except Exception:
                pass


if __name__ == "__main__":
    main()
