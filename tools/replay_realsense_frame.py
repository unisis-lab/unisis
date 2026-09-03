#!/usr/bin/env python3
"""Replay one project RGB-D fixture through MediaPipe and optionally UDP."""
from __future__ import annotations

import argparse
import json
import socket
import time
from pathlib import Path

from unisis.utils.realsense_frame_replay import PinholeIntrinsics, replay_rgbd_frame


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FIXTURES = PROJECT_ROOT / "tests" / "fixtures" / "franka_rgbd"
DEFAULT_HAND_MODEL = Path("/Users/wt/Documents/Projects/ego-human-demonstration/models/hand_landmarker.task")


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline MediaPipe + aligned-depth Franka packet replay")
    parser.add_argument("frame", choices=("palm_down", "palm_up", "sideways"))
    parser.add_argument("--fixtures", type=Path, default=DEFAULT_FIXTURES)
    parser.add_argument("--hand-model", type=Path, default=DEFAULT_HAND_MODEL)
    parser.add_argument("--udp-port", type=int, default=0, help="Send packet repeatedly to localhost when non-zero")
    parser.add_argument("--repeat", type=int, default=4)
    args = parser.parse_args()

    manifest = json.loads((args.fixtures / "manifest.json").read_text())
    frame = next(item for item in manifest["frames"] if item["name"] == args.frame)
    packet = replay_rgbd_frame(
        rgb_path=args.fixtures / frame["rgb"],
        depth_path=args.fixtures / frame["depth"],
        hand_model_path=args.hand_model,
        intrinsics=PinholeIntrinsics.from_mapping(manifest["intrinsics"]),
    )
    print(json.dumps(packet, separators=(",", ":")))
    if args.udp_port:
        payload = json.dumps(packet, separators=(",", ":")).encode()
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
            for _ in range(max(1, args.repeat)):
                sender.sendto(payload, ("127.0.0.1", args.udp_port))
                time.sleep(0.04)


if __name__ == "__main__":
    main()
