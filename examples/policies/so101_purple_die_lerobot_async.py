#!/usr/bin/env python3
"""SO101 purple-die scene + legacy LeRobot 0.6.1 gRPC policy client.

LeRobot 0.7's remote server uses Zenoh and is not compatible with this example.

Smoke (no GPU / no remote server)::

    uv run --project profiles/lerobot-async --locked python -m examples.policies.so101_purple_die_lerobot_async --smoke

Against a remote policy server (sim still local)::

    uv run --project profiles/lerobot-async --locked python -m examples.policies.so101_purple_die_lerobot_async \\
      --server-address=127.0.0.1:8080 \\
      --pretrained-path="$LEROBOT_PRETRAINED_PATH" \\
      --policy-type=smolvla \\
      --policy-device=cuda -v
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_TASK = "Pick up the purple die and place it in the tray."


def _run_smoke(
    server_address: str | None, pretrained_path: str, policy_type: str
) -> int:
    from unisis.policies.lerobot_async import (
        AsyncPolicyClient,
        AsyncPolicyClientConfig,
        pack_so101_raw_observation,
    )
    owned = None
    client = None
    address = server_address
    if not address:
        from unisis.policies.lerobot_async.mock_server import MockPolicyServer

        owned = MockPolicyServer(host="127.0.0.1", port=0, actions_per_chunk=8)
        address = owned.start()
        print(f"[SMOKE] mock policy server at {address}", flush=True)

    try:
        client = AsyncPolicyClient(
            AsyncPolicyClientConfig(
                server_address=address,
                policy_type=policy_type,
                pretrained_name_or_path=pretrained_path or "/tmp/smoke_pretrained",
                actions_per_chunk=8,
                policy_device="cpu",
                client_device="cpu",
                chunk_size_threshold=1.0,
            )
        )
        if not client.start():
            print("[SMOKE] FAIL: client.start()", flush=True)
            return 1
        client.start_action_receiver()
        raw = pack_so101_raw_observation(
            state=[0.0, -np.pi / 2, np.pi / 2, np.deg2rad(70.0), np.pi / 2, 0.0],
            images={
                "top": np.zeros((480, 640, 3), dtype=np.uint8),
                "wrist": np.zeros((480, 640, 3), dtype=np.uint8),
            },
            task=DEFAULT_TASK,
        )
        ok = client.offer_observation(raw, task=DEFAULT_TASK, must_go=True)
        if not ok:
            print("[SMOKE] FAIL: offer_observation", flush=True)
            return 1
        action = None
        t0 = time.monotonic()
        while time.monotonic() - t0 < 5.0:
            action = client.get_action(block=False)
            if action is not None:
                break
            time.sleep(0.02)
        if action is None:
            print("[SMOKE] FAIL: no action received", flush=True)
            return 1
        print(
            f"[SMOKE] OK action_dim={action.shape[0]} sample={np.round(action, 4).tolist()}",
            flush=True,
        )
        return 0
    finally:
        try:
            if client is not None:
                client.stop()
        finally:
            if owned is not None:
                owned.stop()


def _run_sim(
    *,
    server_address: str,
    pretrained_path: str,
    policy_type: str,
    policy_device: str,
    actions_per_chunk: int,
    chunk_size_threshold: float,
    task: str,
    max_steps: int,
    vis: bool,
    renderer_client: bool,
) -> int:
    """Drive the purple-die Genesis scene with remote policy actions."""
    from examples.teleop.realsense import _so101_die_scene as scene
    from examples.teleop.realsense._so101_die_policy import So101LerobotAsyncInference
    from examples.teleop.realsense.realsense_so101_pcb_cylinder import (
        FOLDED_ARM,
    )
    from examples.teleop.realsense.realsense_so101_pcb_cylinder import (
        run as run_so101_teleop,
    )
    from unisis.policies.lerobot_async import (
        AsyncPolicyClient,
        AsyncPolicyClientConfig,
    )

    client = AsyncPolicyClient(AsyncPolicyClientConfig(
        server_address=server_address,
        policy_type=policy_type,
        pretrained_name_or_path=pretrained_path,
        actions_per_chunk=actions_per_chunk,
        policy_device=policy_device,
        client_device="cpu",
        chunk_size_threshold=chunk_size_threshold,
    ))
    driver = So101LerobotAsyncInference(client=client, task=task)

    def build_scene(sim):
        robot, dice, tray = scene.add_so101_purple_die_scene(sim)
        driver.set_scene_props(dice=dice, tray=tray)
        return robot, dice

    def register_cameras(sim, robot):
        cameras = scene.register_observation_cameras(sim, robot)
        driver.set_camera_handles({"top": cameras["camera1"], "wrist": cameras["camera2"]})

    try:
        if not client.start():
            raise RuntimeError(f"Could not connect to policy server: {server_address}")
        client.start_action_receiver()
        run_so101_teleop(
            8765, "right",
            show_viewer=vis,
            synthetic=True,
            max_steps=max_steps,
            scene_builder=build_scene,
            initial_arm=FOLDED_ARM,
            enable_keyboard_ee=False,
            grip_close_width_m=scene.GRIP_CLOSE_WIDTH_M,
            enable_unity_sync=renderer_client,
            after_create_scene=register_cameras,
            teleop_extension=driver,
        )
    finally:
        client.stop()
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="SO101 purple-die + legacy LeRobot 0.6.1 gRPC policy client"
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="No Genesis: mock (or --server-address) round-trip only",
    )
    parser.add_argument("--server-address", type=str, default="")
    parser.add_argument(
        "--pretrained-path",
        type=str,
        default=os.environ.get("LEROBOT_PRETRAINED_PATH", ""),
    )
    parser.add_argument("--policy-type", type=str, default="smolvla")
    parser.add_argument("--policy-device", type=str, default="cuda")
    parser.add_argument("--actions-per-chunk", type=int, default=50)
    parser.add_argument("--chunk-size-threshold", type=float, default=0.5)
    parser.add_argument("--task", type=str, default=DEFAULT_TASK)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("-v", "--vis", action="store_true")
    parser.add_argument("--client", action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()

    if args.smoke:
        raise SystemExit(
            _run_smoke(
                args.server_address or None,
                args.pretrained_path,
                args.policy_type,
            )
        )

    if not args.server_address:
        parser.error("--server-address is required unless --smoke")
    if not args.pretrained_path:
        parser.error("--pretrained-path is required unless --smoke")

    raise SystemExit(
        _run_sim(
            server_address=args.server_address,
            pretrained_path=args.pretrained_path,
            policy_type=args.policy_type,
            policy_device=args.policy_device,
            actions_per_chunk=int(args.actions_per_chunk),
            chunk_size_threshold=float(args.chunk_size_threshold),
            task=args.task,
            max_steps=args.max_steps,
            vis=args.vis,
            renderer_client=args.client,
        )
    )


if __name__ == "__main__":
    main()
