#!/usr/bin/env python3
"""SO101 purple-die scene + LeRobot async policy client (inference, not teleop).

Smoke (no GPU / no remote server)::

    uv run python -m examples.policies.so101_purple_die_lerobot_async --smoke

Against a remote policy server (sim still local)::

    uv run python -m examples.policies.so101_purple_die_lerobot_async \\
      --server-address=172.31.0.53:8080 \\
      --pretrained-path=/home/wt/lerobot/outputs/train/.../pretrained_model \\
      --policy-type=smolvla \\
      --policy-device=cuda \\
      --synthetic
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
    from unisis.inference.lerobot_async import (
        AsyncPolicyClient,
        AsyncPolicyClientConfig,
        pack_so101_raw_observation,
    )
    from unisis.inference.lerobot_async.mock_server import MockPolicyServer

    owned = None
    address = server_address
    if not address:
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
        t0 = time.time()
        while time.time() - t0 < 5.0:
            action = client.get_action(block=False)
            if action is not None:
                break
            time.sleep(0.02)
        client.stop()
        if action is None:
            print("[SMOKE] FAIL: no action received", flush=True)
            return 1
        print(
            f"[SMOKE] OK action_dim={action.shape[0]} sample={np.round(action, 4).tolist()}",
            flush=True,
        )
        return 0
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
    synthetic: bool,
    max_steps: int,
    no_viewer: bool,
) -> int:
    """Drive the purple-die Genesis scene with remote policy actions."""
    from examples.teleop.realsense import realsense_so101_purple_die as purple
    from examples.teleop.realsense.realsense_so101_pcb_cylinder import (
        FOLDED_ARM,
    )
    from examples.teleop.realsense.realsense_so101_pcb_cylinder import (
        run as run_so101_teleop,
    )
    from unisis.inference.lerobot_async import (
        AsyncPolicyClient,
        AsyncPolicyClientConfig,
        pack_so101_raw_observation,
    )
    from unisis.inference.lerobot_async.features import (
        action_tensor_to_so101_dict,
        so101_dict_to_qpos,
    )

    client = AsyncPolicyClient(
        AsyncPolicyClientConfig(
            server_address=server_address,
            policy_type=policy_type,
            pretrained_name_or_path=pretrained_path,
            actions_per_chunk=actions_per_chunk,
            policy_device=policy_device,
            client_device="cpu",
            chunk_size_threshold=chunk_size_threshold,
        )
    )
    if not client.start():
        print("[POLICY] FAIL connect", flush=True)
        return 1
    client.start_action_receiver()
    print(
        f"[POLICY] connected {server_address} type={policy_type} "
        f"path={pretrained_path}",
        flush=True,
    )

    handles: dict[str, str] = {}
    state_holder: dict[str, object] = {"arm": FOLDED_ARM.copy(), "grip": 0.0}

    class _PolicyDriver:
        """Lightweight tick hooked through teleop_extension slot (not teleop)."""

        help_line = (
            "POLICY: LeRobot async client driving SO101 joints from remote server"
        )

        def bind(self, **kwargs) -> None:
            self._api = kwargs

        def register_keybinds(self, **_kwargs):
            return []

        def tick(self) -> None:
            apply_q = self._api.get("apply_joint_qpos")
            get_state = self._api.get("get_obs_state")
            get_images = self._api.get("get_obs_images")
            if not callable(get_state) or not callable(get_images):
                return
            if client.ready_to_send_observation():
                state = get_state()
                images = get_images()
                raw = pack_so101_raw_observation(state=state, images=images, task=task)
                client.offer_observation(raw, task=task)
            action = client.get_action(block=False)
            if action is None or not callable(apply_q):
                return
            named = action_tensor_to_so101_dict(action)
            arm, grip = so101_dict_to_qpos(named)
            apply_q(arm, grip)
            state_holder["arm"] = arm
            state_holder["grip"] = grip

        def on_reset(self) -> None:
            while client.get_action(block=False) is not None:
                pass

    driver = _PolicyDriver()

    scene_holder: dict = {"robot": None, "cams": {}}

    def _scene_builder(sim):
        robot, dice, tray = purple.add_so101_purple_die_scene(sim)
        scene_holder["robot"] = robot
        scene_holder["dice"] = dice
        scene_holder["tray"] = tray
        return robot, dice

    def _after_create(sim, robot) -> None:
        caps = purple.register_observation_cameras(sim, robot)
        scene_holder["cams"] = caps

        # Expose hooks the policy driver needs (also used by recording path).
        def _obs_state():
            arm = np.asarray(state_holder["arm"], dtype=float).reshape(5)
            return arm.tolist() + [float(state_holder["grip"])]

        def _obs_images():
            out = {}
            for short, hid in (("top", caps["camera1"]), ("wrist", caps["camera2"])):
                frame = sim.get_sensor_output(hid)
                rgb = None if frame is None else frame.get("rgb")
                if rgb is None:
                    out[short] = np.zeros((480, 640, 3), dtype=np.uint8)
                else:
                    out[short] = rgb
            return out

        def _apply_joint_qpos(arm, grip):
            # Prefer the teleop bind injected later; fallback no-op until bind.
            fn = getattr(driver, "_api", {}).get("apply_joint_qpos")
            if callable(fn):
                fn(arm, grip)

        driver.bind(
            get_obs_state=_obs_state,
            get_obs_images=_obs_images,
            apply_joint_qpos=_apply_joint_qpos,
        )

    # Soft-wrap pcb run: inject apply_joint via teleop_extension.bind from pcb.
    # pcb bind already passes apply_ee etc.; we add joint writer after connect
    # by monkey-patching driver.bind to merge.
    _orig_bind = driver.bind

    def _bind_merge(**kwargs):
        api = dict(getattr(driver, "_api", {}) or {})
        api.update(kwargs)
        # Map control helpers from SO101 teleop if present.
        robot = scene_holder.get("robot")
        if robot is not None and "apply_joint_qpos" not in api:

            def _apply(arm, grip):
                q = np.asarray(list(arm) + [float(grip)], dtype=float)
                if hasattr(robot, "control_dofs_position"):
                    robot.control_dofs_position(q)
                elif hasattr(robot, "set_qpos"):
                    robot.set_qpos(q)
                state_holder["arm"] = np.asarray(arm, dtype=float).reshape(5)
                state_holder["grip"] = float(grip)

            api["apply_joint_qpos"] = _apply
        _orig_bind(**api)

    driver.bind = _bind_merge  # type: ignore[method-assign]

    try:
        run_so101_teleop(
            8765,
            "right",
            show_viewer=not no_viewer,
            synthetic=bool(synthetic),
            max_steps=int(max_steps),
            scene_builder=_scene_builder,
            initial_arm=FOLDED_ARM,
            enable_keyboard_ee=False,
            grip_close_width_m=purple.GRIP_CLOSE_WIDTH_M,
            enable_unity_sync=True,
            after_create_scene=_after_create,
            teleop_extension=driver,
        )
    finally:
        client.stop()
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="SO101 purple-die + LeRobot async policy client (sim inference)"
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
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--no-viewer", action="store_true")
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
            synthetic=bool(args.synthetic),
            max_steps=int(args.max_steps),
            no_viewer=bool(args.no_viewer),
        )
    )


if __name__ == "__main__":
    main()
