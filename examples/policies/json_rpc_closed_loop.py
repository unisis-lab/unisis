"""Closed-loop remote policy inference over Unisis's `unisis.json_policy` gRPC bridge.

Runs the physics simulation (Genesis, MuJoCo, or Newton) on one side and a
gRPC policy server (`unisis.policies.json_rpc`) on the other, without requiring
large checkpoint weights or Hugging Face downloads.

Usage:
    uv run python -m examples.policies.json_rpc_closed_loop -b g --steps 35
    uv run python -m examples.policies.json_rpc_closed_loop -b m --steps 35
    uv run python -m examples.policies.json_rpc_closed_loop -b n --steps 35
"""

from __future__ import annotations

import argparse
import json
import socket
import time
from pathlib import Path
from typing import Any

import numpy as np

from unisis.policies.json_rpc.client import RemotePolicyClient
from unisis.policies.json_rpc.server import run_async_inference_server

DEFAULT_OUTPUT = Path("outputs/policies/json-rpc-loop/report.json")
TARGET_QPOS = np.array(
    [0.35, -0.45, 0.15, -2.1, 0.0, 1.85, 0.785, 0.015, 0.015],
    dtype=np.float32,
)
_BACKENDS = {"g": "genesis", "m": "mujoco", "n": "newton"}


class FrankaJointReachPolicy:
    """Deterministic closed-loop policy that steps measured Franka joints toward TARGET_QPOS."""

    def __init__(
        self,
        target_qpos: np.ndarray | list[float] = TARGET_QPOS,
        *,
        max_step_rad: float = 0.08,
        max_finger_step_m: float = 0.005,
    ) -> None:
        self.target_qpos = np.asarray(target_qpos, dtype=np.float32).reshape(9)
        self.max_step_rad = float(max_step_rad)
        self.max_finger_step_m = float(max_finger_step_m)

    def select_action(self, batch: dict[str, Any]) -> np.ndarray:
        state = np.asarray(batch["observation.state"], dtype=np.float32).reshape(9)
        delta = self.target_qpos - state
        delta[:7] = np.clip(delta[:7], -self.max_step_rad, self.max_step_rad)
        delta[7:] = np.clip(delta[7:], -self.max_finger_step_m, self.max_finger_step_m)
        return (state + delta).astype(np.float32)


def make_obs_to_batch(*, require_image: bool = False):
    """Validate JSON observations from RemotePolicyClient and convert to a policy batch."""

    def obs_to_batch(obs: dict[str, Any]) -> dict[str, Any]:
        state = np.asarray(obs.get("observation.state", []), dtype=np.float32)
        if state.shape != (9,) or not np.isfinite(state).all():
            raise ValueError(f"Expected finite 9-DOF observation.state, got shape {state.shape}")
        task = obs.get("task")
        if not isinstance(task, str) or not task.strip():
            raise ValueError("Non-empty task string is required")
        batch: dict[str, Any] = {"observation.state": state, "task": task}
        if require_image:
            img = np.asarray(obs.get("observation.images.front"))
            if img.ndim != 3 or img.shape[2] != 3 or not np.isfinite(img).all():
                raise ValueError(
                    f"Expected finite HWC RGB observation.images.front, got shape {img.shape}"
                )
            batch["observation.images.front"] = img
        return batch

    return obs_to_batch


def _reserve_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def run(args: argparse.Namespace) -> dict[str, Any]:
    from examples.robot.franka._scene import FrankaScene

    backend = _BACKENDS[args.backend]
    server = None
    target_address = args.server_address
    if target_address is None:
        port = args.port if args.port > 0 else _reserve_free_port("127.0.0.1")
        server = run_async_inference_server(
            policy=FrankaJointReachPolicy(),
            obs_to_batch=make_obs_to_batch(require_image=bool(args.with_image)),
            host="127.0.0.1",
            port=port,
        )
        target_address = f"127.0.0.1:{port}"

    env = FrankaScene(
        backend,
        client=bool(args.client),
        vis=bool(args.vis),
        capture=bool(args.with_image),
    )
    client = RemotePolicyClient(target=target_address)
    rpc_ms: list[float] = []
    try:
        if not client.ready(timeout=5.0):
            raise RuntimeError(f"JSON policy server unreachable at {target_address}")

        for _ in range(args.steps):
            state = env.get_current_qpos().tolist()
            obs: dict[str, Any] = {
                "observation.state": state,
                "task": "Move Franka to target joint configuration",
            }
            if args.with_image:
                out = env.sim.get_sensor_output(env.sensor_handles_by_name["overview"])
                obs["observation.images.front"] = out["rgb"]

            t0 = time.perf_counter()
            action = client.get_action(obs)
            rpc_ms.append((time.perf_counter() - t0) * 1000.0)

            action_arr = np.asarray(action, dtype=np.float32).reshape(-1)
            if action_arr.shape != (9,) or not np.isfinite(action_arr).all():
                raise RuntimeError(f"Invalid policy action returned: {action!r}")
            env.robot.control_joint_positions(action_arr, env.indices)
            env.step(50)

        final_qpos = env.get_current_qpos()
        err = np.abs(final_qpos - TARGET_QPOS)
        max_arm_err_rad = float(np.max(err[:7]))
        max_finger_err_m = float(np.max(err[7:]))
        passed = bool(
            np.isfinite(final_qpos).all()
            and max_arm_err_rad <= 0.05
            and max_finger_err_m <= 0.005
        )
        return {
            "passed": passed,
            "backend": backend,
            "server_address": target_address,
            "steps": args.steps,
            "with_image": bool(args.with_image),
            "max_arm_err_rad": round(max_arm_err_rad, 6),
            "max_finger_err_m": round(max_finger_err_m, 6),
            "mean_rpc_ms": round(float(np.mean(rpc_ms)), 3),
            "max_rpc_ms": round(float(np.max(rpc_ms)), 3),
            "final_qpos": [round(float(v), 5) for v in final_qpos],
        }
    finally:
        client.close()
        try:
            env.close()
        finally:
            if server is not None:
                server.stop(1).wait()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-b", "--backend", choices=("g", "m", "n"), default="g")
    parser.add_argument("--server-address", default=None, help="Existing host:port server")
    parser.add_argument("--port", type=int, default=0, help="Local server port (0 = ephemeral)")
    parser.add_argument("--steps", type=int, default=35)
    parser.add_argument("--with-image", action="store_true", help="Attach overview RGB to gRPC obs")
    parser.add_argument("-v", "--vis", action="store_true", help="Show the native viewer")
    parser.add_argument("--client", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.steps < 1:
        raise ValueError("--steps must be >= 1")
    report = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
