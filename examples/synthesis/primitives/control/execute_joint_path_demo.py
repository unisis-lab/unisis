from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from unisis.synthesis import (
    BaseEnvConfig,
    GenesisFrankaAdapter,
    UnisisBaseEnv,
    execute_joint_path,
)
from unisis.synthesis.engines.grasp.geometry import to_numpy

DEFAULT_QPOS = np.array(
    [0.0, -0.161, 0.0, -2.44, 0.0, 2.23, np.pi / 4.0, 0.04, 0.04],
    dtype=np.float64,
)

TARGET_QPOS = np.array(
    [0.25, -0.35, 0.18, -2.16, -0.14, 2.05, 0.58, 0.04, 0.04],
    dtype=np.float64,
)

SHOW_VIEWER = True
DT = 0.002
PD_CONTROL_HZ = 250.0
TARGET_UPDATE_HZ = 50.0
WAYPOINTS = 80
SETTLE_MS = 500.0
FINAL_HOLD_MS = 1000.0
GENESIS_LOGGING_LEVEL = "warning"


class ExecuteJointPathEnv(UnisisBaseEnv):
    """Minimal Franka env for isolating execute_joint_path tracking behavior."""

    def __init__(
        self,
        *,
        show_viewer: bool = True,
        dt: float = 0.002,
        pd_control_hz: float = 250.0,
        target_update_hz: float = 50.0,
        genesis_logging_level: str | None = "warning",
    ) -> None:
        super().__init__(
            BaseEnvConfig(
                show_viewer=show_viewer,
                auto_add_ground=True,
                dt=dt,
                pd_control_hz=pd_control_hz,
                target_update_hz=target_update_hz,
                camera_pos=(2.2, -1.4, 1.4),
                camera_lookat=(0.35, 0.0, 0.45),
                camera_fov=45.0,
            )
        )
        self.robot = None
        self.genesis_logging_level = genesis_logging_level

    def initialize(self) -> None:
        if self._initialized:
            return
        self.sim.initialize(logging_level=self.genesis_logging_level)
        self._initialized = True

    def setup_robots(self) -> None:
        self.robot = self.add_robot(
            {
                "type": "mjcf",
                "name": "franka",
                "file": "xml/franka_emika_panda/panda.xml",
                "position": [0.0, 0.0, 0.0],
            },
            adapter_cls=GenesisFrankaAdapter,
            adapter_kwargs={"default_qpos": DEFAULT_QPOS},
        )

    def setup_entities(self) -> None:
        """Keep the scene empty except for the robot and ground plane."""


def interpolate_joint_path(
    start_qpos: Any,
    target_qpos: Any,
    *,
    num_waypoints: int,
) -> list[np.ndarray]:
    start = to_numpy(start_qpos).reshape(-1).astype(np.float64)
    target = to_numpy(target_qpos).reshape(-1).astype(np.float64)
    if start.shape != target.shape:
        raise ValueError(
            f"start_qpos shape {start.shape} must match target_qpos shape {target.shape}."
        )
    if num_waypoints < 2:
        raise ValueError("num_waypoints must be at least 2.")
    return [
        (1.0 - alpha) * start + alpha * target
        for alpha in np.linspace(0.0, 1.0, num_waypoints)
    ]


def get_current_qpos(env: ExecuteJointPathEnv) -> np.ndarray:
    return to_numpy(env.require_robot_adapter().get_current_qpos()).reshape(-1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Minimal Franka demo for execute_joint_path tracking behavior."
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without the Genesis viewer.",
    )
    parser.add_argument(
        "--waypoints",
        type=int,
        default=WAYPOINTS,
        help="Number of interpolated joint waypoints (default: 80).",
    )
    parser.add_argument(
        "--hold-ms",
        type=float,
        default=FINAL_HOLD_MS,
        help="Final hold duration in milliseconds (default: 1000.0).",
    )
    parser.add_argument(
        "--genesis-log-level",
        default=GENESIS_LOGGING_LEVEL,
        choices=["debug", "info", "warning", "error", "critical", "none"],
    )
    args = parser.parse_args()
    genesis_logging_level = (
        None if args.genesis_log_level == "none" else args.genesis_log_level
    )

    with ExecuteJointPathEnv(
        show_viewer=SHOW_VIEWER and not args.headless,
        dt=DT,
        pd_control_hz=PD_CONTROL_HZ,
        target_update_hz=TARGET_UPDATE_HZ,
        genesis_logging_level=genesis_logging_level,
    ) as env:
        env.step(SETTLE_MS)
        start_qpos = get_current_qpos(env)
        path = interpolate_joint_path(
            start_qpos,
            TARGET_QPOS,
            num_waypoints=args.waypoints,
        )
        execute_joint_path(
            env,
            path,
            final_hold_ms=args.hold_ms,
            control_mode="position_velocity",
        )


if __name__ == "__main__":
    main()
