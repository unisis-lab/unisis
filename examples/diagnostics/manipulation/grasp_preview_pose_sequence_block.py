from __future__ import annotations

import argparse
from typing import Any

import numpy as np

from unisis.engine.config import Device, RigidOptionsConfig, SimOptionsConfig
from unisis.synthesis.utils import (
    BaseEnvConfig,
    GenesisFrankaAdapter,
    UnisisBaseEnv,
)
from unisis.synthesis.utils.debug import preview_grasp_object_pose_sequence

BLOCK_NAME = "block"
TABLE_NAME = "table"
BLOCK_SIZE = [0.08, 0.04, 0.05]
TABLE_SIZE = [0.5, 0.8, 0.2]
TABLE_POSITION = [0.5, 0.0, TABLE_SIZE[2] * 0.5]
BLOCK_POSITION = [
    0.45,
    0.0,
    TABLE_POSITION[2] + TABLE_SIZE[2] * 0.5 + BLOCK_SIZE[2] * 0.5,
]


class GraspPreviewBlockEnv(UnisisBaseEnv):
    def __init__(self, *, show_viewer: bool) -> None:
        super().__init__(
            BaseEnvConfig(
                device=Device.CPU,
                genesis_precision="32",
                show_viewer=show_viewer,
                auto_add_ground=True,
                enable_unity_sync=False,
                camera_pos=(1.4, -1.2, 0.9),
                camera_lookat=(0.45, 0.0, 0.35),
                camera_fov=35.0,
            )
        )

    def initialize(self) -> None:
        if self._initialized:
            return
        self.sim.initialize(logging_level="warning")
        self._initialized = True

    def create_scene(self, auto_build: bool = True) -> None:
        if not self._initialized:
            self.initialize()
        if self.config.auto_add_ground:
            self.add_ground()

        self.setup_robots()
        self.setup_entities()

        import genesis as gs

        self.sim.create_scene(
            auto_build=False,
            sim_options=SimOptionsConfig(
                dt=self.config.dt,
                gravity=self.config.gravity,
            ),
            rigid_options=RigidOptionsConfig(),
            show_viewer=self.config.show_viewer,
            enable_unity_sync=self.config.enable_unity_sync,
            viewer_options=gs.options.ViewerOptions(
                camera_pos=self.config.camera_pos,
                camera_lookat=self.config.camera_lookat,
                camera_fov=self.config.camera_fov,
                refresh_rate=self.config.max_fps,
                enable_default_keybinds=False,
                enable_help_text=False,
            ),
        )
        self._recording_camera_handle = self._try_add_recording_camera()
        self._scene_created = True
        self._step_dt_seconds = float(self.config.dt)

        if auto_build:
            self.build_scene()

    def setup_robots(self) -> None:
        self.robot = self.add_robot(
            {
                "type": "mjcf",
                "name": "franka",
                "file": "xml/franka_emika_panda/panda.xml",
                "position": [0.0, 0.0, 0.0],
            },
            adapter_cls=GenesisFrankaAdapter,
        )

    def setup_entities(self) -> None:
        self.add_entity(
            {
                "type": "box",
                "name": TABLE_NAME,
                "size": TABLE_SIZE,
                "position": TABLE_POSITION,
                "fixed": True,
                "surface_color": [0.35, 0.55, 0.85],
            }
        )
        self.block = self.add_entity(
            {
                "type": "box",
                "name": BLOCK_NAME,
                "size": BLOCK_SIZE,
                "position": BLOCK_POSITION,
                "surface_color": [0.95, 0.45, 0.15],
            }
        )


def _block_grasp_kwargs() -> dict[str, Any]:
    return {
        "grasp_context": {
            "pregrasp_offset": 0.08,
            "width_clearance": 0.01,
            "max_gripper_width": 0.078,
        },
        "grasp_engine": {
            "world_center_up": {
                "init": {},
                "context": {
                    "closing_axis": "object_short_axis",
                    "world_top_inset": 0.005,
                },
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preview grasp pregrasp/grasp poses on a small block, then restore state."
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without the Genesis viewer.",
    )
    parser.add_argument(
        "--hold-steps",
        type=int,
        default=240,
        help="Simulation steps to hold each preview pose.",
    )
    parser.add_argument(
        "--post-steps",
        type=int,
        default=600,
        help="Simulation steps to run after restoring the original state.",
    )
    args = parser.parse_args()

    env = GraspPreviewBlockEnv(show_viewer=not args.headless)
    try:
        env.create_scene(auto_build=True)
        env.step(200)
        result = preview_grasp_object_pose_sequence(
            env,
            BLOCK_NAME,
            grasp_kwargs=_block_grasp_kwargs(),
            hold_steps=args.hold_steps,
            restore_steps=1,
        )
        candidate = result["candidate_debug"]
        print("[grasp preview] candidate")
        print(f"  label={candidate['label']!r} source={candidate['source']!r}")
        print(f"  score={candidate['score']:.4f} width={candidate['width']:.4f}")
        print(f"  pregrasp_pos={np.round(result['pregrasp_pos'], 4)}")
        print(f"  grasp_pos={np.round(result['grasp_pos'], 4)}")
        print(f"  restored={result['preview_pose_sequence']['restored']}")
        env.step(max(0, int(args.post_steps)))
    finally:
        env.close()


if __name__ == "__main__":
    main()
