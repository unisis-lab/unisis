from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np

from unisis.engine.backend_state import CONTROL_KEY
from unisis.engine.config import Device, RigidOptionsConfig, SimOptionsConfig
from unisis.synthesis.agent.primitive_evaluator.placement_preflight import (
    evaluate_placement_preflight,
)
from unisis.synthesis.utils import (
    BaseEnvConfig,
    GenesisFrankaAdapter,
    UnisisBaseEnv,
    close_gripper,
    grasp_object,
    open_gripper,
)
from unisis.synthesis.utils.debug import preview_placement_pose_sequence

BLOCK_NAME = "block"
PLATE_NAME = "plate"
TRAY_NAME = "tray"
TABLE_NAME = "table"
BLOCK_SIZE = [0.08, 0.04, 0.05]
PLATE_SIZE = [0.18, 0.18, 0.01]
TRAY_SIZE = [0.22, 0.16, 0.08]
TABLE_SIZE = [0.5, 0.8, 0.2]
TABLE_POSITION = [0.5, 0.0, TABLE_SIZE[2] * 0.5]
DEBUG_GRASP_FORCE = [-13.0, -13.0]
BLOCK_POSITION = [
    0.45,
    0.0,
    TABLE_POSITION[2] + TABLE_SIZE[2] * 0.5 + BLOCK_SIZE[2] * 0.5,
]
PLATE_POSITION = [
    0.55,
    0.18,
    TABLE_POSITION[2] + TABLE_SIZE[2] * 0.5 + PLATE_SIZE[2] * 0.5,
]
TRAY_POSITION = [
    0.55,
    -0.18,
    TABLE_POSITION[2] + TABLE_SIZE[2] * 0.5 + TRAY_SIZE[2] * 0.5,
]


class PlacementPreviewBlockEnv(UnisisBaseEnv):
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
                "robot": True,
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
        self.plate = self.add_entity(
            {
                "type": "box",
                "name": PLATE_NAME,
                "size": PLATE_SIZE,
                "position": PLATE_POSITION,
                "fixed": True,
                "surface_color": [0.9, 0.9, 0.9],
            }
        )
        self.tray = self.add_entity(
            {
                "type": "box",
                "name": TRAY_NAME,
                "size": TRAY_SIZE,
                "position": TRAY_POSITION,
                "fixed": True,
                "surface_color": [0.75, 0.75, 0.35],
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


def _placement_kwargs(*, preplace_offset: float) -> dict[str, Any]:
    return {
        "preplace_offset": preplace_offset,
        "bottom_clearance": 0.01,
        "approach_axis": "-z",
        "clearance": 0.0,
        "settle_steps": 0,
    }


def _print_control_snapshot(env: PlacementPreviewBlockEnv, label: str) -> None:
    state = env.sim.get_backend_state()
    control = state.get(CONTROL_KEY) if isinstance(state, dict) else None
    print(f"[{label}] control_snapshot={json.dumps(control, ensure_ascii=False)}")


def _grasp_block(env: PlacementPreviewBlockEnv) -> None:
    open_gripper(env, settle_steps=40)
    adapter = env.require_robot_adapter()
    adapter.apply_grasp_force(DEBUG_GRASP_FORCE)
    env.step(1)
    _print_control_snapshot(env, "before_grasp_force_set")
    grasp_object(env, BLOCK_NAME, grasp_kwargs=_block_grasp_kwargs())
    close_gripper(env, grasp_force=DEBUG_GRASP_FORCE)
    env.step(120)
    _print_control_snapshot(env, "after_grasp")


def _print_preview_result(
    env: PlacementPreviewBlockEnv,
    label: str,
    result: dict[str, Any],
    *,
    relation: str,
) -> None:
    check = evaluate_placement_preflight(env, result=result, relation=relation)
    print(
        f"[{label}] preflight success={check.get('success')} reason={check.get('reason')}"
    )
    preplace = result.get("pose_sequence_debug", {}).get("preplace", {})
    goal = result.get("pose_sequence_debug", {}).get("goal", {})
    print(f"  preplace pos_err={preplace.get('pose_error', {}).get('pos_err_norm_m')}")
    print(f"  goal pos_err={goal.get('pose_error', {}).get('pos_err_norm_m')}")
    print(f"  restored={result.get('preview_pose_sequence', {}).get('restored')}")
    print(
        "  placement_point="
        f"{np.round(np.asarray(result.get('placement_point')), 4).tolist()}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preview placement preplace/goal poses after grasping a block."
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
    parser.add_argument(
        "--preplace-offset",
        type=float,
        default=0.1,
        help="Placement preplace offset in meters.",
    )
    args = parser.parse_args()

    env = PlacementPreviewBlockEnv(show_viewer=not args.headless)
    try:
        env.create_scene(auto_build=True)
        env.step(200)
        _grasp_block(env)

        placement_kwargs = _placement_kwargs(
            preplace_offset=float(args.preplace_offset)
        )

        on_result = preview_placement_pose_sequence(
            env,
            BLOCK_NAME,
            PLATE_NAME,
            relation="on",
            placement_kwargs=placement_kwargs,
            hold_steps=args.hold_steps,
            restore_steps=1,
        )
        _print_preview_result(env, "put_on_region", on_result, relation="on")
        _print_control_snapshot(env, "after_put_on_preview")

        in_result = preview_placement_pose_sequence(
            env,
            BLOCK_NAME,
            TRAY_NAME,
            relation="in",
            placement_kwargs=placement_kwargs,
            hold_steps=args.hold_steps,
            restore_steps=1,
        )
        _print_preview_result(env, "put_into_region", in_result, relation="in")
        _print_control_snapshot(env, "after_put_into_preview")

        print("[summary]")
        print(json.dumps(on_result.get("pose_sequence_debug", {}), indent=2))
        env.step(max(0, int(args.post_steps)))
    finally:
        env.close()


if __name__ == "__main__":
    main()
