"""
Interactive debug demo for WorldCenterUpGraspEngine on a small rectangular block.

Run from repo root:

    uv run python examples/diagnostics/grasp/world_center_up_grasp_engine_debug.py

Viewer controls:
    R (hold): rotate the block around world +Z
    G: execute grasp_object with the active closing axis
    Y: cycle closing_axis (world_x / world_y / object_x / object_y)
    S: reset the scene and open the gripper

Keybind callbacks only enqueue actions. The main loop applies them before
``env.step()`` so Genesis is never stepped re-entrantly from a viewer callback.

Genesis default viewer keybinds are disabled to avoid conflicts with R/G/Y/S.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from unisis.engine.config import Device, RigidOptionsConfig, SimOptionsConfig
from unisis.synthesis.utils import (
    BaseEnvConfig,
    GenesisFrankaAdapter,
    UnisisBaseEnv,
    grasp_object,
    open_gripper,
)
from unisis.synthesis.utils.api.primitives.grasp import _resolve_symmetric_grasp_pose
from unisis.synthesis.utils.debug import update_grasp_debug_frames
from unisis.synthesis.utils.engines.grasp import WorldCenterUpGraspEngine
from unisis.synthesis.utils.engines.grasp.geometry import (
    euler_deg_to_quat_wxyz,
    extract_entity_trimesh,
    quat_multiply_wxyz,
    to_numpy,
)
from unisis.synthesis.utils.engines.grasp.models import GraspCandidate, GraspContext

BLOCK_NAME = "block"
TABLE_NAME = "table"
CLOSING_AXES = (
    "world_x",
    "world_y",
    "object_x",
    "object_y",
    "object_short_axis",
    "object_long_axis",
)
BLOCK_SIZE = [0.08, 0.04, 0.05]
TABLE_SIZE = [0.5, 0.8, 0.2]
TABLE_POSITION = [0.5, 0.0, TABLE_SIZE[2] * 0.5]
BLOCK_POSITION = [
    0.45,
    0.0,
    TABLE_POSITION[2] + TABLE_SIZE[2] * 0.5 + BLOCK_SIZE[2] * 0.5,
]
ROTATE_YAW_STEP_DEG = 1.5
MAIN_LOOP_STEP_MS = 50


@dataclass
class WorldCenterUpGraspSettings:
    closing_axis: str = CLOSING_AXES[0]
    world_top_inset: float | None = None
    pregrasp_offset: float = 0.08
    width_clearance: float = 0.01
    max_gripper_width: float = 0.078
    min_gripper_width: float = 0.005


@dataclass
class WorldCenterUpDebugController:
    env: WorldCenterUpGraspEngineDebugEnv
    block: Any
    settings: WorldCenterUpGraspSettings
    closing_axis_index: int = 0
    pending_yaw_deg: float = 0.0
    need_preview: bool = False
    report_preview: bool = False
    need_grasp: bool = False
    need_reset: bool = False
    grasp_busy: bool = False

    def queue_rotate(self) -> None:
        self.pending_yaw_deg += ROTATE_YAW_STEP_DEG

    def queue_cycle_closing_axis(self) -> None:
        self.closing_axis_index = (self.closing_axis_index + 1) % len(CLOSING_AXES)
        self.settings.closing_axis = CLOSING_AXES[self.closing_axis_index]
        self.need_preview = True
        self.report_preview = True

    def queue_grasp(self) -> None:
        if not self.grasp_busy:
            self.need_grasp = True

    def queue_reset(self) -> None:
        self.need_reset = True

    def process_pending(self) -> None:
        if self.need_reset:
            self._reset_scene()
            return

        if self.pending_yaw_deg != 0.0:
            delta_yaw_deg = self.pending_yaw_deg
            self.pending_yaw_deg = 0.0
            self._rotate_block_yaw(delta_yaw_deg)
            self.need_preview = True

        if self.need_grasp:
            self.need_grasp = False
            self._execute_grasp()

        if self.need_preview:
            self.need_preview = False
            self._show_preview()

    def _rotate_block_yaw(self, delta_yaw_deg: float) -> None:
        delta_quat = euler_deg_to_quat_wxyz([0.0, 0.0, delta_yaw_deg])
        current_quat = to_numpy(self.block.get_quat()).reshape(-1)
        self.block.set_rotation(quat_multiply_wxyz(delta_quat, current_quat).tolist())

    def _show_preview(self) -> None:
        try:
            candidate = generate_world_center_up_candidate(self.block, self.settings)
        except ValueError as exc:
            print(f"[world_center_up debug] preview skipped: {exc}")
            return

        robot_adapter = self.env.require_robot_adapter()
        _, current_ee_quat = robot_adapter.get_ee_pose()
        (
            candidate,
            _hand_grasp_pos,
            _hand_grasp_quat,
            hand_pregrasp_pos,
            hand_pregrasp_quat,
        ) = _resolve_symmetric_grasp_pose(robot_adapter, candidate, current_ee_quat)

        update_grasp_debug_frames(
            self.env,
            grasp_pos=candidate.pos,
            grasp_quat=candidate.rot,
            pregrasp_pos=candidate.pregrasp_pos,
            pregrasp_quat=candidate.rot,
            robot_target_pos=hand_pregrasp_pos,
            robot_target_quat=hand_pregrasp_quat,
        )
        if self.report_preview:
            print_world_center_up_report(self.settings, candidate)
            self.report_preview = False

    def _execute_grasp(self) -> None:
        if self.grasp_busy:
            print("[world_center_up debug] grasp already in progress.")
            return

        self.grasp_busy = True
        try:
            print(
                "[world_center_up debug] grasping with "
                f"closing_axis={self.settings.closing_axis!r}"
            )
            result = grasp_object(
                self.env,
                BLOCK_NAME,
                grasp_kwargs=_build_grasp_kwargs(self.settings),
            )
            print(
                "[world_center_up debug] grasp finished. "
                f"width={result['candidate'].width:.4f}"
            )
        except Exception as exc:
            print(f"[world_center_up debug] grasp failed: {exc}")
        finally:
            self.grasp_busy = False

    def _reset_scene(self) -> None:
        self.need_reset = False
        self.env.sim.reset_scene()
        open_gripper(self.env)
        self.closing_axis_index = 0
        self.settings.closing_axis = CLOSING_AXES[0]
        self.pending_yaw_deg = 0.0
        self.need_grasp = False
        self.need_preview = True
        self.report_preview = True
        print("[world_center_up debug] scene reset.")


class WorldCenterUpGraspEngineDebugEnv(UnisisBaseEnv):
    """Minimal Franka scene with one rectangular block for world_center_up testing."""

    def __init__(self) -> None:
        super().__init__(
            BaseEnvConfig(
                device=Device.CPU,
                genesis_precision="32",
                show_viewer=True,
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

        sim_options = SimOptionsConfig(
            dt=self.config.dt,
            gravity=self.config.gravity,
        )
        self.sim.create_scene(
            auto_build=False,
            sim_options=sim_options,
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
        self._step_dt_seconds = float(sim_options.dt)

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


def _build_grasp_context(settings: WorldCenterUpGraspSettings) -> GraspContext:
    return GraspContext(
        budget=1,
        object_pos=np.zeros(3, dtype=np.float64),
        object_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        pregrasp_offset=settings.pregrasp_offset,
        width_clearance=settings.width_clearance,
        max_gripper_width=settings.max_gripper_width,
        min_gripper_width=settings.min_gripper_width,
    )


def _build_grasp_kwargs(settings: WorldCenterUpGraspSettings) -> dict[str, Any]:
    context: dict[str, Any] = {"closing_axis": settings.closing_axis}
    if settings.world_top_inset is not None:
        context["world_top_inset"] = settings.world_top_inset
    return {
        "grasp_context": {
            "pregrasp_offset": settings.pregrasp_offset,
            "width_clearance": settings.width_clearance,
            "max_gripper_width": settings.max_gripper_width,
            "min_gripper_width": settings.min_gripper_width,
            "budget": 1,
        },
        "grasp_engine": {
            "world_center_up": {
                "init": {},
                "context": context,
            },
        },
    }


def generate_world_center_up_candidate(
    target_entity: Any,
    settings: WorldCenterUpGraspSettings,
) -> GraspCandidate:
    mesh = extract_entity_trimesh(target_entity, prefer_visual=True)
    engine = WorldCenterUpGraspEngine()
    common_context = _build_grasp_context(settings)
    common_context.object_pos = to_numpy(target_entity.get_pos()).reshape(-1)
    common_context.object_quat_wxyz = to_numpy(target_entity.get_quat()).reshape(-1)
    private_context: dict[str, Any] = {"closing_axis": settings.closing_axis}
    if settings.world_top_inset is not None:
        private_context["world_top_inset"] = settings.world_top_inset
    candidates = engine.run(mesh, common_context, private_context)
    if not candidates:
        raise RuntimeError("WorldCenterUpGraspEngine produced no candidates.")
    return candidates[0]


def print_world_center_up_report(
    settings: WorldCenterUpGraspSettings,
    candidate: GraspCandidate,
) -> None:
    print(
        "[world_center_up debug] "
        f"closing_axis={settings.closing_axis!r} "
        f"width={candidate.width:.4f} "
        f"top_inset={candidate.metadata.get('top_inset')!r}"
    )
    print(f"  grasp_pos={np.round(candidate.pos, 4)}")
    print(f"  pregrasp_pos={np.round(candidate.pregrasp_pos, 4)}")
    print(f"  closing_axis_vec={np.round(candidate.closing_axis, 4)}")


def _register_viewer_keybinds(controller: WorldCenterUpDebugController) -> None:
    scene = controller.env.sim.get_scene()
    viewer = getattr(scene, "viewer", None) if scene is not None else None
    if viewer is None or not hasattr(viewer, "register_keybinds"):
        print(
            "[world_center_up debug] Viewer keybinds unavailable; "
            "keyboard controls are disabled."
        )
        return

    from genesis.vis.keybindings import Key, KeyAction, Keybind

    viewer.register_keybinds(
        Keybind(
            "rotate_block_yaw",
            Key.R,
            KeyAction.HOLD,
            callback=controller.queue_rotate,
        ),
        Keybind(
            "execute_world_center_up_grasp",
            Key.G,
            KeyAction.PRESS,
            callback=controller.queue_grasp,
        ),
        Keybind(
            "cycle_world_center_up_closing_axis",
            Key.Y,
            KeyAction.PRESS,
            callback=controller.queue_cycle_closing_axis,
        ),
        Keybind(
            "reset_world_center_up_scene",
            Key.S,
            KeyAction.PRESS,
            callback=controller.queue_reset,
        ),
    )
    print("[world_center_up debug] Keyboard controls:")
    print("  R (hold): rotate block around world +Z")
    print("  G: grasp with active closing_axis")
    print("  Y: cycle closing_axis")
    print("  S: reset scene")


def main() -> None:
    settings = WorldCenterUpGraspSettings()
    env = WorldCenterUpGraspEngineDebugEnv()
    try:
        env.create_scene(auto_build=True)
        env.step(500)
        open_gripper(env)

        block = env.require_entity(BLOCK_NAME)
        controller = WorldCenterUpDebugController(
            env=env,
            block=block,
            settings=settings,
        )
        controller.need_preview = True
        controller.report_preview = True
        _register_viewer_keybinds(controller)

        while True:
            controller.process_pending()
            env.step(MAIN_LOOP_STEP_MS)
    finally:
        env.close()


if __name__ == "__main__":
    main()
