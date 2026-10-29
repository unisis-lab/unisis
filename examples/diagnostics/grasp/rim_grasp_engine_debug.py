"""
Interactive debug demo for RimGraspEngine on a generated mug asset.

Run from repo root:

    uv run python examples/diagnostics/grasp/rim_grasp_engine_debug.py

Viewer controls:
    Y: cycle rim grasp candidate
    G: execute grasp_object with the rim engine
    S: reset the scene and open the gripper
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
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
from unisis.synthesis.utils.api.common import sync_candidates_to_world
from unisis.synthesis.utils.api.primitives.grasp import _resolve_symmetric_grasp_pose
from unisis.synthesis.utils.debug import update_grasp_debug_frames
from unisis.synthesis.utils.engines.grasp import RimGraspEngine
from unisis.synthesis.utils.engines.grasp.geometry import extract_entity_trimesh
from unisis.synthesis.utils.engines.grasp.models import GraspCandidate, GraspContext

CUP_NAME = "rim_cup"
TABLE_NAME = "table"
CUP_MESH_PATH = (
    Path(__file__).resolve().parents[3]
    / "output/new_generate_scene/004_living_room/generated_assets/recentered/mug/53420893c98d4de992dea72a94110fe5.glb"
)
CUP_SCALE = 0.00105
TABLE_SIZE = [0.5, 0.8, 0.2]
TABLE_POSITION = [0.5, 0.0, TABLE_SIZE[2] * 0.5]
MAIN_LOOP_STEP_MS = 50


@dataclass
class RimGraspSettings:
    rim_axis: str = "+z"
    rim_approach_mode: str = "top_down"
    rim_candidate_count: int = 16
    rim_outset: float = 0.006
    rim_depth: float = 0.01
    rim_top_fraction: float = 0.45
    pregrasp_offset: float = 0.08
    width_clearance: float = 0.004
    max_gripper_width: float = 0.078
    min_gripper_width: float = 0.005
    candidate_index: int = 0


@dataclass
class RimDebugController:
    env: RimGraspEngineDebugEnv
    cup: Any
    settings: RimGraspSettings
    need_preview: bool = False
    report_preview: bool = False
    need_grasp: bool = False
    need_reset: bool = False
    grasp_busy: bool = False

    def queue_cycle_candidate(self) -> None:
        self.settings.candidate_index += 1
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
        if self.need_grasp:
            self.need_grasp = False
            self._execute_grasp()
        if self.need_preview:
            self.need_preview = False
            self._show_preview()

    def _show_preview(self) -> None:
        candidates = generate_rim_candidates(self.cup, self.settings)
        if not candidates:
            print("[rim debug] preview skipped: RimGraspEngine produced no candidates.")
            return
        world_candidates = sync_candidates_to_world(candidates, self.cup)
        active_index = self.settings.candidate_index % len(world_candidates)
        candidate = world_candidates[active_index]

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
            print_rim_debug_report(self.settings, world_candidates, active_index)
            self.report_preview = False

    def _execute_grasp(self) -> None:
        if self.grasp_busy:
            print("[rim debug] grasp already in progress.")
            return
        self.grasp_busy = True
        try:
            result = grasp_object(
                self.env,
                CUP_NAME,
                grasp_kwargs=_build_grasp_kwargs(self.settings),
            )
            print(
                "[rim debug] grasp finished. "
                f"candidate={result['candidate'].label!r} "
                f"width={result['candidate'].width:.4f}"
            )
        except Exception as exc:
            print(f"[rim debug] grasp failed: {exc}")
        finally:
            self.grasp_busy = False

    def _reset_scene(self) -> None:
        self.need_reset = False
        self.env.sim.reset_scene()
        open_gripper(self.env)
        self.settings.candidate_index = 0
        self.need_preview = True
        self.report_preview = True
        print("[rim debug] scene reset.")


class RimGraspEngineDebugEnv(UnisisBaseEnv):
    """Minimal Franka scene with one generated mug asset for rim grasp testing."""

    def __init__(self, cup_mesh_path: Path) -> None:
        super().__init__(
            BaseEnvConfig(
                device=Device.CPU,
                genesis_precision="32",
                show_viewer=True,
                auto_add_ground=True,
                enable_unity_sync=False,
                camera_pos=(1.2, -1.0, 0.75),
                camera_lookat=(0.45, 0.0, 0.28),
                camera_fov=35.0,
            )
        )
        self.cup_mesh_path = cup_mesh_path
        self.cup_position = _cup_position_on_table(cup_mesh_path)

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
        self.cup = self.add_entity(
            {
                "type": "mesh",
                "name": CUP_NAME,
                "file": str(self.cup_mesh_path),
                "position": self.cup_position,
                "scale": CUP_SCALE,
                "fixed": False,
                "decimate": False,
                "convexify": False,
                "surface_color": [0.95, 0.65, 0.20],
            }
        )


def _build_grasp_context(settings: RimGraspSettings) -> GraspContext:
    return GraspContext(
        budget=settings.rim_candidate_count,
        object_pos=np.zeros(3, dtype=np.float64),
        object_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        pregrasp_offset=settings.pregrasp_offset,
        width_clearance=settings.width_clearance,
        max_gripper_width=settings.max_gripper_width,
        min_gripper_width=settings.min_gripper_width,
    )


def _build_rim_context(settings: RimGraspSettings) -> dict[str, Any]:
    return {
        "rim_axis": settings.rim_axis,
        "rim_approach_mode": settings.rim_approach_mode,
        "rim_candidate_count": settings.rim_candidate_count,
        "rim_outset": settings.rim_outset,
        "rim_depth": settings.rim_depth,
        "rim_top_fraction": settings.rim_top_fraction,
    }


def _build_grasp_kwargs(settings: RimGraspSettings) -> dict[str, Any]:
    return {
        "grasp_context": {
            "pregrasp_offset": settings.pregrasp_offset,
            "width_clearance": settings.width_clearance,
            "max_gripper_width": settings.max_gripper_width,
            "min_gripper_width": settings.min_gripper_width,
            "budget": settings.rim_candidate_count,
        },
        "grasp_engine": {
            "rim": {
                "init": {},
                "context": _build_rim_context(settings),
            },
        },
    }


def generate_rim_candidates(
    target_entity: Any,
    settings: RimGraspSettings,
) -> list[GraspCandidate]:
    mesh = extract_entity_trimesh(target_entity, prefer_visual=True)
    engine = RimGraspEngine()
    return engine.run(
        mesh, _build_grasp_context(settings), _build_rim_context(settings)
    )


def print_rim_debug_report(
    settings: RimGraspSettings,
    world_candidates: list[GraspCandidate],
    active_index: int,
) -> None:
    print(
        "[rim debug] "
        f"axis={settings.rim_axis!r} "
        f"approach_mode={settings.rim_approach_mode!r} "
        f"candidate={active_index + 1}/{len(world_candidates)}"
    )
    for index, candidate in enumerate(world_candidates):
        prefix = "->" if index == active_index else "  "
        print(
            f"{prefix} [{index}] label={candidate.label!r} "
            f"score={candidate.score:.4f} width={candidate.width:.4f}"
        )
        if index == active_index:
            print(f"     grasp_pos={np.round(candidate.pos, 4)}")
            print(f"     pregrasp_pos={np.round(candidate.pregrasp_pos, 4)}")
            print(f"     approach_axis={np.round(candidate.approach_axis, 4)}")
            print(f"     closing_axis={np.round(candidate.closing_axis, 4)}")
            print(
                "     rim="
                f"center={np.round(candidate.metadata.get('rim_center'), 4)} "
                f"radius={candidate.metadata.get('rim_radius'):.4f} "
                f"inner={candidate.metadata.get('rim_inner_radius')}"
            )


def _cup_position_on_table(mesh_path: Path) -> list[float]:
    import trimesh

    loaded = trimesh.load(mesh_path, force="scene")
    mesh = loaded.to_geometry() if isinstance(loaded, trimesh.Scene) else loaded
    table_top = TABLE_POSITION[2] + TABLE_SIZE[2] * 0.5
    bottom_z = float(mesh.bounds[0, 2]) * CUP_SCALE
    return [0.45, 0.0, table_top - bottom_z + 0.002]


def _register_viewer_keybinds(controller: RimDebugController) -> None:
    scene = controller.env.sim.get_scene()
    viewer = getattr(scene, "viewer", None) if scene is not None else None
    if viewer is None or not hasattr(viewer, "register_keybinds"):
        print(
            "[rim debug] Viewer keybinds unavailable; keyboard controls are disabled."
        )
        return

    from genesis.vis.keybindings import Key, KeyAction, Keybind

    viewer.register_keybinds(
        Keybind(
            "cycle_rim_grasp_candidate",
            Key.Y,
            KeyAction.PRESS,
            callback=controller.queue_cycle_candidate,
        ),
        Keybind(
            "execute_rim_grasp",
            Key.G,
            KeyAction.PRESS,
            callback=controller.queue_grasp,
        ),
        Keybind(
            "reset_rim_grasp_scene",
            Key.S,
            KeyAction.PRESS,
            callback=controller.queue_reset,
        ),
    )
    print("[rim debug] Keyboard controls:")
    print("  Y: cycle rim grasp candidate")
    print("  G: grasp with rim engine")
    print("  S: reset scene")


def main() -> None:
    cup_mesh_path = CUP_MESH_PATH
    if not cup_mesh_path.is_file():
        raise FileNotFoundError(f"Cup mesh asset not found: {cup_mesh_path}")

    settings = RimGraspSettings()
    env = RimGraspEngineDebugEnv(cup_mesh_path)
    try:
        env.create_scene(auto_build=True)
        env.step(500)
        open_gripper(env)

        cup = env.require_entity(CUP_NAME)
        controller = RimDebugController(env=env, cup=cup, settings=settings)
        controller.need_preview = True
        controller.report_preview = True
        _register_viewer_keybinds(controller)

        while env.sim.is_interactive_viewer_running():
            controller.process_pending()
            env.step(MAIN_LOOP_STEP_MS)
    finally:
        env.close()


if __name__ == "__main__":
    main()
