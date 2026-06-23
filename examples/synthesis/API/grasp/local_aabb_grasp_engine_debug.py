"""
Debug LocalAABBGraspEngine on the Libero KITCHEN_SCENE3 moka-pot scene.

Edit ``LocalAABBGraspSettings`` below, then run from repo root:

    uv run python examples/synthesis/API/grasp/local_aabb_grasp_engine_debug.py

Press ``Y`` in the viewer to cycle local AABB debug cases and candidates.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from unisis.engine.config import Device
from unisis.synthesis.utils import BaseEnvConfig, UnisisBaseEnv
from unisis.synthesis.utils.api.common import sync_candidates_to_world
from unisis.synthesis.utils.api.primitives.grasp import _resolve_symmetric_grasp_pose
from unisis.synthesis.utils.debug import update_grasp_debug_frames
from unisis.synthesis.utils.engines.grasp import LocalAABBGraspEngine
from unisis.synthesis.utils.engines.grasp.geometry import (
    extract_entity_trimesh,
    make_transform,
    merge_trimesh,
    rotmat_to_quat_wxyz,
    to_numpy,
    transform_point,
)
from unisis.synthesis.utils.engines.grasp.models import GraspCandidate, GraspContext

REPO_ROOT = Path(__file__).resolve().parents[4]
SCENE_YAML = (
    REPO_ROOT
    / "examples/synthesis/scene_yaml/libero/libero_10"
    / "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it.yaml"
)
TARGET_OBJECT_NAME = "moka_pot_1"


@dataclass
class LocalAABBDebug:
    mesh_local: Any
    center_local: np.ndarray
    axes_local: np.ndarray
    extents: np.ndarray
    bounds: np.ndarray


@dataclass
class LocalAABBGraspSettings:
    local_aabb_surface_offset: float = 0.012
    # Local [x, y, z] offset applied to the AABB center before projecting.
    local_aabb_center_offset: tuple[float, float, float] | None = (0, 0, 0.1)
    pregrasp_offset: float = 0.08
    width_clearance: float = 0.01
    max_gripper_width: float = 0.078
    min_gripper_width: float = 0.005
    budget: int = 24
    case_index: int = 0
    candidate_index: int = 0

    def current_case(self) -> LocalAABBGraspCase:
        return LOCAL_AABB_GRASP_CASES[self.case_index % len(LOCAL_AABB_GRASP_CASES)]


@dataclass(frozen=True)
class LocalAABBGraspCase:
    name: str
    local_aabb_direction: str
    approach_axis: str | tuple[float, float, float] | None = None
    approach_axis_frame: str = "object"


LOCAL_AABB_DIRECTIONS = ("+x", "+y", "+z", "-x", "-y", "-z")
LOCAL_AABB_GRASP_CASES = tuple(
    LocalAABBGraspCase(
        name=f"direction {direction}",
        local_aabb_direction=direction,
    )
    for direction in LOCAL_AABB_DIRECTIONS
) + (
    LocalAABBGraspCase(
        name="object approach +z",
        local_aabb_direction="+y",
        approach_axis="+z",
        approach_axis_frame="object",
    ),
    LocalAABBGraspCase(
        name="object diagonal approach",
        local_aabb_direction="+y",
        approach_axis=(0.0, -0.7071, -0.7071),
        approach_axis_frame="object",
    ),
    LocalAABBGraspCase(
        name="world approach -z",
        local_aabb_direction="+y",
        approach_axis="-z",
        approach_axis_frame="world",
    ),
    LocalAABBGraspCase(
        name="closing fallback check",
        local_aabb_direction="+z",
        approach_axis="+x",
        approach_axis_frame="object",
    ),
)


class LocalAABBGraspEngineDebugEnv(UnisisBaseEnv):
    """Load KITCHEN_SCENE3 and visualize LocalAABBGraspEngine candidates."""

    def __init__(self) -> None:
        super().__init__(
            BaseEnvConfig(
                device=Device.CPU,
                genesis_precision="32",
                show_viewer=True,
                auto_add_ground=False,
            )
        )
        self.scene_yaml_path = SCENE_YAML.resolve()

    def initialize(self) -> None:
        if self._initialized:
            return
        self.sim.initialize(logging_level="warning")
        self._initialized = True

    def load_kitchen_scene(self) -> None:
        if not self.scene_yaml_path.is_file():
            raise FileNotFoundError(f"Scene YAML not found: {self.scene_yaml_path}")
        self.load_scene_from_yaml(self.scene_yaml_path, auto_build=True)


def _build_grasp_context(
    settings: LocalAABBGraspSettings,
    target_entity: Any,
) -> GraspContext:
    return GraspContext(
        budget=settings.budget,
        object_pos=np.zeros(3, dtype=np.float64),
        object_quat_wxyz=to_numpy(target_entity.get_quat()).reshape(-1),
        pregrasp_offset=settings.pregrasp_offset,
        width_clearance=settings.width_clearance,
        max_gripper_width=settings.max_gripper_width,
        min_gripper_width=settings.min_gripper_width,
    )


def extract_local_aabb(target_entity: Any) -> LocalAABBDebug:
    mesh = merge_trimesh(extract_entity_trimesh(target_entity, prefer_visual=True))
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    aabb_mesh = mesh.bounding_box.copy()
    aabb_mesh.visual.face_colors = np.tile(
        np.array([255, 180, 40, 70], dtype=np.uint8),
        (len(aabb_mesh.faces), 1),
    )
    return LocalAABBDebug(
        mesh_local=aabb_mesh,
        center_local=0.5 * (bounds[0] + bounds[1]),
        axes_local=np.eye(3, dtype=np.float64),
        extents=bounds[1] - bounds[0],
        bounds=bounds,
    )


def generate_local_aabb_candidates(
    target_entity: Any,
    settings: LocalAABBGraspSettings,
) -> list[GraspCandidate]:
    mesh = extract_entity_trimesh(target_entity, prefer_visual=True)
    engine = LocalAABBGraspEngine()
    common_context = _build_grasp_context(settings, target_entity)
    debug_case = settings.current_case()
    private_context = {
        "local_aabb_center_offset": settings.local_aabb_center_offset,
        "local_aabb_surface_offset": settings.local_aabb_surface_offset,
        "local_aabb_direction": debug_case.local_aabb_direction,
    }
    if debug_case.approach_axis is not None:
        private_context["approach_axis"] = debug_case.approach_axis
        private_context["approach_axis_frame"] = debug_case.approach_axis_frame
    return engine.run(mesh, common_context, private_context)


def show_local_aabb_debug(
    env: LocalAABBGraspEngineDebugEnv,
    target_entity: Any,
    local_aabb: LocalAABBDebug,
) -> None:
    scene = env.sim.get_scene()
    if scene is None or not hasattr(scene, "draw_debug_mesh"):
        print(
            "[local aabb debug] draw_debug_mesh is unavailable; skipping AABB overlay."
        )
        return

    object_pos = to_numpy(target_entity.get_pos()).reshape(-1)
    object_quat = to_numpy(target_entity.get_quat()).reshape(-1)
    world_transform = make_transform(object_pos, object_quat)
    scene.draw_debug_mesh(local_aabb.mesh_local, T=world_transform)

    center_world = transform_point(object_pos, object_quat, local_aabb.center_local)
    axes_world = world_transform[:3, :3] @ local_aabb.axes_local
    aabb_frame_quat = rotmat_to_quat_wxyz(axes_world)
    if hasattr(scene, "draw_debug_frame"):
        scene.draw_debug_frame(
            T=make_transform(center_world, aabb_frame_quat),
            axis_length=float(np.max(local_aabb.extents) * 0.55),
            origin_size=0.006,
            axis_radius=0.003,
        )


def print_local_aabb_debug_report(
    settings: LocalAABBGraspSettings,
    local_aabb: LocalAABBDebug,
    world_candidates: list[GraspCandidate],
) -> None:
    debug_case = settings.current_case()
    active_index = settings.candidate_index % len(world_candidates)
    print(
        "[local aabb debug] "
        f"case={settings.case_index % len(LOCAL_AABB_GRASP_CASES) + 1}/"
        f"{len(LOCAL_AABB_GRASP_CASES)} {debug_case.name!r} "
        f"local_aabb_surface_offset={settings.local_aabb_surface_offset:.4f} "
        f"local_aabb_direction={debug_case.local_aabb_direction!r} "
        f"approach_axis={debug_case.approach_axis!r} "
        f"approach_axis_frame={debug_case.approach_axis_frame!r} "
        f"local_aabb_center_offset={settings.local_aabb_center_offset!r} "
        f"pregrasp_offset={settings.pregrasp_offset:.4f} "
        f"width_clearance={settings.width_clearance:.4f} "
        f"max_gripper_width={settings.max_gripper_width:.4f}"
    )
    print(
        "[local aabb debug] local AABB extents: "
        f"{np.round(local_aabb.extents, 4)} "
        f"center_local={np.round(local_aabb.center_local, 4)} "
        f"bounds={np.round(local_aabb.bounds, 4)}"
    )
    print(
        "[local aabb debug] "
        f"{len(world_candidates)} candidate(s), showing index {active_index}"
    )
    for index, candidate in enumerate(world_candidates):
        prefix = "->" if index == active_index else "  "
        print(
            f"{prefix} [{index}] label={candidate.label!r} "
            f"score={candidate.score:.4f} width={candidate.width:.4f}"
        )
        print(f"     grasp_pos={np.round(candidate.pos, 4)}")
        print(f"     pregrasp_pos={np.round(candidate.pregrasp_pos, 4)}")
        print(f"     approach_axis={np.round(candidate.approach_axis, 4)}")
        print(f"     closing_axis={np.round(candidate.closing_axis, 4)}")
        motion_axis = candidate.metadata.get("motion_approach_axis")
        if motion_axis is not None:
            print(f"     motion_approach_axis={np.round(motion_axis, 4)}")


def show_local_aabb_candidate_debug_frames(
    env: LocalAABBGraspEngineDebugEnv,
    *,
    candidate: GraspCandidate,
) -> None:
    robot_adapter = env.require_robot_adapter()
    _, current_ee_quat = robot_adapter.get_ee_pose()
    (
        candidate,
        _hand_grasp_pos,
        _hand_grasp_quat,
        hand_pregrasp_pos,
        hand_pregrasp_quat,
    ) = _resolve_symmetric_grasp_pose(robot_adapter, candidate, current_ee_quat)

    update_grasp_debug_frames(
        env,
        grasp_pos=candidate.pos,
        grasp_quat=candidate.rot,
        pregrasp_pos=candidate.pregrasp_pos,
        pregrasp_quat=candidate.rot,
        robot_target_pos=hand_pregrasp_pos,
        robot_target_quat=hand_pregrasp_quat,
    )
    env.step()


def main() -> None:
    settings = LocalAABBGraspSettings()
    env = LocalAABBGraspEngineDebugEnv()
    try:
        env.load_kitchen_scene()
        env.step(500)

        target_entity = env.require_entity(TARGET_OBJECT_NAME)
        local_aabb = extract_local_aabb(target_entity)
        show_local_aabb_debug(env, target_entity, local_aabb)

        world_candidates: list[GraspCandidate] = []
        active_index = 0

        def rebuild_candidates() -> None:
            nonlocal active_index, world_candidates
            local_candidates = generate_local_aabb_candidates(target_entity, settings)
            if not local_candidates:
                raise RuntimeError(
                    "LocalAABBGraspEngine produced no candidates for "
                    f"{settings.current_case().name!r}."
                )
            world_candidates = sync_candidates_to_world(
                local_candidates,
                target_entity,
            )
            active_index = settings.candidate_index % len(world_candidates)

        rebuild_candidates()

        def show_active_candidate() -> None:
            show_local_aabb_candidate_debug_frames(
                env,
                candidate=world_candidates[active_index],
            )
            print_local_aabb_debug_report(settings, local_aabb, world_candidates)

        def cycle_candidate() -> None:
            nonlocal active_index
            active_index = (active_index + 1) % len(world_candidates)
            if active_index == 0:
                settings.case_index = (settings.case_index + 1) % len(
                    LOCAL_AABB_GRASP_CASES
                )
                settings.candidate_index = 0
                rebuild_candidates()
            else:
                settings.candidate_index = active_index
            show_active_candidate()

        show_active_candidate()

        scene = env.sim.get_scene()
        viewer = getattr(scene, "viewer", None) if scene is not None else None
        if viewer is not None and hasattr(viewer, "register_keybinds"):
            from genesis.vis.keybindings import Key, KeyAction, Keybind

            viewer.register_keybinds(
                Keybind(
                    "cycle_local_aabb_grasp_candidate",
                    Key.Y,
                    KeyAction.PRESS,
                    callback=cycle_candidate,
                ),
            )
            print("[local aabb debug] Press Y to cycle debug cases/candidates.")
        else:
            print(
                "[local aabb debug] Viewer keybinds unavailable; "
                "Y will not cycle debug cases/candidates."
            )

        while True:
            env.step(1000)
    finally:
        env.close()


if __name__ == "__main__":
    main()
