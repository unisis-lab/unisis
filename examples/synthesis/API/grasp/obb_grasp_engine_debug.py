"""
Debug OBBGraspEngine on the Libero KITCHEN_SCENE3 moka-pot scene.

Edit ``ObbGraspSettings`` below, then run from repo root:

    uv run python examples/synthesis/API/grasp/obb_grasp_engine_debug.py

Press ``Y`` in the viewer to cycle OBB grasp candidates.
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
from unisis.synthesis.utils.engines.grasp import OBBGraspEngine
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
class OrientedBBoxDebug:
    mesh_local: Any
    center_local: np.ndarray
    axes_local: np.ndarray
    extents: np.ndarray


@dataclass
class ObbGraspSettings:
    obb_surface_offset: float = 0.012
    pregrasp_offset: float = 0.08
    width_clearance: float = 0.01
    max_gripper_width: float = 0.078
    min_gripper_width: float = 0.005
    budget: int = 24
    candidate_index: int = 0


class ObbGraspEngineDebugEnv(UnisisBaseEnv):
    """Load KITCHEN_SCENE3 and visualize OBBGraspEngine candidates on the moka pot."""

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


def _build_grasp_context(settings: ObbGraspSettings) -> GraspContext:
    return GraspContext(
        budget=settings.budget,
        object_pos=np.zeros(3, dtype=np.float64),
        object_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        pregrasp_offset=settings.pregrasp_offset,
        width_clearance=settings.width_clearance,
        max_gripper_width=settings.max_gripper_width,
        min_gripper_width=settings.min_gripper_width,
    )


def extract_oriented_bbox(target_entity: Any) -> OrientedBBoxDebug:
    mesh = merge_trimesh(extract_entity_trimesh(target_entity, prefer_visual=True))
    obb_mesh = mesh.bounding_box_oriented.copy()
    obb_tf = np.asarray(obb_mesh.primitive.transform, dtype=np.float64)
    obb_mesh.visual.face_colors = np.tile(
        np.array([40, 210, 255, 70], dtype=np.uint8),
        (len(obb_mesh.faces), 1),
    )
    return OrientedBBoxDebug(
        mesh_local=obb_mesh,
        center_local=obb_tf[:3, 3].copy(),
        axes_local=np.asarray(obb_tf[:3, :3], dtype=np.float64),
        extents=np.asarray(obb_mesh.primitive.extents, dtype=np.float64),
    )


def generate_obb_candidates(
    target_entity: Any,
    settings: ObbGraspSettings,
) -> list[GraspCandidate]:
    mesh = extract_entity_trimesh(target_entity, prefer_visual=True)
    engine = OBBGraspEngine()
    common_context = _build_grasp_context(settings)
    private_context = {"obb_surface_offset": settings.obb_surface_offset}
    return engine.run(mesh, common_context, private_context)


def show_oriented_bbox_debug(
    env: ObbGraspEngineDebugEnv,
    target_entity: Any,
    oriented_bbox: OrientedBBoxDebug,
) -> None:
    scene = env.sim.get_scene()
    if scene is None or not hasattr(scene, "draw_debug_mesh"):
        print("[obb debug] draw_debug_mesh is unavailable; skipping OBB overlay.")
        return

    object_pos = to_numpy(target_entity.get_pos()).reshape(-1)
    object_quat = to_numpy(target_entity.get_quat()).reshape(-1)
    world_transform = make_transform(object_pos, object_quat)
    scene.draw_debug_mesh(oriented_bbox.mesh_local, T=world_transform)

    center_world = transform_point(object_pos, object_quat, oriented_bbox.center_local)
    axes_world = world_transform[:3, :3] @ oriented_bbox.axes_local
    obb_frame_quat = rotmat_to_quat_wxyz(axes_world)
    if hasattr(scene, "draw_debug_frame"):
        scene.draw_debug_frame(
            T=make_transform(center_world, obb_frame_quat),
            axis_length=float(np.max(oriented_bbox.extents) * 0.55),
            origin_size=0.006,
            axis_radius=0.003,
        )


def print_obb_debug_report(
    settings: ObbGraspSettings,
    oriented_bbox: OrientedBBoxDebug,
    world_candidates: list[GraspCandidate],
) -> None:
    active_index = settings.candidate_index % len(world_candidates)
    print(
        "[obb debug] "
        f"obb_surface_offset={settings.obb_surface_offset:.4f} "
        f"pregrasp_offset={settings.pregrasp_offset:.4f} "
        f"width_clearance={settings.width_clearance:.4f} "
        f"max_gripper_width={settings.max_gripper_width:.4f}"
    )
    print(
        "[obb debug] oriented bbox extents (local): "
        f"{np.round(oriented_bbox.extents, 4)} "
        f"center_local={np.round(oriented_bbox.center_local, 4)}"
    )
    print(
        f"[obb debug] {len(world_candidates)} candidate(s), showing index {active_index}"
    )
    for index, candidate in enumerate(world_candidates):
        prefix = "->" if index == active_index else "  "
        print(
            f"{prefix} [{index}] label={candidate.label!r} "
            f"score={candidate.score:.4f} width={candidate.width:.4f}"
        )
        print(f"     grasp_pos={np.round(candidate.pos, 4)}")
        print(f"     pregrasp_pos={np.round(candidate.pregrasp_pos, 4)}")


def show_obb_candidate_debug_frames(
    env: ObbGraspEngineDebugEnv,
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
    settings = ObbGraspSettings()
    env = ObbGraspEngineDebugEnv()
    try:
        env.load_kitchen_scene()
        env.step(500)

        target_entity = env.require_entity(TARGET_OBJECT_NAME)
        oriented_bbox = extract_oriented_bbox(target_entity)
        show_oriented_bbox_debug(env, target_entity, oriented_bbox)

        local_candidates = generate_obb_candidates(target_entity, settings)
        if not local_candidates:
            raise RuntimeError("OBBGraspEngine produced no candidates.")

        world_candidates = sync_candidates_to_world(local_candidates, target_entity)
        active_index = settings.candidate_index % len(world_candidates)

        def show_active_candidate() -> None:
            show_obb_candidate_debug_frames(
                env,
                candidate=world_candidates[active_index],
            )
            print_obb_debug_report(settings, oriented_bbox, world_candidates)

        def cycle_candidate() -> None:
            nonlocal active_index
            active_index = (active_index + 1) % len(world_candidates)
            settings.candidate_index = active_index
            show_active_candidate()

        show_active_candidate()

        scene = env.sim.get_scene()
        viewer = getattr(scene, "viewer", None) if scene is not None else None
        if viewer is not None and hasattr(viewer, "register_keybinds"):
            from genesis.vis.keybindings import Key, KeyAction, Keybind

            viewer.register_keybinds(
                Keybind(
                    "cycle_grasp_candidate",
                    Key.Y,
                    KeyAction.PRESS,
                    callback=cycle_candidate,
                ),
            )
            print("[obb debug] Press Y to cycle grasp candidates.")
        else:
            print(
                "[obb debug] Viewer keybinds unavailable; Y will not cycle candidates."
            )

        while True:
            env.step(1000)
    finally:
        env.close()


if __name__ == "__main__":
    main()
