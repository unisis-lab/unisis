"""Helpers for Unisis backend snapshots, checkpoints, and scene lifecycle."""

from __future__ import annotations

import logging
import os
from typing import Any, Union

logger = logging.getLogger(__name__)

PHYSICS_KEY = "physics"
CONTROL_KEY = "control"
STEP_INDEX_KEY = "step_index"


def is_unisis_backend_snapshot(state: Any) -> bool:
    return isinstance(state, dict) and PHYSICS_KEY in state


def pack_backend_snapshot(
    physics: Any,
    *,
    control: dict[str, list[float]] | None = None,
    step_index: int | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {PHYSICS_KEY: physics}
    if control is not None:
        out[CONTROL_KEY] = control
    if step_index is not None:
        out[STEP_INDEX_KEY] = int(step_index)
    return out


def unpack_backend_snapshot(
    state: Any,
) -> tuple[Any, dict[str, list[float]] | None, int | None]:
    """Return (physics, control_forces, step_index). Legacy SimState passes through."""
    if is_unisis_backend_snapshot(state):
        physics = state[PHYSICS_KEY]
        control = state.get(CONTROL_KEY)
        step_index = state.get(STEP_INDEX_KEY)
        if step_index is None:
            step_index = getattr(physics, "_unisis_captured_step_index", None)
        if control is not None and not isinstance(control, dict):
            control = None
        return physics, control, step_index
    return state, None, getattr(state, "_unisis_captured_step_index", None)


def register_unity_scene_meshes(sim: Any) -> None:
    """Register mesh entities with the active Unity plugin after scene creation."""
    if sim._unity_plugin is None:
        return
    for entity in sim._entities_for_mesh:
        if entity.get_backend_index() is not None:
            sim._unity_plugin.register_entity_for_mesh(entity)
    for entity in sim._entity_manager.get_all_entities():
        if (
            entity.type in ("mjcf", "urdf", "usd", "mesh", "flex")
            and entity.get_backend_index() is not None
            and entity not in sim._entities_for_mesh
        ):
            sim._unity_plugin.register_entity_for_mesh(entity)


def ensure_default_ground_entity(sim: Any) -> None:
    """Prepend an implicit ground plane entity if no plane is present."""
    has_plane = any(
        getattr(e, "type", None) == "plane"
        for e in sim._entity_manager.get_all_entities()
    )
    if not has_plane and not sim._entity_manager.has_entity("__unisis_default_ground"):
        sim._entity_manager.prepend_entity(
            {
                "id": "__unisis_default_ground",
                "type": "plane",
                "position": [0.0, 0.0, 0.0],
            }
        )


def reset_scene_impl(sim: Any, *, reset_step_count: bool = True) -> None:
    """Restore initial entity states, clear residual backend forces, and run reset hooks."""
    if not sim._scene_manager.is_open() or not sim._scene_manager.is_built():
        return
    sim._position_random_episode = getattr(sim, "_position_random_episode", 0) + 1
    episode_idx = sim._position_random_episode

    scene = sim._scene_manager.get_scene()
    if (
        scene is not None
        and sim._backend is not None
        and hasattr(sim._backend, "on_reset_scene")
    ):
        try:
            sim._backend.on_reset_scene(scene)
        except Exception as exc:
            logger.warning("reset_scene: on_reset_scene failed: %s", exc)

    from unisis.scene.position import (
        sample_position_from_entity_config,
        should_randomize_position_on_reset,
    )

    for entity in sim._entity_manager.get_all_entities():
        cfg = entity.config
        if should_randomize_position_on_reset(cfg):
            new_pos = sample_position_from_entity_config(
                cfg,
                entity_id=entity.id,
                episode_index=episode_idx,
            )
            entity.restore_initial_state()
            entity.set_position(new_pos)
            entity.sync_to_backend()
            entity.save_initial_state()
        else:
            entity.restore_initial_state()
            entity.sync_to_backend()

    if (
        scene is not None
        and sim._backend is not None
        and hasattr(sim._backend, "clear_scene_residual_state")
    ):
        try:
            sim._backend.clear_scene_residual_state(scene)
        except Exception as exc:
            logger.warning("reset_scene: clear_scene_residual_state failed: %s", exc)
    if sim._unity_plugin is not None:
        from unisis.engine.commands.handler.joint import JointHandler

        JointHandler._recent_joint_controls.clear()
        spring_handler = getattr(sim._unity_plugin.server, "spring_drag_handler", None)
        if spring_handler is not None and hasattr(spring_handler, "_clear"):
            spring_handler._clear()
    for cb in sim._reset_callbacks:
        try:
            cb()
        except Exception as exc:
            logger.warning("reset_scene: reset callback failed: %s", exc)
    if reset_step_count:
        sim._step_count = 0
    if (
        sim._trajectory_recorder is not None
        and sim._trajectory_recorder.config.clear_on_reset
    ):
        sim._trajectory_recorder.clear()


def _require_built_backend(sim: Any, caller: str) -> Any:
    if sim._backend is None:
        raise RuntimeError("Backend is not initialized")
    if not sim._scene_manager.is_open() or not sim._scene_manager.is_built():
        raise RuntimeError(f"Scene must be built before {caller}")
    return sim._scene_manager.get_scene()


def save_checkpoint_impl(sim: Any, path: Union[str, os.PathLike]) -> None:
    scene = _require_built_backend(sim, "save_checkpoint")
    sim._backend.save_checkpoint(scene, path)


def load_checkpoint_impl(
    sim: Any, path: Union[str, os.PathLike], *, sync_step_count: bool = True
) -> None:
    scene = _require_built_backend(sim, "load_checkpoint")
    restored_step = sim._backend.load_checkpoint(scene, path)
    sim.sync_entities_from_scene()
    if sync_step_count and scene is not None:
        step_index = (
            restored_step if restored_step is not None else getattr(scene, "t", None)
        )
        if step_index is not None:
            sim._step_count = int(step_index)


def get_backend_state_impl(sim: Any) -> Any:
    scene = _require_built_backend(sim, "get_backend_state")
    physics = sim._backend.get_backend_state(scene)
    control = sim._backend.capture_control_snapshot(scene, sim._entity_manager)
    return pack_backend_snapshot(
        physics,
        control=control,
        step_index=sim._step_count,
    )


def reset_backend_state_impl(
    sim: Any,
    state: Any = None,
    *,
    envs_idx: Any = None,
    sync_step_count: bool = True,
    run_reset_callbacks: bool = False,
) -> None:
    scene = _require_built_backend(sim, "reset_backend_state")
    physics, control, captured_step = unpack_backend_snapshot(state)
    sim._backend.reset_backend_state(scene, physics, envs_idx=envs_idx)
    sim._backend.restore_control_snapshot(scene, sim._entity_manager, control)
    sim.sync_entities_from_scene()
    if sync_step_count:
        if captured_step is not None:
            sim._step_count = int(captured_step)
        elif envs_idx is None:
            sim._step_count = 0
    if run_reset_callbacks:
        for cb in sim._reset_callbacks:
            try:
                cb()
            except Exception as exc:
                logger.warning("reset_backend_state: reset callback failed: %s", exc)
