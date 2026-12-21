from __future__ import annotations

import os
from typing import Any

import numpy as np

from ..engines.grasp.geometry import to_numpy

ATTACHED_PLAN_DEBUG_ENV_VAR = "UNISIS_DEBUG_ATTACHED_PLAN"


def attached_plan_debug_enabled() -> bool:
    value = os.getenv(ATTACHED_PLAN_DEBUG_ENV_VAR, "").strip().lower()
    return value in {"1", "true", "yes", "on"}


def _detect_collisions(solver: Any) -> None:
    collider = getattr(solver, "collider", None)
    if collider is not None:
        collider.detection()


def replay_attached_plan_contacts(
    *,
    robot_adapter: Any,
    path: list[np.ndarray],
    attached_entity: Any,
    planning_entity: Any,
) -> None:
    del planning_entity
    robot = robot_adapter.get_backend_robot()
    try:
        from genesis.utils import geom as gu
    except Exception as exc:  # pragma: no cover - debug-only path.
        print(f"[GenesisAdapter.plan_to_pose][debug] cannot import genesis geom utils: {exc}")
        return

    ee_link = robot_adapter.get_ee_link()
    ee_pos = to_numpy(ee_link.get_pos()).reshape(-1)[:3].astype(np.float64)
    ee_quat = to_numpy(ee_link.get_quat()).reshape(-1)[:4].astype(np.float64)

    robot_qpos_snapshot = to_numpy(robot.get_qpos()).reshape(-1).copy()
    attached_pose_snapshot = _snapshot_entity_pose(attached_entity)
    obj_rel_pos, obj_rel_quat = gu.inv_transform_pos_quat_by_trans_quat(
        attached_pose_snapshot[0],
        attached_pose_snapshot[1],
        ee_pos,
        ee_quat,
    )
    hit_records: list[tuple[int, list[str]]] = []
    try:
        for waypoint_index, waypoint in enumerate(path, start=1):
            robot.set_qpos(
                np.asarray(waypoint, dtype=np.float64),
                zero_velocity=False,
            )
            cur_ee_pos = to_numpy(ee_link.get_pos()).reshape(-1)[:3].astype(np.float64)
            cur_ee_quat = to_numpy(ee_link.get_quat()).reshape(-1)[:4].astype(np.float64)
            new_obj_pos, new_obj_quat = gu.transform_pos_quat_by_trans_quat(
                obj_rel_pos,
                obj_rel_quat,
                cur_ee_pos,
                cur_ee_quat,
            )
            attached_entity.set_pos(new_obj_pos, zero_velocity=True)
            attached_entity.set_quat(new_obj_quat, zero_velocity=True)
            _detect_collisions(robot._solver)
            labels = _attached_contact_labels(robot, attached_entity)
            if labels:
                hit_records.append((waypoint_index, labels))
                if len(hit_records) >= 5:
                    break
    finally:
        robot.set_qpos(robot_qpos_snapshot, zero_velocity=False)
        _restore_entity_pose(attached_entity, attached_pose_snapshot)
        _detect_collisions(robot._solver)

    attached_name = _entity_name(attached_entity)
    if hit_records:
        print(
            "[GenesisAdapter.plan_to_pose][debug] attached plan has non-robot "
            f"contacts for {attached_name}:"
        )
        for waypoint_index, labels in hit_records:
            print(
                "[GenesisAdapter.plan_to_pose][debug] "
                f"waypoint={waypoint_index}/{len(path)} contacts={labels}"
            )
    else:
        print(
            "[GenesisAdapter.plan_to_pose][debug] attached plan has no "
            f"non-robot contacts for {attached_name} across {len(path)} waypoints."
        )


def _snapshot_entity_pose(entity: Any) -> tuple[np.ndarray, np.ndarray]:
    pos = to_numpy(entity.get_pos()).reshape(-1).astype(np.float64).copy()
    quat = to_numpy(entity.get_quat()).reshape(-1).astype(np.float64).copy()
    return pos, quat


def _restore_entity_pose(entity: Any, snapshot: tuple[np.ndarray, np.ndarray]) -> None:
    pos, quat = snapshot
    entity.set_pos(pos, zero_velocity=True)
    entity.set_quat(quat, zero_velocity=True)


def _attached_contact_labels(robot: Any, attached_entity: Any) -> list[str]:
    contacts = attached_entity.get_contacts(exclude_self_contact=True)
    if not contacts:
        return []
    valid_mask = contacts.get("valid_mask")
    if valid_mask is not None:
        valid = to_numpy(valid_mask).astype(bool).reshape(-1)
    else:
        valid = np.ones(len(contacts.get("geom_a", [])), dtype=bool)

    geom_a = to_numpy(contacts.get("geom_a", [])).reshape(-1)
    geom_b = to_numpy(contacts.get("geom_b", [])).reshape(-1)
    robot_range = range(int(robot.geom_start), int(robot.geom_end))
    attached_range = range(
        int(attached_entity.geom_start),
        int(attached_entity.geom_end),
    )

    labels: list[str] = []
    for is_valid, a_raw, b_raw in zip(valid, geom_a, geom_b, strict=False):
        if not is_valid:
            continue
        geom_a_idx = int(a_raw)
        geom_b_idx = int(b_raw)
        a_attached = geom_a_idx in attached_range
        b_attached = geom_b_idx in attached_range
        if not (a_attached or b_attached):
            continue
        other_geom = geom_b_idx if a_attached else geom_a_idx
        if other_geom in attached_range or other_geom in robot_range:
            continue
        labels.append(
            f"attached_geom={geom_a_idx if a_attached else geom_b_idx} "
            f"other_geom={other_geom} "
            f"other_entity={_entity_name_for_geom(robot, other_geom)}"
        )
    return labels


def _entity_name_for_geom(robot: Any, geom_idx: int) -> str:
    scene = getattr(robot, "_scene", None)
    entities = getattr(scene, "entities", ()) if scene is not None else ()
    for entity in entities:
        try:
            if int(entity.geom_start) <= geom_idx < int(entity.geom_end):
                return _entity_name(entity)
        except Exception:
            continue
    return "unknown"


def _entity_name(entity: Any) -> str:
    return str(getattr(entity, "name", getattr(entity, "uid", type(entity).__name__)))
