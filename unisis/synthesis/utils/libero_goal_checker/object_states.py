from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..engines.grasp.geometry import make_transform, quat_to_rotmat_wxyz, to_numpy
from ..engines.placement.site_engine import _load_mjcf_sites
from .bddl import LiberoBddlProblem, LiberoRegion

STATIC_REGION_OFFSETS = {
    "top_side": np.array([0.0, 0.0, 0.22], dtype=np.float64),
    "top_region": np.array([0.0, 0.0, 0.18], dtype=np.float64),
    "middle_region": np.array([0.0, 0.0, 0.10], dtype=np.float64),
    "bottom_region": np.array([0.0, 0.0, 0.04], dtype=np.float64),
}

STUDY_WORKSPACE_OFFSET = np.array([-0.2, 0.0], dtype=np.float64)


@dataclass(slots=True)
class LiberoObjectState:
    env: Any
    name: str
    problem: LiberoBddlProblem

    @property
    def object_state_type(self) -> str:
        return "object"

    def get_geom_state(self) -> dict[str, np.ndarray]:
        entity = self.entity
        return {
            "pos": _entity_pos(entity),
            "quat": _entity_quat(entity),
        }

    @property
    def entity(self) -> Any:
        return _require_entity(self.env, self.name)

    def check_contact(self, other: "LiberoObjectState | LiberoRegionState") -> bool:
        if isinstance(other, LiberoRegionState):
            return other.check_contact(self)
        try:
            contacts = self.entity.get_contacts_with(other.entity)
        except Exception:
            contacts = None
        if contacts is None:
            return False
        if isinstance(contacts, dict):
            valid_mask = contacts.get("valid_mask")
            if valid_mask is not None:
                return bool(np.any(to_numpy(valid_mask)))
            geom_a = contacts.get("geom_a")
            if geom_a is not None:
                try:
                    return len(geom_a) > 0
                except TypeError:
                    return bool(geom_a)
            return False
        try:
            return len(contacts) > 0
        except TypeError:
            return bool(contacts)

    def check_contain(self, other: "LiberoObjectState") -> bool:
        bounds = self.world_aabb()
        if bounds is None:
            return False
        lower, upper = bounds
        pos = other.semantic_position()
        lower = lower.copy()
        lower[2] -= 0.01
        return bool(np.all(pos > lower) and np.all(pos < upper))

    def check_ontop(self, other: "LiberoObjectState") -> bool:
        this_pos = self.semantic_position()
        other_pos = other.semantic_position()
        if this_pos[2] > other_pos[2]:
            return False
        if np.linalg.norm(this_pos[:2] - other_pos[:2]) >= 0.03:
            return False
        if self.check_contact(other):
            return True

        this_bounds = self.world_aabb()
        other_bounds = other.world_aabb()
        if this_bounds is None or other_bounds is None:
            return False
        _, this_upper = this_bounds
        other_lower, _ = other_bounds
        return bool(abs(float(other_lower[2] - this_upper[2])) <= 0.02)

    def get_joint_state(self, joint_name: str | None = None) -> list[float]:
        entity = self.entity
        joint_names = (
            [joint_name] if joint_name is not None else _entity_joint_names(entity)
        )
        backend_entity = getattr(entity, "_backend_entity", None)
        if backend_entity is None:
            raise ValueError(
                f"Entity {self.name!r} has no Genesis backend entity bound."
            )
        if not hasattr(backend_entity, "get_joint") or not hasattr(
            backend_entity, "get_dofs_position"
        ):
            raise ValueError(
                f"Entity {self.name!r} backend does not expose Genesis joint/DOF APIs."
            )
        states: list[float] = []
        for name in joint_names:
            if name is None:
                continue
            joint = backend_entity.get_joint(str(name))
            if joint is None:
                raise ValueError(
                    f"Joint {name!r} on {self.name!r} was not found on Genesis backend."
                )
            dofs_idx_local = getattr(joint, "dofs_idx_local", None)
            if not dofs_idx_local:
                raise ValueError(
                    f"Joint {name!r} on {self.name!r} has no Genesis dofs_idx_local."
                )
            dof_index = int(dofs_idx_local[0])
            dof_values = backend_entity.get_dofs_position([dof_index])
            dof_arr = np.asarray(dof_values).reshape(-1)
            if dof_arr.size == 0:
                raise ValueError(
                    f"Joint {name!r} on {self.name!r} returned empty DOF values."
                )
            value = float(dof_arr[0])
            states.append(float(np.asarray(value).reshape(-1)[0]))
        return states

    def is_open(self, joint_name: str | None = None) -> bool:
        return any(
            _articulation_predicate(self.object_type, "open", qpos)
            for qpos in self.get_joint_state(joint_name)
        )

    def is_close(self, joint_name: str | None = None) -> bool:
        values = self.get_joint_state(joint_name)
        return all(
            _articulation_predicate(self.object_type, "close", qpos) for qpos in values
        )

    def turn_on(self, joint_name: str | None = None) -> bool:
        return any(
            _articulation_predicate(self.object_type, "turnon", qpos)
            for qpos in self.get_joint_state(joint_name)
        )

    def turn_off(self, joint_name: str | None = None) -> bool:
        values = self.get_joint_state(joint_name)
        return all(
            _articulation_predicate(self.object_type, "turnoff", qpos)
            for qpos in values
        )

    @property
    def object_type(self) -> str:
        return object_type_for_name(self.problem, self.name)

    def semantic_position(self) -> np.ndarray:
        return _entity_pos(self.entity)

    def world_aabb(self) -> tuple[np.ndarray, np.ndarray] | None:
        return _world_aabb(self.entity)


@dataclass(slots=True)
class LiberoRegionState:
    env: Any
    name: str
    problem: LiberoBddlProblem
    region: LiberoRegion

    @property
    def object_state_type(self) -> str:
        return "site"

    @property
    def parent_name(self) -> str:
        return self.region.target

    def get_geom_state(self) -> dict[str, np.ndarray]:
        pos, rotmat, size = self._region_pose_size()
        return {
            "pos": pos,
            "quat": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            "rotmat": rotmat,
            "size": size,
        }

    def check_contact(self, other: LiberoObjectState) -> bool:
        return True

    def check_contain(self, other: LiberoObjectState) -> bool:
        pos, rotmat, size = self._region_pose_size()
        other_pos = other.semantic_position()
        total_size = np.abs(rotmat @ size)
        lower = pos - total_size
        upper = pos + total_size
        lower[2] -= 0.01
        return bool(np.all(other_pos > lower) and np.all(other_pos < upper))

    def check_ontop(self, other: LiberoObjectState) -> bool:
        pos, rotmat, size = self._region_pose_size()
        other_pos = other.semantic_position()
        delta = rotmat @ (other_pos - pos)
        above = size[2] - 0.005 < delta[2] < size[2] + 0.10
        in_xy = bool(np.all(np.abs(delta[:2]) < size[:2]))
        return bool(above and in_xy and self._parent_contact_or_overlap(other))

    def is_open(self) -> bool:
        parent, joint_name = self._articulation_target()
        return parent.is_open(joint_name)

    def is_close(self) -> bool:
        parent, joint_name = self._articulation_target()
        return parent.is_close(joint_name)

    def turn_on(self) -> bool:
        parent, joint_name = self._articulation_target()
        return parent.turn_on(joint_name)

    def turn_off(self) -> bool:
        parent, joint_name = self._articulation_target()
        return parent.turn_off(joint_name)

    def _articulation_target(self) -> tuple[LiberoObjectState, str | None]:
        parent = LiberoObjectState(self.env, self.parent_name, self.problem)
        return parent, resolve_joint_name(
            parent.entity, parent.object_type, self.region.name
        )

    def _region_pose_size(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.region.ranges is not None:
            return self._range_region_pose_size()
        return self._semantic_region_pose_size()

    def _range_region_pose_size(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x1, y1, x2, y2 = self.region.ranges or (0.0, 0.0, 0.0, 0.0)
        offset = _workspace_offset(self.problem)
        xs = np.array([x1, x2], dtype=np.float64) + offset[0]
        ys = -(np.array([y1, y2], dtype=np.float64) + offset[1])
        z = _support_surface_z(self.env, self.parent_name)
        center = np.array(
            [
                float(np.mean(xs)),
                float(np.mean(ys)),
                z,
            ],
            dtype=np.float64,
        )
        size = np.array(
            [
                max(0.01, float(np.ptp(xs)) * 0.5),
                max(0.01, float(np.ptp(ys)) * 0.5),
                0.015,
            ],
            dtype=np.float64,
        )
        return center, np.eye(3, dtype=np.float64), size

    def _semantic_region_pose_size(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        parent = LiberoObjectState(self.env, self.parent_name, self.problem)
        site_region = self._site_region_pose_size(parent)
        if site_region is not None:
            return site_region

        parent_pos = parent.semantic_position()
        parent_quat = _entity_quat(parent.entity)
        parent_rot = quat_to_rotmat_wxyz(parent_quat)
        parent_bounds = parent.world_aabb()
        if parent_bounds is None:
            half_xy = np.array([0.06, 0.06], dtype=np.float64)
            min_z = parent_pos[2] - 0.03
            max_z = parent_pos[2] + 0.03
        else:
            lower, upper = parent_bounds
            half_xy = np.maximum(0.01, 0.5 * (upper[:2] - lower[:2]))
            min_z = float(lower[2])
            max_z = float(upper[2])

        region_name = self.region.name
        if region_name in STATIC_REGION_OFFSETS:
            center = parent_pos + parent_rot @ STATIC_REGION_OFFSETS[region_name]
            size = np.array([half_xy[0], half_xy[1], 0.04], dtype=np.float64)
            return center, parent_rot, size

        if region_name == "cook_region":
            center = np.array(
                [parent_pos[0], parent_pos[1], max_z + 0.01], dtype=np.float64
            )
            size = np.array([half_xy[0], half_xy[1], 0.03], dtype=np.float64)
            return center, parent_rot, size

        if region_name == "heating_region" or region_name.endswith("contain_region"):
            center = np.array(
                [parent_pos[0], parent_pos[1], 0.5 * (min_z + max_z)],
                dtype=np.float64,
            )
            size = np.array([half_xy[0], half_xy[1], max(0.03, 0.5 * (max_z - min_z))])
            return center, parent_rot, size

        if region_name in {"left_region", "right_region"}:
            side = -0.5 if region_name == "left_region" else 0.5
            center = parent_pos + parent_rot @ np.array([side * half_xy[0], 0.0, 0.0])
            size = np.array([half_xy[0] * 0.5, half_xy[1], 0.04])
            return center, parent_rot, size

        raise NotImplementedError(f"Unsupported LIBERO semantic region {self.name!r}.")

    def _site_region_pose_size(
        self,
        parent: LiberoObjectState,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        site = _load_mjcf_sites(parent.entity).get(self.region.name)
        if site is None:
            return None

        parent_tf = make_transform(
            _entity_pos(parent.entity),
            _entity_quat(parent.entity),
        )
        site_tf = parent_tf @ site["transform"]
        half_size = site["half_size"]
        if half_size is None:
            half_size = np.array([0.01, 0.01, 0.01], dtype=np.float64)
        return (
            site_tf[:3, 3].astype(np.float64),
            site_tf[:3, :3].astype(np.float64),
            np.asarray(half_size, dtype=np.float64).reshape(3),
        )

    def _parent_contact_or_overlap(self, other: LiberoObjectState) -> bool:
        if _get_entity(self.env, self.parent_name) is None:
            return True
        parent = LiberoObjectState(self.env, self.parent_name, self.problem)
        return parent.check_contact(other) or _aabb_vertical_overlap(parent, other)


def make_object_state(
    env: Any,
    name: str,
    problem: LiberoBddlProblem,
) -> LiberoObjectState | LiberoRegionState:
    region = problem.region(name)
    if region is not None:
        return LiberoRegionState(env, name, problem, region)
    return LiberoObjectState(env, name, problem)


def object_type_for_name(problem: LiberoBddlProblem, name: str) -> str:
    object_type = problem.object_types.get(name)
    if object_type:
        return object_type
    base = name
    if "_" in base:
        stem, suffix = base.rsplit("_", 1)
        if suffix.isdigit():
            base = stem
    return base


def resolve_joint_name(
    entity: Any, object_type: str, region_name: str | None = None
) -> str | None:
    candidates: list[str] = []
    if object_type in {"wooden_cabinet", "white_cabinet"}:
        if region_name == "top_region":
            candidates.extend(["top_level", "top_region"])
        elif region_name == "middle_region":
            candidates.extend(["middle_level", "middle_region"])
        elif region_name == "bottom_region":
            candidates.extend(["bottom_level", "bottom_region"])
    elif object_type == "short_cabinet":
        if region_name == "top_region":
            candidates.extend(["top_region", "top_level"])
        elif region_name == "middle_region":
            candidates.extend(["middle_level", "middle_region"])
        elif region_name == "bottom_region":
            candidates.extend(["bottom_region", "bottom_level"])
    elif object_type == "flat_stove":
        candidates.append("button")
    elif object_type == "microwave":
        candidates.append("microjoint")

    joint_names = _entity_joint_names(entity)
    for candidate in candidates:
        if candidate in joint_names:
            return candidate
    if candidates:
        raise KeyError(
            f"None of joint candidates {candidates!r} exist on entity "
            f"{getattr(entity, 'id', entity)!r}; available joints: {joint_names!r}"
        )
    if len(joint_names) == 1:
        return joint_names[0]
    return None


def _articulation_predicate(object_type: str, predicate: str, qpos: float) -> bool:
    if object_type == "microwave":
        if predicate == "open":
            return qpos < -1.3
        if predicate == "close":
            return qpos > -0.005
    if object_type in {"short_cabinet"}:
        if predicate == "open":
            return qpos > 0.10
        if predicate == "close":
            return qpos < 0.0
    if object_type == "short_fridge":
        if predicate == "open":
            return qpos > 2.0
        if predicate == "close":
            return qpos < 0.0
    if object_type in {"wooden_cabinet", "white_cabinet"}:
        if predicate == "open":
            return qpos < -0.14
        if predicate == "close":
            return qpos > 0.0
    if object_type == "flat_stove":
        if predicate == "turnon":
            return qpos >= 0.5
        if predicate == "turnoff":
            return qpos < 0.0
    raise NotImplementedError(
        f"LIBERO articulation predicate {predicate!r} is not implemented "
        f"for object type {object_type!r}."
    )


def _world_aabb(entity: Any) -> tuple[np.ndarray, np.ndarray] | None:
    if hasattr(entity, "get_trimesh"):
        try:
            mesh = entity.get_trimesh(prefer_visual=False)
            mesh = mesh.copy()
            mesh.apply_transform(
                make_transform(_entity_pos(entity), _entity_quat(entity))
            )
            bounds = to_numpy(mesh.bounds)
            if bounds.shape == (2, 3):
                return bounds[0].astype(np.float64), bounds[1].astype(np.float64)
        except Exception:
            pass

    try:
        pos = _entity_pos(entity)
    except Exception:
        return None
    config = getattr(entity, "config", {}) or {}
    entity_type = str(getattr(entity, "type", "")).lower()
    if entity_type == "box" and config.get("size") is not None:
        extents = to_numpy(config["size"]).reshape(-1)[:3].astype(np.float64)
    elif entity_type == "sphere":
        radius = float(config.get("radius", 0.0))
        extents = np.array([2.0 * radius, 2.0 * radius, 2.0 * radius])
    elif entity_type == "cylinder":
        radius = float(config.get("radius", 0.0))
        height = float(config.get("height", 0.0))
        extents = np.array([2.0 * radius, 2.0 * radius, height])
    else:
        return None
    if extents.shape != (3,) or np.any(extents <= 0.0):
        return None
    half = 0.5 * extents
    return pos - half, pos + half


def _entity_pos(entity: Any) -> np.ndarray:
    return to_numpy(entity.get_pos()).reshape(-1)[:3].astype(np.float64)


def _entity_quat(entity: Any) -> np.ndarray:
    return to_numpy(entity.get_quat()).reshape(-1)[:4].astype(np.float64)


def _entity_joint_names(entity: Any) -> list[str]:
    if not hasattr(entity, "get_joints"):
        return []
    joints = entity.get_joints()
    names: list[str] = []
    for joint in joints:
        if isinstance(joint, dict):
            name = joint.get("name")
        else:
            name = getattr(joint, "name", None)
        if name is not None:
            names.append(str(name))
    return names


def _require_entity(env: Any, name: str) -> Any:
    if hasattr(env, "require_entity"):
        return env.require_entity(name)
    entity = _get_entity(env, name)
    if entity is None:
        raise KeyError(f"Entity {name!r} was not found in env.")
    return entity


def _get_entity(env: Any, name: str) -> Any | None:
    if hasattr(env, "get_entity"):
        return env.get_entity(name)
    entities = getattr(env, "entities_by_name", None)
    if isinstance(entities, dict):
        return entities.get(name)
    return None


def _support_surface_z(env: Any, name: str) -> float:
    if name == "floor":
        return 0.0
    entity = _get_entity(env, name)
    if entity is None:
        return 0.0
    bounds = _world_aabb(entity)
    if bounds is None:
        return float(_entity_pos(entity)[2])
    return float(bounds[1][2])


def _workspace_offset(problem: LiberoBddlProblem) -> np.ndarray:
    if problem.problem_name and "Study" in problem.problem_name:
        return STUDY_WORKSPACE_OFFSET
    return np.zeros(2, dtype=np.float64)


def _aabb_vertical_overlap(parent: LiberoObjectState, other: LiberoObjectState) -> bool:
    parent_bounds = parent.world_aabb()
    other_bounds = other.world_aabb()
    if parent_bounds is None or other_bounds is None:
        return False
    parent_lower, parent_upper = parent_bounds
    other_lower, other_upper = other_bounds
    overlap_x = min(parent_upper[0], other_upper[0]) - max(
        parent_lower[0], other_lower[0]
    )
    overlap_y = min(parent_upper[1], other_upper[1]) - max(
        parent_lower[1], other_lower[1]
    )
    vertical_gap = abs(float(other_lower[2] - parent_upper[2]))
    return bool(overlap_x >= -0.01 and overlap_y >= -0.01 and vertical_gap <= 0.05)
