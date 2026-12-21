from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np

from ..engines.grasp.geometry import make_transform, quat_to_rotmat_wxyz, to_numpy
from ..engines.placement.geometry import transform_from_mjcf_attrs
from ..engines.placement.site_engine import _load_mjcf_sites
from .bddl import LiberoBddlProblem, LiberoRegion

logger = logging.getLogger(__name__)

# Cache of (file_path → object-body local offset), populated on first use per file.
_OBJECT_BODY_OFFSET_CACHE: dict[str, np.ndarray] = {}

STUDY_WORKSPACE_OFFSET = np.array([-0.2, 0.0], dtype=np.float64)


@dataclass(frozen=True, slots=True)
class LiberoDebugRegion:
    relation: str
    target_name: str
    center: np.ndarray
    rotmat: np.ndarray
    half_size: np.ndarray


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
        # TODO(libero-goal-checker): Match LIBERO ObjectState.check_contain, which
        # delegates to CompositeObject.in_box(body_pos, other_body_pos). Official
        # LIBERO benchmark In goals use region sites (LiberoRegionState.check_contain),
        # not object containers, so this path is unused today.
        raise NotImplementedError(
            f"LiberoObjectState.check_contain is not implemented for container "
            f"{self.name!r}. LIBERO benchmark In goals target regions such as "
            f"basket_1_contain_region, not movable object instances."
        )

    def contain_debug_region(self) -> LiberoDebugRegion | None:
        # See check_contain TODO: object-container In is not supported yet.
        return None

    def check_ontop(self, other: "LiberoObjectState") -> bool:
        this_pos = self.semantic_position()
        other_pos = other.semantic_position()
        if this_pos[2] > other_pos[2]:
            return False
        if np.linalg.norm(this_pos[:2] - other_pos[:2]) >= 0.03:
            return False
        return self.check_contact(other)

    def ontop_debug_region(self) -> LiberoDebugRegion:
        pos = self.semantic_position()
        return LiberoDebugRegion(
            relation="on",
            target_name=self.name,
            center=pos + np.array([0.0, 0.0, 0.05], dtype=np.float64),
            rotmat=np.eye(3, dtype=np.float64),
            half_size=np.array([0.03, 0.03, 0.05], dtype=np.float64),
        )

    def get_joint_state(self, joint_name: str | None = None) -> list[float]:
        entity = self.entity
        if joint_name is not None:
            joint_names = [joint_name]
        else:
            joint_names = _entity_joint_names(entity)
            if not joint_names and hasattr(entity, "get_joint_names"):
                joint_names = [str(n) for n in entity.get_joint_names() if n is not None]

        if hasattr(entity, "get_joint_indices") and hasattr(entity, "get_dof_positions"):
            try:
                states: list[float] = []
                for name in joint_names:
                    if name is None:
                        continue
                    indices = entity.get_joint_indices([str(name)])
                    if not indices:
                        raise ValueError(
                            f"Joint {name!r} on {self.name!r} was not found."
                        )
                    dof_arr = to_numpy(entity.get_dof_positions([indices[0]])).reshape(-1)
                    if dof_arr.size == 0:
                        raise ValueError(
                            f"Joint {name!r} on {self.name!r} returned empty DOF values."
                        )
                    states.append(float(dof_arr[0]))
                return states
            except NotImplementedError:
                pass

        backend_entity = getattr(entity, "_backend_entity", None)
        if (
            backend_entity is not None
            and hasattr(backend_entity, "get_joint")
            and hasattr(backend_entity, "get_dofs_position")
        ):
            states = []
            for name in joint_names:
                if name is None:
                    continue
                joint = backend_entity.get_joint(str(name))
                if joint is None or isinstance(joint, dict):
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
                dof_arr = to_numpy(dof_values).reshape(-1)
                if dof_arr.size == 0:
                    raise ValueError(
                        f"Joint {name!r} on {self.name!r} returned empty DOF values."
                    )
                value = float(dof_arr[0])
                states.append(float(np.asarray(value).reshape(-1)[0]))
            return states

        if hasattr(entity, "get_joint_state_value"):
            states = []
            for name in joint_names:
                if name is None:
                    continue
                state = entity.get_joint_state_value(str(name))
                angle = state.get("angle") if isinstance(state, dict) else None
                if angle is None:
                    raise ValueError(
                        f"Joint {name!r} on {self.name!r} returned empty angle."
                    )
                states.append(float(to_numpy(angle).reshape(-1)[0]))
            return states

        raise ValueError(
            f"Entity {self.name!r} does not expose joint/DOF query APIs."
        )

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
        entity = self.entity
        offset = _mjcf_object_body_offset(entity)
        if np.any(offset != 0.0):
            rot = quat_to_rotmat_wxyz(_entity_quat(entity))
            return _entity_pos(entity) + rot @ offset
        return _entity_pos(entity)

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

    def contain_debug_region(self) -> LiberoDebugRegion:
        pos, rotmat, size = self._region_pose_size()
        total_size = np.abs(rotmat @ size)
        lower = pos - total_size
        upper = pos + total_size
        lower[2] -= 0.01
        return _debug_region_from_bounds(
            relation="in",
            target_name=self.name,
            lower=lower,
            upper=upper,
        )

    def check_ontop(self, other: LiberoObjectState) -> bool:
        pos, rotmat, size = self._region_pose_size()
        other_pos = other.semantic_position()
        delta = rotmat.T @ (other_pos - pos)
        half = np.abs(np.asarray(size, dtype=np.float64).reshape(3))
        in_xy = bool(np.all(np.abs(delta[:2]) < half[:2] + 0.02))
        aabb = other.world_aabb()
        if aabb is not None:
            z_pos = other_pos.copy()
            z_pos[2] = float(aabb[0][2])
            delta_z = float((rotmat.T @ (z_pos - pos))[2])
            above = float(half[2] - 0.005) < delta_z < float(half[2] + 0.045)
        else:
            above = float(half[2] - 0.005) < float(delta[2]) < float(half[2] + 0.10)
        if not (above and in_xy):
            return False
        if _get_entity(self.env, self.parent_name) is None:
            return True
        parent = LiberoObjectState(self.env, self.parent_name, self.problem)
        return parent.check_contact(other)

    def ontop_debug_region(self) -> LiberoDebugRegion:
        pos, rotmat, size = self._region_pose_size()
        half = np.abs(np.asarray(size, dtype=np.float64).reshape(3))
        lower_z = float(half[2] - 0.005)
        upper_z = float(half[2] + 0.045)
        local_center = np.array(
            [0.0, 0.0, 0.5 * (lower_z + upper_z)],
            dtype=np.float64,
        )
        return LiberoDebugRegion(
            relation="on",
            target_name=self.name,
            center=pos + rotmat @ local_center,
            rotmat=rotmat,
            half_size=np.array(
                [half[0] + 0.02, half[1] + 0.02, 0.5 * (upper_z - lower_z)],
                dtype=np.float64,
            ),
        )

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
                0.007,
            ],
            dtype=np.float64,
        )
        return center, np.eye(3, dtype=np.float64), size

    def _semantic_region_pose_size(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        parent = LiberoObjectState(self.env, self.parent_name, self.problem)
        site_region = self._site_region_pose_size(parent)
        if site_region is None:
            raise NotImplementedError(
                f"No MJCF site found for region {self.region.name!r} on {self.parent_name!r}."
            )
        return site_region

    def _site_region_pose_size(
        self,
        parent: LiberoObjectState,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        site = _load_mjcf_sites(parent.entity).get(self.region.name)
        if site is None:
            return None

        half_size = site["half_size"]
        if half_size is None:
            half_size = np.array([0.01, 0.01, 0.01], dtype=np.float64)
        half_size = np.asarray(half_size, dtype=np.float64).reshape(3)

        link_name = site.get("link_name")
        link_local_tf = site.get("link_local_transform")
        if not link_name or link_local_tf is None:
            raise ValueError(
                f"Region {self.region.name!r} on {self.parent_name!r} has no "
                "owning link in the MJCF site metadata."
            )

        pose_getter = getattr(parent.entity, "get_link_pose", None)
        if callable(pose_getter):
            # Backend wrappers restore authored frames (e.g. Genesis free-body
            # inertia alignment); raw solver link origins are not asset frames.
            link_pos, link_rot = pose_getter(link_name)
        else:
            link = parent.entity.get_link(link_name)
            if link is None:
                raise KeyError(
                    f"Link {link_name!r} for LIBERO region {self.region.name!r} "
                    f"was not found on {self.parent_name!r}; cannot evaluate site "
                    "position consistently with LIBERO."
                )
            if isinstance(link, dict):
                link_pos, link_rot = link.get("position"), link.get("rotation")
            else:
                link_pos, link_rot = link.get_pos(), link.get_quat()
            if link_pos is None or link_rot is None:
                raise ValueError(f"Link {link_name!r} does not expose position/rotation")
        link_pos = to_numpy(link_pos).reshape(-1)[:3].astype(np.float64)
        link_rot = to_numpy(link_rot).reshape(-1)[:4].astype(np.float64)

        link_tf = make_transform(link_pos, link_rot)
        site_tf = link_tf @ link_local_tf
        return (
            site_tf[:3, 3].astype(np.float64),
            site_tf[:3, :3].astype(np.float64),
            half_size,
        )


def make_object_state(
    env: Any,
    name: str,
    problem: LiberoBddlProblem,
) -> LiberoObjectState | LiberoRegionState:
    region = problem.region(name)
    if region is not None:
        return LiberoRegionState(env, name, problem, region)
    return LiberoObjectState(env, name, problem)


def _debug_region_from_bounds(
    *,
    relation: str,
    target_name: str,
    lower: np.ndarray,
    upper: np.ndarray,
) -> LiberoDebugRegion:
    lower = np.asarray(lower, dtype=np.float64).reshape(3)
    upper = np.asarray(upper, dtype=np.float64).reshape(3)
    return LiberoDebugRegion(
        relation=relation,
        target_name=target_name,
        center=0.5 * (lower + upper),
        rotmat=np.eye(3, dtype=np.float64),
        half_size=0.5 * (upper - lower),
    )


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


def _articulation_predicate_threshold(object_type: str, predicate: str) -> str:
    if object_type == "microwave":
        if predicate == "open":
            return "qpos < -1.3"
        if predicate == "close":
            return "qpos > -0.005"
    if object_type == "short_cabinet":
        if predicate == "open":
            return "qpos > 0.10"
        if predicate == "close":
            return "qpos < 0.0"
    if object_type == "short_fridge":
        if predicate == "open":
            return "qpos > 2.0"
        if predicate == "close":
            return "qpos < 0.0"
    if object_type in {"wooden_cabinet", "white_cabinet"}:
        if predicate == "open":
            return "qpos < -0.14"
        if predicate == "close":
            return "qpos > 0.0"
    raise NotImplementedError(
        f"LIBERO {predicate} predicate threshold is not implemented for object type "
        f"{object_type!r}."
    )


def iter_articulation_predicate_debug(
    state: LiberoObjectState | LiberoRegionState,
    predicate: str,
) -> list[tuple[str, str | None, str, float, str, bool]]:
    if isinstance(state, LiberoRegionState):
        parent, joint_name = state._articulation_target()
        object_name = parent.name
        joint_names = [joint_name] if joint_name is not None else []
    else:
        parent = state
        object_name = state.name
        joint_names = _entity_joint_names(state.entity)

    object_type = parent.object_type
    threshold = _articulation_predicate_threshold(object_type, predicate)
    entries: list[tuple[str, str | None, str, float, str, bool]] = []
    for joint_name in joint_names:
        if joint_name is None:
            continue
        for qpos in parent.get_joint_state(joint_name):
            joint_ok = _articulation_predicate(object_type, predicate, qpos)
            entries.append(
                (object_name, joint_name, object_type, qpos, threshold, joint_ok)
            )
    return entries


def iter_open_predicate_debug(
    state: LiberoObjectState | LiberoRegionState,
) -> list[tuple[str, str | None, str, float, str, bool]]:
    return iter_articulation_predicate_debug(state, "open")


def iter_close_predicate_debug(
    state: LiberoObjectState | LiberoRegionState,
) -> list[tuple[str, str | None, str, float, str, bool]]:
    return iter_articulation_predicate_debug(state, "close")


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
        except (AttributeError, IndexError, OSError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug("Libero mesh bounds lookup skipped: %s", exc)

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


def _mjcf_object_body_offset(entity: Any) -> np.ndarray:
    """Return the local-frame offset of the 'object' body from entity root (zero vector if absent).

    Many LIBERO MJCFs have an anonymous outer body (holds the freejoint) with a named child
    body 'object' at a fixed pos offset — e.g. akita_black_bowl has pos="0 -0.1 0".
    Genesis's get_pos() returns the outer freejoint body position, which is offset from the
    actual geometry center.  This function reads the offset once per MJCF file and caches it.
    """
    config = getattr(entity, "config", {}) or {}
    file_path = config.get("file")
    if not isinstance(file_path, str):
        return np.zeros(3, dtype=np.float64)
    if file_path in _OBJECT_BODY_OFFSET_CACHE:
        return _OBJECT_BODY_OFFSET_CACHE[file_path]
    offset = np.zeros(3, dtype=np.float64)
    try:
        p = Path(file_path).expanduser()
        if p.exists():
            xmlroot = ET.parse(p).getroot()
            compiler = xmlroot.find("compiler")
            angle = "degree"
            if compiler is not None:
                angle = str(compiler.attrib.get("angle", "degree")).lower()
            worldbody = xmlroot.find("worldbody")
            if worldbody is not None:
                tf = _find_body_transform(
                    worldbody, "object", np.eye(4, dtype=np.float64), angle
                )
                if tf is not None:
                    offset = tf[:3, 3].copy()
    except (AttributeError, ET.ParseError, OSError, RuntimeError, TypeError, ValueError) as exc:
        logger.debug("Libero MJCF object body offset lookup skipped: %s", exc)
    _OBJECT_BODY_OFFSET_CACHE[file_path] = offset
    return offset


def _find_body_transform(
    parent: Any,
    name: str,
    parent_tf: np.ndarray,
    compiler_angle: str,
) -> np.ndarray | None:
    """Walk the MJCF body tree and return the accumulated 4×4 transform of the named body."""
    for child in parent:
        if child.tag != "body":
            continue
        body_tf = parent_tf @ transform_from_mjcf_attrs(
            child.attrib, compiler_angle=compiler_angle
        )
        if child.get("name") == name:
            return body_tf
        result = _find_body_transform(child, name, body_tf, compiler_angle)
        if result is not None:
            return result
    return None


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
