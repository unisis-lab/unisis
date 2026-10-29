"""Read structured simulation state for a robot decision request."""

from __future__ import annotations

from typing import Any

import numpy as np

from examples.teleop.agentic.ai.contracts import ObjectObservation, SceneObservation


def _vector(values: Any, length: int) -> tuple[float, ...]:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if array.shape != (length,) or not np.all(np.isfinite(array)):
        raise ValueError(f"Expected {length} finite pose values, got {array!r}")
    return tuple(float(value) for value in array)


class SceneObserver:
    """Collect current world poses without coupling the decision API to Genesis."""

    def __init__(self, env: Any, adapter: Any) -> None:
        self.env = env
        self.adapter = adapter

    def _gripper_opening(self) -> float | None:
        fingers = getattr(self.adapter, "fingers_dof", None)
        if fingers is None or len(fingers) == 0:
            return None
        qpos = np.asarray(self.adapter.get_current_qpos(), dtype=np.float64).reshape(-1)
        indices = [int(index) for index in fingers]
        if not indices or max(indices) >= qpos.size:
            return None
        opening = float(np.sum(qpos[indices]))
        return opening if np.isfinite(opening) else None

    def collect(self) -> SceneObservation:
        ee_pos, ee_quat = self.adapter.get_ee_pose()
        tcp_pos = self.adapter.hand_pose_to_grasp_center(ee_pos, ee_quat)
        robots = {id(robot) for robot in self.env.robots_by_name.values()}
        # Pick one label per entity before reading any poses. `entities_by_name` can hold the same
        # entity under several keys (its YAML 'name' and its 'id'), and a semantic label is what
        # lets a model connect `task` to an object: a bare numeric Genesis id is noise to it. A
        # non-numeric key always wins over a numeric one, whatever the registration order was.
        labels: dict[int, str] = {}
        for name, entity in self.env.entities_by_name.items():
            identity = id(entity)
            if identity in robots or entity.type == "plane":
                continue
            label = str(name).strip() or f"entity_{entity.id}"
            known = labels.get(identity)
            if known is None or (known.isdigit() and not label.isdigit()):
                labels[identity] = label
        seen: set[int] = set()
        objects: list[ObjectObservation] = []
        for entity in self.env.entities_by_name.values():
            identity = id(entity)
            if identity not in labels or identity in seen:
                continue
            seen.add(identity)
            objects.append(
                ObjectObservation(
                    name=labels[identity],
                    kind=str(entity.type),
                    position=_vector(entity.get_pos(), 3),
                    orientation=_vector(entity.get_quat(), 4),
                )
            )
        objects.sort(key=lambda item: item.name)
        return SceneObservation(
            end_effector_position=_vector(ee_pos, 3),
            end_effector_orientation=_vector(ee_quat, 4),
            tcp_position=_vector(tcp_pos, 3),
            gripper_opening_m=self._gripper_opening(),
            objects=tuple(objects),
        )
