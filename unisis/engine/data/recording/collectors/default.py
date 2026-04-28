"""
Default observation collector used by recorder integrations.
"""

from __future__ import annotations

from typing import Any, Dict, Optional


class DefaultObservationCollector:
    """Collect state and optional camera frames from a Unisis instance."""

    def __init__(
        self,
        sim: Any,
        camera_handles: Optional[Dict[str, str]] = None,
        include_entity_states: bool = True,
        include_flat_state: bool = True,
    ):
        self.sim = sim
        self.camera_handles = dict(camera_handles or {})
        self.include_entity_states = include_entity_states
        self.include_flat_state = include_flat_state

    @staticmethod
    def _build_observation_state(obs: Dict[str, Any]) -> list[float]:
        out: list[float] = []
        keys = sorted(k for k in obs if k.startswith("entity_"))
        for key in keys:
            value = obs[key]
            if not isinstance(value, dict):
                continue
            for field in ("position", "rotation", "velocity"):
                field_value = value.get(field)
                if field_value is None:
                    continue
                if hasattr(field_value, "tolist"):
                    out.extend(field_value.tolist())
                elif isinstance(field_value, (list, tuple)):
                    out.extend(float(item) for item in field_value)
                else:
                    out.append(float(field_value))
        return out

    def collect(self) -> Dict[str, Any]:
        obs: Dict[str, Any] = {}
        if self.include_entity_states:
            entities = self.sim.get_entity_manager().get_all_entities()
            for entity in entities:
                entity.update_from_backend()
                obs[f"entity_{entity.id}"] = {
                    "position": entity.position,
                    "rotation": entity.rotation,
                    "velocity": entity.velocity,
                }

        obs.setdefault("observation", {})
        if self.include_flat_state:
            obs["observation"]["state"] = self._build_observation_state(obs)

        if self.camera_handles:
            obs["observation"].setdefault("images", {})
            for image_key, handle_id in self.camera_handles.items():
                sensor_output = self.sim.get_sensor_output(handle_id)
                if "rgb" in sensor_output:
                    obs["observation"]["images"][image_key] = sensor_output["rgb"]

        return obs

    def get_video_keys(self) -> list[str]:
        return list(self.camera_handles.keys())
