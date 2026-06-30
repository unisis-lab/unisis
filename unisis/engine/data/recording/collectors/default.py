"""
Default observation collector used by recorder integrations.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional


class DefaultObservationCollector:
    """Collect optional proprioception and camera frames from a Unisis instance."""

    def __init__(
        self,
        sim: Any,
        camera_handles: Optional[Dict[str, str]] = None,
        observation_state_provider: Optional[Callable[[], Any]] = None,
    ):
        self.sim = sim
        self.camera_handles = dict(camera_handles or {})
        self.observation_state_provider = observation_state_provider

    def collect(self) -> Dict[str, Any]:
        obs: Dict[str, Any] = {}
        obs.setdefault("observation", {})
        if self.observation_state_provider is not None:
            obs["observation"]["state"] = self.observation_state_provider()

        if self.camera_handles:
            obs["observation"].setdefault("images", {})
            for image_key, handle_id in self.camera_handles.items():
                sensor_output = self.sim.get_sensor_output(handle_id)
                if "rgb" in sensor_output:
                    obs["observation"]["images"][image_key] = sensor_output["rgb"]

        return obs

    def get_video_keys(self) -> list[str]:
        return list(self.camera_handles.keys())
