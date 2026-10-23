"""
Sensor utilities and layout helpers for Unisis.
"""

from unisis.sensors.base import CameraAdapter
from unisis.sensors.camera import RGBCameraConfig, coerce_rgb_camera_config
from unisis.sensors.registry import get_camera_adapter, get_tactile_adapter
from unisis.sensors.tactile import grid_on_plane, hemisphere
from unisis.sensors.tactile_config import TactileSensorConfig, coerce_tactile_sensor_config
from unisis.sensors.tactile_plot import TactileDisplacementPlot, is_matplotlib_available

__all__ = [
    "CameraAdapter",
    "RGBCameraConfig",
    "coerce_rgb_camera_config",
    "TactileSensorConfig",
    "coerce_tactile_sensor_config",
    "get_camera_adapter",
    "get_tactile_adapter",
    "grid_on_plane",
    "hemisphere",
    "TactileDisplacementPlot",
    "is_matplotlib_available",
]
