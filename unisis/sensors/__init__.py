"""
Sensor utilities and layout helpers for Unisis.
"""

from unisis.sensors.camera import RGBCameraConfig, coerce_rgb_camera_config
from unisis.sensors.tactile import grid_on_plane, hemisphere
from unisis.sensors.tactile_plot import TactileDisplacementPlot, is_matplotlib_available

__all__ = [
    "RGBCameraConfig",
    "coerce_rgb_camera_config",
    "grid_on_plane",
    "hemisphere",
    "TactileDisplacementPlot",
    "is_matplotlib_available",
]
