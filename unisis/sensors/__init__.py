"""
Sensor utilities and layout helpers for Unisis.
"""

from unisis.sensors.tactile import grid_on_plane, hemisphere
from unisis.sensors.tactile_plot import TactileDisplacementPlot, is_matplotlib_available

__all__ = [
    "grid_on_plane",
    "hemisphere",
    "TactileDisplacementPlot",
    "is_matplotlib_available",
]
