"""
Live 2D plot of tactile displacement (vector field on a plane). Engine-agnostic: only numpy + matplotlib.
Use with any backend that provides displacement (N, 3) from get_sensor_output(handle_id)["displacement"].
"""

import logging
import sys

import numpy as np

logger = logging.getLogger(__name__)


def _interactive_matplotlib_backends() -> list[str]:
    """Ordered GUI backends to try (TkAgg often missing tkinter on macOS; macosx is native)."""
    if sys.platform == "darwin":
        return ["macosx", "TkAgg", "Qt5Agg", "QtAgg"]
    if sys.platform.startswith("win"):
        return ["TkAgg", "Qt5Agg", "QtAgg"]
    return ["TkAgg", "Qt5Agg", "QtAgg", "macosx"]


# After the first successful window, skip matplotlib.use()/reload so a second figure (e.g. other finger) stays valid.
_tactile_plot_mpl_gui_ready: bool = False


def _orthogonals(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two orthonormal vectors in the plane perpendicular to normal."""
    a = np.asarray(normal, dtype=np.float64).ravel()[:3]
    n_norm = np.linalg.norm(a)
    if n_norm < 1e-10:
        raise ValueError("normal must be non-zero")
    a = a / n_norm
    if np.abs(a[1]) < 0.5:
        b = np.array([-a[0] * a[1], 1.0 - a[1] ** 2, -a[2] * a[1]], dtype=np.float64)
    else:
        b = np.array([-a[0] * a[2], -a[1] * a[2], 1.0 - a[2] ** 2], dtype=np.float64)
    b = b / np.linalg.norm(b)
    c = np.cross(a, b)
    return b, c


def _project_to_plane(normal: np.ndarray, *arrays: np.ndarray) -> tuple:
    """Project 3D arrays onto the 2D plane perpendicular to normal. Returns (xy_per_array, ...)."""
    normal = np.asarray(normal, dtype=np.float64).ravel()[:3]
    normal = normal / np.linalg.norm(normal)
    uv = np.stack(_orthogonals(normal), axis=1)
    return tuple(
        np.asarray(arr, dtype=np.float64).reshape(-1, 3) @ uv for arr in arrays
    )


class TactileDisplacementPlot:
    """
    Live matplotlib window: scatter + quiver of displacement vectors projected onto a 2D plane.
    Only depends on numpy and matplotlib; no physics engine.
    """

    def __init__(
        self,
        positions: np.ndarray,
        normal: tuple[float, float, float],
        *,
        title: str = "Tactile Displacement",
        scale_factor: float = 1.0,
        max_magnitude: float = 1.0e-4,
        marker_size: float = 8.0,
    ):
        """
        Args:
            positions: (N, 3) probe positions in link-local frame.
            normal: (3,) plane normal for 2D projection.
            title: Window title.
            scale_factor: Scale for quiver arrows.
            max_magnitude: Upper bound for colorbar (meters).
            marker_size: Scatter marker area in points squared.
        """
        self._positions = np.asarray(positions, dtype=np.float64)
        if self._positions.ndim == 3:
            self._positions = self._positions.reshape(-1, 3)
        self._normal = np.asarray(normal, dtype=np.float64).ravel()[:3]
        self._normal = self._normal / np.linalg.norm(self._normal)
        self._title = title
        self._scale_factor = scale_factor
        self._max_magnitude = max_magnitude
        self._marker_size = marker_size
        self._fig = None
        self._ax = None
        self._scatter = None
        self._quiver = None

    def _assemble_figure(self, plt) -> None:
        """Create scatter/quiver figure; assigns self._fig/_ax/... or closes partial figure and re-raises."""
        (xy,) = _project_to_plane(self._normal, self._positions)
        x_min, x_max = xy[:, 0].min(), xy[:, 0].max()
        y_min, y_max = xy[:, 1].min(), xy[:, 1].max()
        margin = 0.1 * max(np.ptp(xy[:, 0]), np.ptp(xy[:, 1]), 1e-10)
        fig, ax = plt.subplots()
        try:
            ax.set_xlim(x_min - margin, x_max + margin)
            ax.set_ylim(y_min - margin, y_max + margin)
            ax.set_aspect("equal")
            ax.set_axis_off()
            fig.suptitle(self._title)
            n = len(xy)
            scatter = ax.scatter(
                xy[:, 0],
                xy[:, 1],
                s=self._marker_size,
                c=np.zeros(n),
                cmap="plasma",
                vmin=0,
                vmax=self._max_magnitude,
                zorder=0,
            )
            quiver = ax.quiver(
                xy[:, 0],
                xy[:, 1],
                np.zeros(n),
                np.zeros(n),
                np.zeros(n),
                cmap="plasma",
                clim=(0, self._max_magnitude),
                zorder=1,
                scale_units="xy",
                scale=1,
            )
            fig.colorbar(quiver, ax=ax, label="Magnitude")
            fig.canvas.draw()
            fig.show()
        except Exception:
            plt.close(fig)
            raise
        self._fig = fig
        self._ax = ax
        self._scatter = scatter
        self._quiver = quiver

    def build(self) -> bool:
        """Create figure and show window. Returns True if matplotlib is available and window was created."""
        global _tactile_plot_mpl_gui_ready

        try:
            import matplotlib
        except ImportError:
            return False

        import importlib

        def _reset_widget_refs() -> None:
            self._fig = None
            self._ax = None
            self._scatter = None
            self._quiver = None

        if _tactile_plot_mpl_gui_ready:
            try:
                import matplotlib.pyplot as plt

                self._assemble_figure(plt)
                return True
            except Exception:
                _reset_widget_refs()
                return False

        for backend in _interactive_matplotlib_backends():
            try:
                matplotlib.use(backend, force=True)
                if "matplotlib.pyplot" in sys.modules:
                    importlib.reload(sys.modules["matplotlib.pyplot"])
                import matplotlib.pyplot as plt

                self._assemble_figure(plt)
                _tactile_plot_mpl_gui_ready = True
                return True
            except Exception:
                try:
                    import matplotlib.pyplot as plt

                    plt.close("all")
                except Exception as exc:
                    logger.debug("tactile plot close-all cleanup skipped: %s", exc)
                _reset_widget_refs()
                continue

        return False

    def update(self, displacement: np.ndarray) -> None:
        """Update plot with new displacement (N, 3). No-op if build() was not called or failed."""
        if self._ax is None or self._scatter is None or self._quiver is None:
            return
        disp = np.asarray(displacement, dtype=np.float64)
        if disp.ndim == 3:
            disp = disp.reshape(-1, 3)
        if disp.shape[0] != self._positions.shape[0]:
            return
        magnitudes = np.linalg.norm(disp, axis=-1)
        self._ax.set_title(f"Max displacement: {magnitudes.max() * 1000:.3f} mm")
        xy, uv = _project_to_plane(self._normal, self._positions, disp)
        self._scatter.set_offsets(xy)
        self._scatter.set_array(magnitudes)
        self._quiver.set_offsets(xy)
        self._quiver.set_UVC(
            uv[:, 0] * self._scale_factor, uv[:, 1] * self._scale_factor
        )
        self._quiver.set_array(magnitudes)
        try:
            self._fig.canvas.draw_idle()
            self._fig.canvas.flush_events()
        except Exception as exc:
            logger.debug("tactile plot redraw skipped: %s", exc)

    def close(self) -> None:
        """Close the figure window."""
        if self._fig is not None:
            try:
                import matplotlib.pyplot as plt

                plt.close(self._fig)
            except Exception as exc:
                logger.debug("tactile plot close skipped: %s", exc)
            self._fig = None
        self._ax = None
        self._scatter = None
        self._quiver = None


def is_matplotlib_available() -> bool:
    """Return True if matplotlib is available for tactile plotting."""
    try:
        import matplotlib  # noqa: F401

        return True
    except ImportError:
        return False
