"""Live left/right tactile matplotlib windows for synthesis demos (matches franka_demo)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from unisis.sensors.tactile_plot import TactileDisplacementPlot, is_matplotlib_available


@dataclass
class TactileLivePlotSession:
    left: TactileDisplacementPlot | None
    right: TactileDisplacementPlot | None
    left_handle: str | None
    right_handle: str | None

    def update(self, env: Any) -> None:
        if self.left is not None and self.left_handle:
            out = env.sim.get_sensor_output(self.left_handle)
            disp = out.get("displacement")
            if disp is not None:
                self.left.update(disp)
        if self.right is not None and self.right_handle:
            out = env.sim.get_sensor_output(self.right_handle)
            disp = out.get("displacement")
            if disp is not None:
                self.right.update(disp)

    def close(self) -> None:
        if self.left is not None:
            self.left.close()
        if self.right is not None:
            self.right.close()


def _probe_positions_from_config(cfg: dict[str, Any]) -> Any:
    from unisis.sensors.tactile import grid_on_plane, hemisphere
    import numpy as np

    layout = cfg.get("layout", "grid_on_plane")
    normal = tuple(cfg.get("normal", (0.0, 0.0, -1.0)))[:3]
    if layout == "grid_on_plane":
        grid_lo = tuple(cfg.get("grid_lo", (-0.01, -0.01, 0.0)))[:3]
        grid_hi = tuple(cfg.get("grid_hi", (0.01, 0.01, 0.0)))[:3]
        nx = int(cfg.get("nx", 8))
        ny = int(cfg.get("ny", 8))
        pos = grid_on_plane(grid_lo, grid_hi, normal, nx, ny)
    elif layout == "hemisphere":
        pos = hemisphere(
            float(cfg.get("radius", 0.1)),
            int(cfg.get("n_theta", 4)),
            int(cfg.get("n_phi", 12)),
            lower=True,
        )
    else:
        pos = cfg.get("probe_local_pos")
        if pos is None:
            raise ValueError(f"Cannot infer probe layout for tactile plot: {layout!r}")
        pos = np.asarray(pos)
    pos = np.asarray(pos, dtype=np.float64)
    if pos.ndim == 3:
        pos = pos.reshape(-1, 3)
    return pos


def _plotter_for_handle(
    env: Any,
    alias: str,
    *,
    title: str,
    max_magnitude: float,
) -> tuple[TactileDisplacementPlot | None, str | None]:
    handle = env.sensor_handles_by_name.get(alias)
    if not handle:
        return None, None
    stored = getattr(env.sim, "_sensor_handles", {}).get(handle)
    if not stored:
        return None, None
    cfg = stored[1]
    if cfg.get("type") != "tactile":
        return None, None
    normal = tuple(cfg.get("normal", (0.0, 0.0, -1.0)))[:3]
    max_mag = float(cfg.get("max_magnitude", max_magnitude))
    pos = _probe_positions_from_config(cfg)
    plotter = TactileDisplacementPlot(
        pos,
        normal,
        title=title,
        max_magnitude=max_mag,
    )
    if not plotter.build():
        return None, handle
    return plotter, handle


def install_tactile_live_plots(
    env: Any,
    *,
    enabled: bool,
    left_alias: str = "left_tactile",
    right_alias: str = "right_tactile",
    max_magnitude: float = 1e-2,
) -> TactileLivePlotSession | None:
    if not enabled:
        return None
    if not is_matplotlib_available():
        print("[tactile] matplotlib not installed; skipping live tactile plot windows.")
        return None

    left, left_h = _plotter_for_handle(
        env, left_alias, title="Tactile Displacement (Left)", max_magnitude=max_magnitude
    )
    right, right_h = _plotter_for_handle(
        env, right_alias, title="Tactile Displacement (Right)", max_magnitude=max_magnitude
    )
    if left is None and right is None:
        print("[tactile] No left/right tactile handles found; skipping plot windows.")
        return None
    if left is None:
        print(f"[tactile] Missing {left_alias!r}; only right plot window opened.")
    if right is None:
        print(f"[tactile] Missing {right_alias!r}; only left plot window opened.")
    return TactileLivePlotSession(
        left=left, right=right, left_handle=left_h, right_handle=right_h
    )


def patch_env_step_for_tactile_plots(env: Any, session: TactileLivePlotSession | None) -> None:
    if session is None:
        return
    original_step = env.step

    def step_with_tactile_plot(*args: Any, **kwargs: Any) -> None:
        original_step(*args, **kwargs)
        session.update(env)

    env.step = step_with_tactile_plot  # type: ignore[method-assign]
