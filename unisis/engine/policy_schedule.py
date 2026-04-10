"""
Policy cadence helpers for Unisis multi-backend demos and tools.

Use :class:`PolicyStepSchedule` to derive integer step counts from a target policy period
and per-engine simulation dt (Genesis: ``policy every N × sim.step``; Newton: ``N`` physics
substeps per policy call, matching patterns like ``newton.examples.robot.example_robot_policy``).

Use :func:`simulation_substep` for all backends (Genesis, Newton, PyBullet) so Newton viewer
presentation (``present=``) stays out of demos and stepping stays one API.
Robot-specific initialization (YAML pose, joint index maps, gains) remains in runners — not here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional


@dataclass(frozen=True)
class PolicyStepSchedule:
    """
    Map a continuous-time policy period to discrete step counts per backend.

    Attributes:
        policy_period_s: Time between policy forward passes (e.g. training decimation × physics dt).
        sim_dt_genesis: ``SimOptionsConfig.dt`` used for Genesis.
        sim_dt_newton_physics: One Newton physics step duration (e.g. frame_dt = 1/200).
    """

    policy_period_s: float
    sim_dt_genesis: float
    sim_dt_newton_physics: float

    def genesis_policy_every_n_sim_steps(self, override: Optional[int] = None) -> int:
        """Policy runs once every this many ``Unisis.step`` calls (Genesis)."""
        if override is not None:
            return max(1, int(override))
        return max(1, int(round(self.policy_period_s / self.sim_dt_genesis)))

    def newton_physics_steps_per_policy(self) -> int:
        """Number of physics substeps per policy frame (Newton; e.g. decimation=4 at 200 Hz)."""
        return max(1, int(round(self.policy_period_s / self.sim_dt_newton_physics)))


def simulation_substep(
    sim: object,
    *,
    backend: Literal["genesis", "newton", "pybullet"],
    substep_index: int,
    substeps_per_policy_frame: int,
) -> None:
    """
    One physics substep. Newton passes ``present=True`` only on the last substep so the viewer
    updates once per policy frame. Genesis and PyBullet call ``sim.step()`` with no extra kwargs.
    """
    if backend == "newton":
        sim.step(  # type: ignore[union-attr]
            present=(substep_index == substeps_per_policy_frame - 1)
        )
    else:
        # genesis, pybullet
        sim.step()  # type: ignore[union-attr]
