"""
Force Command Handler

Applies Unity JSON force commands to the active backend (Genesis or Newton).
"""
import logging
from typing import Any, Dict

import numpy as np

from unisis.engine.commands.handler.handler import Handler

logger = logging.getLogger(__name__)

# Upper bound to avoid rigid solver NaN (tabletop / LIBERO objects blow up above ~100–200 N)
MAX_FORCE_MAGNITUDE = 120.0
MIN_DIRECTION_NORM = 1e-6
DEFAULT_FORCE_MAGNITUDE = 40.0


class ForceHandler(Handler):
    """
    Handles force commands from Unity.

    Command format: ``{'entity_idx': int, 'force': [x, y, z], 'magnitude': float}``
    where ``force`` is a direction in the **simulation world frame** (Unity pre-transforms to
    match Genesis X right / Y forward / Z up) and ``magnitude`` is the vector length in **newtons (SI)**.
    The applied world force is ``normalize(force) * magnitude`` — same interpretation on Genesis
    and Newton; motion will still differ by solver/contact/timestep.
    """

    def can_handle(self, cmd: dict) -> bool:
        return "entity_idx" in cmd and "force" in cmd

    def handle(self, cmd: dict, context: Dict[str, Any]) -> bool:
        scene = context.get("scene")
        entity_map = context.get("entity_map", {})
        callbacks = context.get("callbacks")

        entity_idx = cmd.get("entity_idx", -1)
        if entity_idx not in entity_map:
            return False

        entity = entity_map[entity_idx]

        if callbacks and "on_force" in callbacks:
            callbacks["on_force"](entity, cmd)
            return True

        try:
            raw_dir = cmd.get("force", [0, 0, 0])
            magnitude = float(cmd.get("magnitude", DEFAULT_FORCE_MAGNITUDE))

            dir_arr = np.asarray(raw_dir, dtype=np.float64).reshape(3)
            if not np.isfinite(dir_arr).all() or not np.isfinite(magnitude):
                logger.warning(f"[ForceHandler] Skipping force: non-finite direction or magnitude (dir={raw_dir}, mag={magnitude})")
                return True

            norm = float(np.linalg.norm(dir_arr))
            if norm < MIN_DIRECTION_NORM:
                logger.warning(f"[ForceHandler] Skipping force: direction too small (norm={norm})")
                return True

            direction = dir_arr / norm
            magnitude = max(0.0, min(float(magnitude), MAX_FORCE_MAGNITUDE))
            f_world = (direction * magnitude).astype(np.float64)

            # Genesis: RigidEntity with rigid_solver
            if (
                hasattr(entity, "links")
                and len(entity.links) > 0
                and scene is not None
                and hasattr(scene, "sim")
                and hasattr(scene.sim, "rigid_solver")
            ):
                link_idx = entity.links[0].idx
                if link_idx is None or (
                    isinstance(link_idx, (int, np.integer)) and link_idx < 0
                ):
                    logger.warning(f"[ForceHandler] Skipping force: invalid link index {link_idx}")
                    return True

                force_per_link = np.array([f_world.tolist()], dtype=np.float64)
                rigid_solver = scene.sim.rigid_solver

                import genesis as gs

                rigid_solver.apply_links_external_wrench(
                    force=force_per_link,
                    links_idx=[link_idx],
                    envs_idx=None,
                    ref=gs.link_ref_frame.link_COM,
                    local=False,
                )
                logger.info(f"[ForceHandler] ✓ (Genesis) entity {entity_idx} link {link_idx}: "
                    f"F_N={f_world.tolist()}, |F|={magnitude:.1f}")
                return True

            # Newton: NewtonBackendBody -> root body linear force in state.body_f (SI N)
            if getattr(entity, "__class__", type).__name__ == "NewtonBackendBody":
                nscene = getattr(entity, "_scene", None)
                if nscene is None:
                    logger.info("[ForceHandler] Newton entity has no bound scene")
                    return True
                bi = entity._root_body_index()
                if bi < 0:
                    logger.warning(f"[ForceHandler] Skipping force: no root body (entity {entity_idx})")
                    return True
                nscene.queue_external_body_force(int(bi), f_world)
                logger.info(f"[ForceHandler] ✓ (Newton) entity {entity_idx} body {bi}: "
                    f"F_N={f_world.tolist()}, |F|={magnitude:.1f}")
                return True

        except Exception as e:
            logger.error(f"[ForceHandler] Failed to handle force command: {e}")
            import traceback

            traceback.print_exc()
            return False

        return False

    @property
    def priority(self) -> int:
        return 1

    @property
    def command_type(self) -> str:
        return "force"
