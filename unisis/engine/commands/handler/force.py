"""
Force Command Handler

Handles force commands from Unity, applying forces to Genesis entities.
"""

from typing import Any, Dict

import numpy as np

from unisis.engine.commands.handler.handler import Handler

# Upper bound to avoid rigid solver NaN (constraint forces blow up)
MAX_FORCE_MAGNITUDE = 2000.0
MIN_DIRECTION_NORM = 1e-6


class ForceHandler(Handler):
    """
    Force Command Handler

    Handles force commands from Unity, applying forces to Genesis entities.
    Command format: {'entity_idx': int, 'force': [x, y, z], 'magnitude': float}
    """

    def can_handle(self, cmd: dict) -> bool:
        """Check if this is a force command"""
        return "entity_idx" in cmd and "force" in cmd

    def handle(self, cmd: dict, context: Dict[str, Any]) -> bool:
        """
        Handle force command

        Args:
            cmd: Command dictionary, containing entity_idx, force, magnitude
            context: Context dictionary, containing scene, entity_map, callbacks
        """
        scene = context.get("scene")
        entity_map = context.get("entity_map", {})
        callbacks = context.get("callbacks")

        entity_idx = cmd.get("entity_idx", -1)
        if entity_idx not in entity_map:
            return False

        entity = entity_map[entity_idx]

        # If there's a custom callback, use it
        if callbacks and "on_force" in callbacks:
            callbacks["on_force"](entity, cmd)
            return True

        # Otherwise use default handling logic
        try:
            # force[] is direction in Genesis world frame (Unity converts: X right, Y forward, Z up)
            raw_dir = cmd.get("force", [0, 0, 0])
            magnitude = float(cmd.get("magnitude", 500.0))

            # Validate: no NaN/Inf, clamp magnitude to avoid rigid solver NaN
            dir_arr = np.asarray(raw_dir, dtype=np.float64).reshape(3)
            if not np.isfinite(dir_arr).all() or not np.isfinite(magnitude):
                print(
                    f"[ForceHandler] Skipping force: non-finite direction or magnitude (dir={raw_dir}, mag={magnitude})"
                )
                return True  # Consumed the command, but did not apply

            norm = float(np.linalg.norm(dir_arr))
            if norm < MIN_DIRECTION_NORM:
                print(
                    f"[ForceHandler] Skipping force: direction too small (norm={norm})"
                )
                return True

            direction = dir_arr / norm
            magnitude = max(0.0, min(float(magnitude), MAX_FORCE_MAGNITUDE))
            genesis_force = (direction * magnitude).tolist()

            if len(entity.links) > 0:
                link_idx = entity.links[0].idx
                if link_idx is None or (
                    isinstance(link_idx, (int, np.integer)) and link_idx < 0
                ):
                    print(
                        f"[ForceHandler] Skipping force: invalid link index {link_idx}"
                    )
                    return True

                # Per-link force shape (1, 3) to avoid solver misinterpreting as (3,) and blowing up
                force_per_link = np.array([genesis_force], dtype=np.float64)

                scene.sim.rigid_solver.apply_links_external_force(
                    force=force_per_link,
                    links_idx=[link_idx],
                    envs_idx=None,
                    ref="link_com",
                    local=False,
                )
                print(
                    f"[ForceHandler] ✓ Applied force to entity {entity_idx} link {link_idx}: "
                    f"force={genesis_force}, magnitude={magnitude:.1f}"
                )
                return True
        except Exception as e:
            print(f"[ForceHandler] Failed to handle force command: {e}")
            import traceback

            traceback.print_exc()
            return False

        return False

    @property
    def priority(self) -> int:
        """Force commands have highest priority (need immediate response)"""
        return 1

    @property
    def command_type(self) -> str:
        return "force"
