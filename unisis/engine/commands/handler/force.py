"""
Force Command Handler

Handles force commands from Unity, applying forces to Genesis entities.
"""

from typing import Dict, Any
from unisis.engine.commands.handler.handler import Handler


class ForceHandler(Handler):
    """
    Force Command Handler
    
    Handles force commands from Unity, applying forces to Genesis entities.
    Command format: {'entity_idx': int, 'force': [x, y, z], 'magnitude': float}
    """
    
    def can_handle(self, cmd: dict) -> bool:
        """Check if this is a force command"""
        return 'entity_idx' in cmd and 'force' in cmd
    
    def handle(self, cmd: dict, context: Dict[str, Any]) -> bool:
        """
        Handle force command
        
        Args:
            cmd: Command dictionary, containing entity_idx, force, magnitude
            context: Context dictionary, containing scene, entity_map, callbacks
        """
        scene = context.get('scene')
        entity_map = context.get('entity_map', {})
        callbacks = context.get('callbacks')
        
        entity_idx = cmd.get('entity_idx', -1)
        if entity_idx not in entity_map:
            return False
        
        entity = entity_map[entity_idx]
        
        # If there's a custom callback, use it
        if callbacks and 'on_force' in callbacks:
            callbacks['on_force'](entity, cmd)
            return True
        
        # Otherwise use default handling logic
        try:
            unity_force_dir = cmd.get('force', [0, 0, 0])
            force_magnitude = cmd.get('magnitude', 500.0)
            
            # Transform coordinate system and apply magnitude
            genesis_force = [
                unity_force_dir[0] * force_magnitude,
                unity_force_dir[1] * force_magnitude,
                unity_force_dir[2] * force_magnitude
            ]
            
            if len(entity.links) > 0:
                entity_link_idx = [entity.links[0].idx]
                scene.sim.rigid_solver.apply_links_external_force(
                    force=genesis_force,
                    links_idx=entity_link_idx,
                    envs_idx=None,
                    ref="link_com",
                    local=False
                )
                print(f"[ForceHandler] ✓ Applied Unity force to entity {entity_idx}: force_vector={genesis_force}, magnitude={force_magnitude:.1f}")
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

