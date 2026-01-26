"""
Spatial Relations Module

Provides functions for checking spatial relationships between objects in the simulation.
This module includes both instantaneous checks and temporal validators for benchmark validation.

Module Structure:
- contact.py: Contact relationship checks
- spatial.py: Spatial position relationship checks (above/below/beside)
- containment.py: Containment relationship checks (inside/contains)
- joint.py: Joint state and angle checks
- distance.py: Distance and overlap calculations
- relative.py: Relative position and orientation calculations
- temporal.py: Temporal validators (duration, stability) - TODO
- validators.py: Validation system for benchmarks - TODO
- utils.py: Utility functions
"""

# Contact relationship checks
from unisis.engine.relations.contact import (
    is_contacting,
    is_contacting_link,
    get_contact_info,
    get_contact_force,
)

# Spatial position relationship checks
from unisis.engine.relations.spatial import (
    is_on_top,
    is_below,
    is_above,
    is_beside,
)

# Containment relationship checks
from unisis.engine.relations.containment import (
    is_inside,
    contains,
    is_partially_inside,
)

# Joint state and angle checks
from unisis.engine.relations.joint import (
    get_joint_angle,
    is_joint_open,
    is_joint_closed,
    get_joint_state,
)

# Distance and overlap checks
from unisis.engine.relations.distance import (
    get_distance,
    get_min_distance,
    is_overlapping,
    get_overlap_volume,
)

# Relative position and orientation checks
from unisis.engine.relations.relative import (
    get_relative_position,
    get_relative_orientation,
    is_aligned,
    is_parallel,
)

# Utility functions
from unisis.engine.relations.utils import (
    get_entity_center,
    get_entity_bounds,
    get_entity_size,
    project_point_to_entity,
)

__all__ = [
    # Contact
    'is_contacting',
    'is_contacting_link',
    'get_contact_info',
    'get_contact_force',
    # Spatial
    'is_on_top',
    'is_below',
    'is_above',
    'is_beside',
    # Containment
    'is_inside',
    'contains',
    'is_partially_inside',
    # Joint
    'get_joint_angle',
    'is_joint_open',
    'is_joint_closed',
    'get_joint_state',
    # Distance
    'get_distance',
    'get_min_distance',
    'is_overlapping',
    'get_overlap_volume',
    # Relative
    'get_relative_position',
    'get_relative_orientation',
    'is_aligned',
    'is_parallel',
    # Utils
    'get_entity_center',
    'get_entity_bounds',
    'get_entity_size',
    'project_point_to_entity',
]
