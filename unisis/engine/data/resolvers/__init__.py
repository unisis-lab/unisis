"""
Data resolver module.

Provides various data resolution utilities (texture paths, URDF materials, etc.).
"""

from unisis.engine.data.resolvers.texture import TextureResolver
from unisis.engine.data.resolvers.urdf_material import URDFMaterialResolver

__all__ = ["TextureResolver", "URDFMaterialResolver"]
