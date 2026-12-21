"""
Data resolver module

Resolve data such as textures and URDF materials.
"""

from unisis.engine.data.resolvers.texture import TextureResolver
from unisis.engine.data.resolvers.urdf_material import URDFMaterialResolver

__all__ = ["TextureResolver", "URDFMaterialResolver"]
