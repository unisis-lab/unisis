import genesis as gs
from pxr import Usd, UsdGeom, UsdPhysics
from xform_loader import GlobalXformLoader

def load_cube(scene: gs.Scene, prim: Usd.Prim) -> None:
    """
    Load a USD Cube prim into the genesis Scene.

    Args:
        scene (gs.Scene): The genesis Scene to load the cube into.
        prim (Usd.Prim): The USD Cube prim to load.
    """
    translation, rotation, scale = GlobalXformLoader.get_world_transform_cache_numpy(prim)
    cube = UsdGeom.Cube(prim)
    cube_size = cube.GetSizeAttr().Get() 
    scene.add_entity(
        gs.morphs.Box(
            size=scale * cube_size,
            pos=translation * GlobalXformLoader.mpu,
            quat=rotation,
            collision=prim.HasAPI(UsdPhysics.CollisionAPI),
        )
    )
