import genesis as gs
from geom_loader import *
from pxr import Usd, UsdGeom, UsdPhysics


def load_cube(scene: gs.Scene, prim: Usd.Prim) -> None:
    """
    Load a USD Cube prim into the genesis Scene.

    Args:
        scene (gs.Scene): The genesis Scene to load the cube into.
        prim (Usd.Prim): The USD Cube prim to load.
    """
    xform = load_xform(prim)
    cube = UsdGeom.Cube(prim)
    cube_size = cube.GetSizeAttr().Get() / 100
    scene.add_entity(
        gs.morphs.Box(
            size=xform["ops"]["xformOp:scale"] * cube_size,
            pos=xform["ops"]["xformOp:translate"] / 100,
            quat=xform["ops"]["xformOp:orient"],
            collision=prim.HasAPI(UsdPhysics.CollisionAPI),
        )
    )
