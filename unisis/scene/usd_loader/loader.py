import genesis as gs
from prim_extractor import extract_prims
from prim_loader import *
from pxr import Usd, UsdGeom, UsdPhysics
from prim_extractor import *

def load_prim(scene: gs.Scene, stage: Usd.Stage, node: Node) -> None:
    """
    Load a single USD prim into the genesis Scene.

    Args:
        scene (gs.Scene): The genesis Scene to load the prim into.
        prim (Usd.Prim): The USD prim to load.
    """
    if len(node.children) == 0:
        prim = stage.GetPrimAtPath(node.path)
        if prim.IsA(UsdGeom.Cube):
            load_cube(scene, prim)


def load_usd_file(usd_path: str) -> gs.Scene:
    """
    Load a USD file and convert it into a genesis Scene object.

    Args:
        usd_path (str): The file path to the USD file.
    Returns:
        gs.Scene: The converted genesis Scene object.
    """
    stage = Usd.Stage.Open(usd_path)
    GlobalXformLoader.set_mpu(stage)
    prims = extract_prims(stage)
    if "PhysicsScene" not in prims:
        scene = gs.Scene(show_viewer=True)
    else:
        usd_scene = UsdPhysics.Scene(stage.GetPrimAtPath(prims.pop("PhysicsScene").path))
        scene = gs.Scene(
            sim_options=gs.options.SimOptions(
                gravity=usd_scene.GetGravityDirectionAttr().Get() * GlobalXformLoader.mpu
                or None,
            ),
            show_viewer=True,
        )
        
    scene.add_entity(gs.morphs.Plane())
    for prim in prims.values():
        load_prim(scene, stage, prim)
    return scene


if __name__ == "__main__":
    gs.init()
    usd_path = "/Users/paplet/Downloads/test.usd"
    scene = load_usd_file(usd_path)
