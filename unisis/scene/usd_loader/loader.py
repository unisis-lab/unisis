import genesis as gs
from prim_loader import *
from pxr import Usd, UsdGeom, UsdPhysics


def extract_prims(stage: Usd.Stage) -> dict[str, Usd.Prim]:
    """
    Extract all prims from the USD stage and return a lookup mapping from
    prim path string to the corresponding Usd.Prim instance. This makes it
    convenient to find and reference prims by their path.

    Args:
        stage (Usd.Stage): The USD stage to extract prims from.

    Returns:
        dict[str, Usd.Prim]: A dictionary mapping prim path strings to Usd.Prim.
    """
    prims: dict[str, Usd.Prim] = {}

    for prim in stage.Traverse():
        # skip the pseudo-root
        if prim.GetPath().IsRootPrimPath():
            continue
        if prim.IsA(UsdPhysics.Scene):
            prims["PhysicsScene"] = prim
            continue
        path_str = str(prim.GetPath())
        prims[path_str] = prim
    return prims


def load_prim(scene: gs.Scene, prim: Usd.Prim) -> None:
    """
    Load a single USD prim into the genesis Scene.

    Args:
        scene (gs.Scene): The genesis Scene to load the prim into.
        prim (Usd.Prim): The USD prim to load.
    """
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
    prims = extract_prims(stage)
    if "PhysicsScene" not in prims:
        scene = gs.Scene(show_viewer=True)
    else:
        scene = gs.Scene(
            sim_options=gs.options.SimOptions(
                gravity=prims["PhysicsScene"].GetAttribute("gravity").Get() / 100
                or None,
            ),
            show_viewer=True,
        )
    scene.add_entity(gs.morphs.Plane())
    for prim in prims.values():
        load_prim(scene, prim)
    return scene


if __name__ == "__main__":
    gs.init()
    usd_path = "/Users/paplet/Downloads/test.usd"
    scene = load_usd_file(usd_path)
    scene.build()
    while True:
        scene.step()
