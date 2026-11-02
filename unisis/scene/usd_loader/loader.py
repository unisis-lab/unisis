import genesis as gs
from gprim_loader import *
from prim_extractor import *
from prim_extractor import extract_prims
from pxr import Usd, UsdGeom, UsdPhysics


def load_prim(scene: gs.Scene, stage: Usd.Stage, node: Node) -> None:
    """
    Load a single USD prim into the genesis Scene.

    Args:
        scene (gs.Scene): The genesis Scene to load the prim into.
        prim (Usd.Prim): The USD prim to load.
    """
    prim = stage.GetPrimAtPath(node.path)
    if prim.IsA(UsdGeom.Gprim):
        load_gprim(scene, prim)


def load_usd_file(
    usd_path: str, default_plane: bool = True, default_collision: bool = True
) -> gs.Scene:
    """
    Load a USD file and convert it into a genesis Scene object.

    Args:
        usd_path (str): The file path to the USD file.
    Returns:
        gs.Scene: The converted genesis Scene object.
    """
    stage = Usd.Stage.Open(usd_path)
    GlobalXformLoader.init(stage, default_collision)
    prims = extract_prims(stage)
    if "PhysicsScene" not in prims:
        scene = gs.Scene(show_viewer=True)
    else:
        usd_scene = UsdPhysics.Scene(
            stage.GetPrimAtPath(prims.pop("PhysicsScene").path)
        )
        scene = gs.Scene(
            sim_options=gs.options.SimOptions(
                gravity=usd_scene.GetGravityDirectionAttr().Get()
                * GlobalXformLoader.mpu
                or None,
            ),
            show_viewer=True,
        )
    if default_plane:
        scene.add_entity(gs.morphs.Plane())
    for prim in prims.values():
        load_prim(scene, stage, prim)
    return scene


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Load a USD scene in Genesis.")
    parser.add_argument("usd_path", type=Path, help="USD file to load")
    args = parser.parse_args()
    usd_path = args.usd_path.expanduser().resolve()
    if not usd_path.is_file():
        parser.error(f"USD file does not exist: {usd_path}")
    gs.init()
    scene = load_usd_file(str(usd_path), default_plane=False, default_collision=True)
    scene.build()
    while True:
        scene.step()
