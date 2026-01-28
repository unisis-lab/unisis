import genesis as gs
from pxr import Usd, UsdGeom, UsdPhysics
from xform_loader import GlobalXformLoader


def get_color(usdprim):
    if usdprim.GetDisplayColorAttr().Get() is None:
        return None
    else:
        return usdprim.GetDisplayColorAttr().Get()[0]


def load_gprim(scene: gs.Scene, prim: Usd.Prim) -> None:
    if prim.IsA(UsdGeom.Capsule):
        raise NotImplementedError("Cannot handle UsdGeom.Capsule now")
    if prim.IsA(UsdGeom.Cone):
        raise NotImplementedError("Cannot handle UsdGeom.Cone now")
    if prim.IsA(UsdGeom.Cube):
        load_cube(scene, prim)
    if prim.IsA(UsdGeom.Cylinder):
        load_cylinder(scene, prim)
    if prim.IsA(UsdGeom.Plane):
        load_plane(scene, prim)
    if prim.IsA(UsdGeom.Sphere):
        load_sphere(scene, prim)


def load_cube(scene: gs.Scene, prim: Usd.Prim) -> None:
    """
    Load a USD Cube prim into the genesis Scene.

    Args:
        scene (gs.Scene): The genesis Scene to load the cube into.
        prim (Usd.Prim): The USD Cube prim to load.
    """
    translation, rotation, scale = GlobalXformLoader.get_world_transform_cache_numpy(
        prim
    )
    usdprim = UsdGeom.Cube(prim)
    scene.add_entity(
        gs.morphs.Box(
            size=scale * usdprim.GetSizeAttr().Get() * GlobalXformLoader.mpu,
            pos=translation * GlobalXformLoader.mpu,
            quat=rotation,
            collision=prim.HasAPI(UsdPhysics.CollisionAPI)
            or GlobalXformLoader.collison,
            visualization=False if usdprim.ComputeVisibility() is "invisible" else True,
        ),
        surface=gs.surfaces.Default(
            color=get_color(usdprim),
            opacity=usdprim.GetDisplayOpacityAttr().Get(),
            double_sided=usdprim.GetDoubleSidedAttr().Get(),
        ),
    )


def load_cylinder(scene: gs.Scene, prim: Usd.Prim) -> None:
    """
    Load a USD Cylinder prim into the genesis Scene.

    Args:
        scene (gs.Scene): The genesis Scene to load the cube into.
        prim (Usd.Prim): The USD Cube prim to load.
    """
    translation, rotation, scale = GlobalXformLoader.get_world_transform_cache_numpy(
        prim
    )
    usdprim = UsdGeom.Cylinder(prim)
    scene.add_entity(
        gs.morphs.Cylinder(
            height=usdprim.GetHeightAttr().Get() * GlobalXformLoader.mpu,
            radius=usdprim.GetRadiusAttr().Get() * GlobalXformLoader.mpu,
            pos=translation * GlobalXformLoader.mpu,
            quat=rotation,
            collision=prim.HasAPI(UsdPhysics.CollisionAPI)
            or GlobalXformLoader.collison,
            visualization=False if usdprim.ComputeVisibility() is "invisible" else True,
        ),
        surface=gs.surfaces.Default(
            color=get_color(usdprim),
            opacity=usdprim.GetDisplayOpacityAttr().Get(),
            double_sided=usdprim.GetDoubleSidedAttr().Get(),
        ),
    )


def load_plane(scene: gs.Scene, prim: Usd.Prim) -> None:
    """
    Load a USD Plane prim into the genesis Scene.

    Args:
        scene (gs.Scene): The genesis Scene to load the cube into.
        prim (Usd.Prim): The USD Cube prim to load.
    """
    translation, rotation, scale = GlobalXformLoader.get_world_transform_cache_numpy(
        prim
    )
    usdprim = UsdGeom.Plane(prim)
    match usdprim.GetAxisAttr().Get():
        case "X":
            normal = (1, 0, 0)
        case "Y":
            normal = (0, 1, 0)
        case "Z":
            normal = (0, 0, 1)
    scene.add_entity(
        gs.morphs.Plane(
            plane_size=(
                usdprim.GetLengthAttr().Get() * GlobalXformLoader.mpu,
                usdprim.GetWidthAttr().Get() * GlobalXformLoader.mpu,
            ),
            normal=normal,
            pos=translation * GlobalXformLoader.mpu,
            quat=rotation,
            collision=prim.HasAPI(UsdPhysics.CollisionAPI)
            or GlobalXformLoader.collison,
            visualization=False if usdprim.ComputeVisibility() is "invisible" else True,
        ),
        surface=gs.surfaces.Default(
            color=get_color(usdprim),
            opacity=usdprim.GetDisplayOpacityAttr().Get(),
            double_sided=usdprim.GetDoubleSidedAttr().Get(),
        ),
    )


def load_sphere(scene: gs.Scene, prim: Usd.Prim) -> None:
    """
    Load a USD Sphere prim into the genesis Scene.

    Args:
        scene (gs.Scene): The genesis Scene to load the cube into.
        prim (Usd.Prim): The USD Cube prim to load.
    """
    translation, rotation, scale = GlobalXformLoader.get_world_transform_cache_numpy(
        prim
    )
    usdprim = UsdGeom.Sphere(prim)
    scene.add_entity(
        gs.morphs.Sphere(
            radius=usdprim.GetRadiusAttr() * GlobalXformLoader.mpu,
            pos=translation * GlobalXformLoader.mpu,
            quat=rotation,
            collision=prim.HasAPI(UsdPhysics.CollisionAPI)
            or GlobalXformLoader.collison,
            visualization=False if usdprim.ComputeVisibility() is "invisible" else True,
        ),
        surface=gs.surfaces.Default(
            color=get_color(usdprim),
            opacity=usdprim.GetDisplayOpacityAttr().Get(),
            double_sided=usdprim.GetDoubleSidedAttr().Get(),
        ),
    )
