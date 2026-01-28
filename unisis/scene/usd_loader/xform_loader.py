from pxr import Gf, Usd, UsdGeom
from utils import *


class XformLoader:
    def __init__(self):
        self.cache = UsdGeom.XformCache()
        self.mpu = 1
        self.collison = True
        pass

    def init(self, stage, collison):
        self.mpu = UsdGeom.GetStageMetersPerUnit(stage)
        self.collison = collison

    def clear(self):
        self.cache.Clear()

    def get_world_transform_cache(
        self, prim: Usd.Prim
    ) -> tuple[Gf.Vec3d, Gf.Rotation, Gf.Vec3d]:
        """
        Args:
            cache: A cache, created for example as `UsdGeom.XformCache()`
            prim: The prim to calculate the world transformation.
        Returns:
            A tuple of:
            - Translation vector.
            - Rotation quaternion, i.e. 3d vector plus angle.
            - Scale vector.
        """
        world_transform: Gf.Matrix4d = self.cache.GetLocalToWorldTransform(prim)
        translation: Gf.Vec3d = world_transform.ExtractTranslation()
        rotation: Gf.Rotation = world_transform.ExtractRotation()
        scale: Gf.Vec3d = Gf.Vec3d(
            *(v.GetLength() for v in world_transform.ExtractRotationMatrix())
        )
        return translation, rotation, scale

    def get_world_transform_cache_numpy(self, prim: Usd.Prim):
        translation, rotation, scale = self.get_world_transform_cache(prim)
        return (
            gf_to_array(translation),
            gf_to_array(rotation.GetQuat()),
            gf_to_array(scale),
        )


GlobalXformLoader = XformLoader()
