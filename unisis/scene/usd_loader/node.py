from __future__ import annotations
from dataclasses import dataclass
from pxr import Usd, Sdf, UsdGeom

@dataclass
class Node:
    body_path: Sdf.Path
    physics_scene : Sdf.Path
    actuators : list[Sdf.Path]
    joints : list[Sdf.Path]
    visual_gprims : list[Sdf.Path]
    colliders : list[Sdf.Path]
    sites : list[Sdf.Path]
    tendons : list[Sdf.Path]
    keyframes : list[Sdf.Path]
    children : list[Node]