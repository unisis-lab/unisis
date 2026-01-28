from __future__ import annotations

from dataclasses import dataclass, field

import genesis as gs
from pxr import Sdf, Usd, UsdPhysics


@dataclass
class Node:
    path: Sdf.Path
    joints: list[Sdf.Path] = field(default_factory=list)
    children: dict[Sdf.Path, Node] = field(default_factory=dict)


def get_joint_bodies(joint: UsdPhysics.Joint):
    body1_path = joint.GetBody1Rel().GetTargets()
    if len(body1_path) != 1:
        gs.warn(
            f"Joint{str(joint.GetPath())} has {len(body1_path)} target(s), skipping"
        )
        return None
    body1_path = body1_path[0]
    body0_path = joint.GetBody0Rel().GetTargets()
    if len(body0_path) > 1:
        gs.warn(f"Joint{str(joint.GetPath())} has {len(body1_path)} targets, skipping")
        return None
    if len(body0_path) == 0:
        body0_path = joint.GetPrim().GetStage().GetDefaultPrim().GetPath()
    else:
        body0_path = body0_path[0]
    return body0_path, body1_path


def extract_prims(stage: Usd.Stage) -> dict:
    """
    Extract all prims from the USD stage and return a lookup mapping from
    prim path string to the corresponding Usd.Prim instance. This makes it
    convenient to find and reference prims by their path.
    Args:
        stage (Usd.Stage): The USD stage to extract prims from.
    Returns:
        dict: A dictionary mapping prim path to Usd.Prim instances.
    """
    prims = {}
    joints = []
    for prim in stage.Traverse():
        # skip the pseudo-root
        if prim.GetPath().IsRootPrimPath():
            continue
        # special handling for PhysicsScene
        if prim.IsA(UsdPhysics.Scene):
            prims["PhysicsScene"] = Node(prim.GetPath())
            continue
        if prim.IsA(UsdPhysics.Joint):
            joints.append(prim)
            continue
        path = prim.GetPath()
        prims[path] = Node(path)

    parents = {}
    for joint in joints:
        bodies = get_joint_bodies(UsdPhysics.Joint(joint))
        if bodies is None:
            continue
        body0 = bodies[0]
        body1 = bodies[1]
        if body1 in parents:
            gs.warn(
                f"{str(body1)} has already connected with {str(parents[body0])}, skipping."
            )
        if body0 not in prims or body1 not in prims:
            gs.warn(
                f"Cannot find {str(body0)} or {str(body1)} for joint {str(joint.GetPath())}, skipping."
            )

        parents[body1] = body0
        path = []

        while body0 in parents:
            path.append(body0)
            body0 = parents[body0]
        path.reverse()
        node0 = prims[body0]
        for child_sdf in path:
            node0 = node0.children[child_sdf]
        node0.children[body1] = prims.pop(body1)
        node0.joints.append(joint)

    return prims
