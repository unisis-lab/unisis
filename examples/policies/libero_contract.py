"""Rigid-placement contracts shared by native LIBERO and simulation runners."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import yaml

from unisis.workflows.tasks.libero_bddl import (
    flatten_goal_predicates,
    parse_goal_expression,
    problem_from_scene_yaml,
)


@dataclass(frozen=True)
class PlacementTarget:
    target_object: str
    receiver: str
    region: str
    site: str
    object_type: str
    receiver_type: str
    language: str
    native_reference: dict[str, Any]
    bddl_path: str


def _single_in(goal, source):
    try:
        predicates = flatten_goal_predicates(parse_goal_expression(goal))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {source}: requires one positive In placement goal") from exc
    if len(predicates) != 1 or predicates[0].name.lower() != "in" or len(predicates[0].args) != 2:
        raise ValueError(f"{source} requires one positive In placement goal")
    return predicates[0].args


def _rigid_asset(entity, scene_path, *, movable):
    name = entity["id"]
    if entity.get("type") != "mjcf" or entity.get("robot") or not entity.get("file"):
        raise ValueError(f"Placement entity {name!r} requires an explicit rigid MJCF asset")
    path = (scene_path.parent / entity["file"]).resolve()
    root = ET.parse(path).getroot()
    if root.tag != "mujoco" or root.findall(".//include"):
        raise ValueError(f"Cannot verify rigid placement asset {name!r} with includes or non-MJCF content")
    if any(root.findall(f".//{tag}") for tag in ("composite", "flex", "flexcomp", "deformable")):
        raise ValueError(f"Placement entity {name!r} is not a supported rigid body")
    world = root.find("worldbody")
    if world is None:
        raise ValueError(f"Placement entity {name!r} has no worldbody")
    bodies = world.findall("body")
    joints = world.findall(".//joint") + world.findall(".//freejoint")
    root_joints = [joint for body in bodies for joint in (*body.findall("joint"), *body.findall("freejoint"))]
    if len(joints) > 1 or any(
        joint not in root_joints or (joint.tag != "freejoint" and joint.get("type", "hinge") != "free")
        for joint in joints
    ):
        raise ValueError(f"Placement entity {name!r} is articulated, not one rigid body")
    if len(bodies) != 1:
        raise ValueError(f"Placement entity {name!r} must have one root body")
    if movable and (len(joints) != 1 or entity.get("fixed") or entity.get("use_fixed_base")):
        raise ValueError(f"Placement target {name!r} must be a movable rigid body")
    return world


def validate_scene_contract(scene):
    """Resolve one supported rigid-object In goal from authoritative BDDL."""
    path = Path(scene if isinstance(scene, (str, Path)) else scene.path).expanduser().resolve()
    document = yaml.safe_load(path.read_text())
    document = document.get("scene", document)
    metadata = document.get("metadata") or {}
    problem = problem_from_scene_yaml(path)
    target_object, region_name = _single_in(problem.goal, "source_bddl")
    if "goal" in metadata and _single_in(metadata["goal"], "metadata.goal") != (target_object, region_name):
        raise ValueError("metadata.goal differs from the authoritative source_bddl goal")
    # Deliberately avoid problem.region(): its fallback guesses a parent from
    # an entity-name prefix. These runners require an explicit BDDL declaration.
    region = problem.regions.get(region_name)
    if region is None or region.ranges is not None:
        raise ValueError(f"Placement region {region_name!r} must explicitly name a semantic receiver site")
    receiver = region.target
    if target_object not in problem.objects or receiver not in problem.object_types or target_object == receiver:
        raise ValueError("In must place a declared movable object into a distinct declared receiver")
    entities = {}
    for entity in document.get("entities", []):
        if entity["id"] in entities:
            raise ValueError(f"Duplicate scene entity {entity['id']!r}")
        entities[entity["id"]] = entity
    if target_object not in entities or receiver not in entities:
        raise ValueError("The placement target and receiver must both exist in the scene")
    _rigid_asset(entities[target_object], path, movable=True)
    receiver_world = _rigid_asset(entities[receiver], path, movable=False)
    sites = [site for site in receiver_world.findall(".//site") if site.get("name") == region.name]
    if len(sites) != 1:
        raise ValueError(f"Receiver {receiver!r} must define exactly one site {region.name!r}")
    size = [float(value) for value in sites[0].get("size", "").split()]
    if sites[0].get("type") != "box" or len(size) != 3 or not all(isfinite(value) and value > 0 for value in size):
        raise ValueError(f"Placement site {region.name!r} must be an explicit positive 3D box")
    language = metadata.get("language")
    if not isinstance(language, str) or not language.strip():
        raise ValueError("Scene must declare metadata.language")
    return PlacementTarget(
        target_object=target_object, receiver=receiver, region=region_name, site=region.name,
        object_type=problem.objects[target_object], receiver_type=problem.object_types[receiver],
        language=language, native_reference=dict(metadata.get("native_reference") or {}),
        bddl_path=str(problem.path),
    )


def placement_streak(previous, *, goal_met, gripper_command, opening_m, motion_m):
    """A benchmark region hit alone can occur while the object is still held."""
    released_and_still = (
        goal_met and gripper_command < 0 and opening_m >= 0.07 and motion_m <= 0.001
    )
    return previous + 1 if released_and_still else 0
