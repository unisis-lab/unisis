from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass
from pathlib import Path

ASSET_PREFIX = "../../../../../assets/libero/assets"
LIBERO_FRANKA_DEFAULT_QPOS = [
    0.0,
    -0.161,
    0.0,
    -2.444,
    0.0,
    2.227,
    0.785,
    0.04,
    0.04,
]

TYPE_TO_FILE = {
    "akita_black_bowl": f"{ASSET_PREFIX}/stable_scanned_objects/akita_black_bowl/akita_black_bowl_unisis_visual.xml",
    "alphabet_soup": f"{ASSET_PREFIX}/stable_hope_objects/alphabet_soup/alphabet_soup_unisis_visual.xml",
    "basket": f"{ASSET_PREFIX}/stable_scanned_objects/basket/basket_unisis_visual.xml",
    "black_book": f"{ASSET_PREFIX}/turbosquid_objects/black_book/black_book_unisis_visual.xml",
    "butter": f"{ASSET_PREFIX}/stable_hope_objects/butter/butter_unisis_visual.xml",
    "chefmate_8_frypan": f"{ASSET_PREFIX}/stable_scanned_objects/chefmate_8_frypan/chefmate_8_frypan_unisis_visual.xml",
    "chocolate_pudding": f"{ASSET_PREFIX}/stable_hope_objects/chocolate_pudding/chocolate_pudding_unisis_visual.xml",
    "cream_cheese": f"{ASSET_PREFIX}/stable_hope_objects/cream_cheese/cream_cheese_unisis_visual.xml",
    "cookies": f"{ASSET_PREFIX}/stable_hope_objects/cookies/cookies_unisis_visual.xml",
    "desk_caddy": f"{ASSET_PREFIX}/turbosquid_objects/desk_caddy/desk_caddy_genesis_mirror_y_unisis_visual.xml",
    "flat_stove": f"{ASSET_PREFIX}/articulated_objects/flat_stove_unisis_visual.xml",
    "glazed_rim_porcelain_ramekin": f"{ASSET_PREFIX}/stable_scanned_objects/glazed_rim_porcelain_ramekin/glazed_rim_porcelain_ramekin_unisis_visual.xml",
    "ketchup": f"{ASSET_PREFIX}/stable_hope_objects/ketchup/ketchup_unisis_visual.xml",
    "kitchen_table": f"{ASSET_PREFIX}/scenes/libero_kitchen_tabletop_base_style_unisis_visual.xml",
    "living_room_table": f"{ASSET_PREFIX}/scenes/living_room_table/living_room_table_unisis_visual.xml",
    "microwave": f"{ASSET_PREFIX}/articulated_objects/microwave_unisis_visual.xml",
    "milk": f"{ASSET_PREFIX}/stable_hope_objects/milk/milk_unisis_visual.xml",
    "moka_pot": f"{ASSET_PREFIX}/turbosquid_objects/moka_pot/moka_pot_unisis_visual.xml",
    "new_salad_dressing": f"{ASSET_PREFIX}/stable_hope_objects/new_salad_dressing/new_salad_dressing_unisis_visual.xml",
    "orange_juice": f"{ASSET_PREFIX}/stable_hope_objects/orange_juice/orange_juice_unisis_visual.xml",
    "plate": f"{ASSET_PREFIX}/stable_scanned_objects/plate/plate_unisis_visual.xml",
    "porcelain_mug": f"{ASSET_PREFIX}/turbosquid_objects/porcelain_mug/porcelain_mug_unisis_visual.xml",
    "red_coffee_mug": f"{ASSET_PREFIX}/turbosquid_objects/red_coffee_mug/red_coffee_mug_unisis_visual.xml",
    "study_table": f"{ASSET_PREFIX}/scenes/libero_study_base_style_unisis_visual.xml",
    "table": f"{ASSET_PREFIX}/scenes/libero_tabletop_base_style_unisis_visual.xml",
    "tomato_sauce": f"{ASSET_PREFIX}/stable_hope_objects/tomato_sauce/tomato_sauce_unisis_visual.xml",
    "white_bowl": f"{ASSET_PREFIX}/stable_scanned_objects/white_bowl/white_bowl_unisis_visual.xml",
    "white_cabinet": f"{ASSET_PREFIX}/articulated_objects/white_cabinet_unisis_visual.xml",
    "white_yellow_mug": f"{ASSET_PREFIX}/turbosquid_objects/white_yellow_mug/white_yellow_mug_unisis_visual.xml",
    "wine_bottle": f"{ASSET_PREFIX}/turbosquid_objects/wine_bottle/wine_bottle_unisis_visual.xml",
    "wine_rack": f"{ASSET_PREFIX}/turbosquid_objects/wine_rack/wine_rack_unisis_visual.xml",
    "wooden_cabinet": f"{ASSET_PREFIX}/articulated_objects/wooden_cabinet_unisis_visual.xml",
    "wooden_tray": f"{ASSET_PREFIX}/turbosquid_objects/wooden_tray/wooden_tray_unisis_visual.xml",
    "wooden_two_layer_shelf": f"{ASSET_PREFIX}/turbosquid_objects/wooden_two_layer_shelf/wooden_two_layer_shelf_unisis_visual.xml",
    "yellow_book": f"{ASSET_PREFIX}/turbosquid_objects/yellow_book/yellow_book_unisis_visual.xml",
}

SCENE_DEFAULTS = {
    "Kitchen": {
        "table_id": "kitchen_table",
        "table_z": 0.82,
        "workspace_offset": [0.0, 0.0],
        "robot": [-0.66, 0.0, 0.82],
        "lookat": [0.0, 0.0, 0.8],
    },
    "Tabletop": {
        "table_id": "main_table",
        "table_z": 0.82,
        "workspace_offset": [0.0, 0.0],
        "robot": [-0.66, 0.0, 0.82],
        "lookat": [0.0, 0.0, 0.8],
    },
    "Living_Room": {
        "table_id": "living_room_table",
        "table_z": 0.57,
        "workspace_offset": [0.0, 0.0],
        "robot": [-0.51, 0.0, 0.54],
        "lookat": [0.0, 0.0, 0.5],
    },
    "Study": {
        "table_id": "study_table",
        "table_z": 0.9,
        "workspace_offset": [-0.2, 0.0],
        "robot": [-0.75, 0.0, 0.9],
        "lookat": [0.0, 0.0, 0.9],
    },
}

STATIC_REGION_OFFSETS = {
    "top_side": [0.0, 0.0, 0.22],
    "top_region": [0.0, 0.0, 0.18],
    "middle_region": [0.0, 0.0, 0.1],
    "bottom_region": [0.0, 0.0, 0.04],
}

OBJECT_ORIGIN_Z_ON_TABLE = {
    "akita_black_bowl": 0.79941,
    "cookies": 0.8104,
    "cream_cheese": 0.809936,
    "glazed_rim_porcelain_ramekin": 0.800345,
    "plate": 0.803513,
    "wine_bottle": 0.7999,
}
OBJECT_ORIGIN_Z_REFERENCE_TABLE = 0.82

OBJECT_COLLISION_Z_BOUNDS = {
    "akita_black_bowl": (0.00159, 0.052132),
    "cookies": (-0.0094, 0.0094),
    "glazed_rim_porcelain_ramekin": (0.000655, 0.042665),
}
OBJECT_ORIGIN_XY_OFFSETS = {
    "akita_black_bowl": (0.0, -0.1),
    "new_salad_dressing": (0.0, 0.05),
}
DIRECT_STACK_Z_OFFSETS = {
    ("akita_black_bowl", "cookies"): 0.007807,
    ("akita_black_bowl", "glazed_rim_porcelain_ramekin"): 0.075185,
}
STACK_CLEARANCE = 0.001

FIXTURE_YAW_OFFSET_DEG = {
    "flat_stove": 180.0,
}

FIXTURE_TYPE_EULERS = {
    "desk_caddy": [0.0, 0.0, 180.0],
}

OBJECT_TYPE_EULERS = {
    "chefmate_8_frypan": [0.0, 0.0, -90.0],
}


@dataclass(frozen=True)
class Region:
    target: str
    ranges: tuple[float, float, float, float] | None
    yaw: tuple[float, float] | None


@dataclass(frozen=True)
class BddlScene:
    path: Path
    problem: str
    language: str
    goal: str
    regions: dict[str, Region]
    fixtures: list[tuple[str, str]]
    objects: list[tuple[str, str]]
    init_on: dict[str, str]


def parse_typed_block(text: str, block_name: str) -> list[tuple[str, str]]:
    block = re.search(rf"\(:{block_name}\s*(.*?)\n\s*\)", text, re.S)
    if not block:
        return []

    typed_items: list[tuple[str, str]] = []
    for line in block.group(1).splitlines():
        line = line.strip()
        if not line or "-" not in line:
            continue
        ids_text, type_text = line.split("-", 1)
        type_name = type_text.strip().split()[0]
        for item_id in ids_text.split():
            typed_items.append((item_id, type_name))
    return typed_items


def parse_regions(text: str) -> dict[str, Region]:
    regions_block = re.search(
        r"\(:regions\s*(.*?)\n\s*\)\s*\n\s*\(:fixtures", text, re.S
    )
    if not regions_block:
        raise ValueError("Missing :regions block")

    regions: dict[str, Region] = {}
    region_text = "\n" + regions_block.group(1)
    matches = list(re.finditer(r"\n\s*\((\S+)\n", region_text))
    for index, match in enumerate(matches):
        start = match.end()
        end = (
            matches[index + 1].start() if index + 1 < len(matches) else len(region_text)
        )
        name = match.group(1)
        body = region_text[start:end]
        target_match = re.search(r"\(:target\s+(\S+)\)", body)
        if not target_match:
            raise ValueError(f"Missing target for region {name}")

        range_match = re.search(r"\(([-0-9.eE\s]+)\)", body)
        ranges = None
        if range_match and ":ranges" in body:
            ranges = tuple(float(value) for value in range_match.group(1).split())
            if len(ranges) != 4:
                raise ValueError(f"Invalid ranges for region {name}: {ranges}")

        yaw = None
        yaw_match = re.search(
            r":yaw_rotation\s*\(\s*\(\s*([-0-9.eE]+)\s+([-0-9.eE]+)\s*\)", body
        )
        if yaw_match:
            yaw = (float(yaw_match.group(1)), float(yaw_match.group(2)))

        regions[name] = Region(target=target_match.group(1), ranges=ranges, yaw=yaw)
    return regions


def parse_bddl(path: Path) -> BddlScene:
    text = path.read_text(encoding="utf-8")
    problem = re.search(r"\(problem\s+([^)]+)\)", text).group(1)
    language = re.search(r"\(:language\s+(.+?)\)", text).group(1).strip()
    goal = re.search(r"\(:goal\s*(.*?)\n\s*\)\s*\n\s*\)", text, re.S).group(1).strip()
    init = re.search(r"\(:init\s*(.*?)\n\s*\)\s*\n\s*\(:goal", text, re.S).group(1)
    return BddlScene(
        path=path,
        problem=problem,
        language=language,
        goal=goal,
        regions=parse_regions(text),
        fixtures=parse_typed_block(text, "fixtures"),
        objects=parse_typed_block(text, "objects"),
        init_on={
            item: region for item, region in re.findall(r"\(On\s+(\S+)\s+(\S+)\)", init)
        },
    )


def scene_kind(problem: str) -> str:
    for key in ("Kitchen", "Living_Room", "Study", "Tabletop"):
        if key in problem:
            return key
    raise ValueError(f"Unsupported problem kind: {problem}")


def region_position(
    region: Region, table_z: float, workspace_offset: list[float]
) -> list[float]:
    if region.ranges is None:
        raise ValueError(f"Region on {region.target} has no ranges")
    x1, y1, x2, y2 = region.ranges
    x = (x1 + x2) / 2 + workspace_offset[0]
    y = (y1 + y2) / 2 + workspace_offset[1]
    return [round(x, 6), round(-y, 6), table_z]


def _is_table_region(region: Region, kind: str) -> bool:
    return region.target in {SCENE_DEFAULTS[kind]["table_id"], "main_table"}


def region_euler(region: Region, type_name: str) -> list[float] | None:
    if region.yaw is None:
        return None
    yaw = sum(region.yaw) / 2
    yaw_deg = _normalize_angle_deg(
        180.0 - math.degrees(yaw) + FIXTURE_YAW_OFFSET_DEG.get(type_name, 0.0)
    )
    if abs(yaw_deg) < 1e-8:
        return None
    return [0.0, 0.0, round(yaw_deg, 6)]


def _normalize_angle_deg(angle: float) -> float:
    return ((angle + 180.0) % 360.0) - 180.0


def item_position(
    item_id: str,
    type_name: str,
    scene: BddlScene,
    positions: dict[str, list[float]],
    type_by_id: dict[str, str],
    table_z: float,
    kind: str,
    workspace_offset: list[float],
) -> list[float] | None:
    init_region_name = scene.init_on.get(item_id)
    if init_region_name is None:
        return [0.0, 0.0, table_z]

    for region_name, region in scene.regions.items():
        if (
            init_region_name == f"{region.target}_{region_name}"
            and region.ranges is not None
        ):
            z = (
                _object_origin_z(type_name, table_z)
                if _is_table_region(region, kind)
                else table_z
            )
            return _entity_position_from_semantic_position(
                region_position(region, z, workspace_offset),
                type_name,
            )

    for suffix, offset in STATIC_REGION_OFFSETS.items():
        if init_region_name.endswith(f"_{suffix}"):
            target_id = init_region_name[: -len(f"_{suffix}")]
            base = positions.get(target_id, [0.0, 0.0, table_z])
            return _entity_position_from_semantic_position(
                [
                    round(base[0] + offset[0], 6),
                    round(base[1] + offset[1], 6),
                    round(base[2] + offset[2], 6),
                ],
                type_name,
            )

    if init_region_name in type_by_id:
        target_position = positions.get(init_region_name)
        if target_position is None:
            return None
        return _stacked_item_position(
            type_name,
            type_by_id[init_region_name],
            target_position,
            table_z,
        )

    return [0.0, 0.0, table_z]


def build_positions(
    scene: BddlScene,
    typed_items: list[tuple[str, str]],
    table_z: float,
    kind: str,
    workspace_offset: list[float] | None = None,
) -> dict[str, list[float]]:
    if workspace_offset is None:
        workspace_offset = SCENE_DEFAULTS[kind]["workspace_offset"]
    type_by_id = dict(typed_items)
    positions: dict[str, list[float]] = {}
    pending = list(typed_items)

    while pending:
        next_pending: list[tuple[str, str]] = []
        for item_id, type_name in pending:
            position = item_position(
                item_id,
                type_name,
                scene,
                positions,
                type_by_id,
                table_z,
                kind,
                workspace_offset,
            )
            if position is None:
                next_pending.append((item_id, type_name))
            else:
                positions[item_id] = position
        if len(next_pending) == len(pending):
            for item_id, _ in next_pending:
                positions[item_id] = [0.0, 0.0, table_z]
            break
        pending = next_pending

    return positions


def _object_origin_z(type_name: str, table_z: float) -> float:
    absolute_z = OBJECT_ORIGIN_Z_ON_TABLE.get(type_name)
    if absolute_z is None:
        return table_z
    return round(table_z + absolute_z - OBJECT_ORIGIN_Z_REFERENCE_TABLE, 6)


def _entity_position_from_semantic_position(
    position: list[float], type_name: str
) -> list[float]:
    x_offset, y_offset = OBJECT_ORIGIN_XY_OFFSETS.get(type_name, (0.0, 0.0))
    return [
        round(position[0] - x_offset, 6),
        round(position[1] - y_offset, 6),
        position[2],
    ]


def _semantic_position_from_entity_position(
    position: list[float], type_name: str
) -> list[float]:
    x_offset, y_offset = OBJECT_ORIGIN_XY_OFFSETS.get(type_name, (0.0, 0.0))
    return [
        round(position[0] + x_offset, 6),
        round(position[1] + y_offset, 6),
        position[2],
    ]


def _stacked_item_position(
    type_name: str,
    target_type_name: str,
    target_position: list[float],
    table_z: float,
) -> list[float]:
    z_offset = DIRECT_STACK_Z_OFFSETS.get((type_name, target_type_name))
    target_semantic_position = _semantic_position_from_entity_position(
        target_position,
        target_type_name,
    )
    if z_offset is not None:
        return _entity_position_from_semantic_position(
            [
                target_semantic_position[0],
                target_semantic_position[1],
                round(target_position[2] + z_offset, 6),
            ],
            type_name,
        )

    item_bounds = OBJECT_COLLISION_Z_BOUNDS.get(type_name)
    target_bounds = OBJECT_COLLISION_Z_BOUNDS.get(target_type_name)
    if item_bounds is None or target_bounds is None:
        return _entity_position_from_semantic_position(
            [target_semantic_position[0], target_semantic_position[1], table_z],
            type_name,
        )

    item_bottom, _ = item_bounds
    _, target_top = target_bounds
    z = target_position[2] + target_top - item_bottom + STACK_CLEARANCE
    return _entity_position_from_semantic_position(
        [target_semantic_position[0], target_semantic_position[1], round(z, 6)],
        type_name,
    )


def item_euler(
    item_id: str, type_name: str, scene: BddlScene, *, is_fixture: bool
) -> list[float] | None:
    init_region_name = scene.init_on.get(item_id)
    if init_region_name is None:
        return None
    if not is_fixture:
        return OBJECT_TYPE_EULERS.get(type_name)
    if type_name in FIXTURE_TYPE_EULERS:
        return FIXTURE_TYPE_EULERS[type_name]
    for region_name, region in scene.regions.items():
        if init_region_name == f"{region.target}_{region_name}":
            return region_euler(region, type_name)
    return None


def yaml_list(values: list[str] | list[float]) -> str:
    return "[" + ", ".join(str(value) for value in values) + "]"


def emit_entity(lines: list[str], entity: dict[str, object]) -> None:
    lines.append(f"  - id: {entity['id']}")
    for key, value in entity.items():
        if key == "id":
            continue
        if isinstance(value, bool):
            lines.append(f"    {key}: {str(value).lower()}")
        elif isinstance(value, dict):
            lines.append(f"    {key}:")
            for sub_key, sub_value in value.items():
                if isinstance(sub_value, list):
                    lines.append(f"      {sub_key}: {yaml_list(sub_value)}")
                else:
                    lines.append(f"      {sub_key}: {sub_value}")
        elif isinstance(value, list):
            lines.append(f"    {key}: {yaml_list(value)}")
        else:
            lines.append(f"    {key}: {value}")
    lines.append("")


def build_yaml(scene: BddlScene) -> str:
    kind = scene_kind(scene.problem)
    defaults = SCENE_DEFAULTS[kind]
    table_z = defaults["table_z"]
    fixture_ids = [item_id for item_id, _ in scene.fixtures]
    object_ids = [item_id for item_id, _ in scene.objects]
    all_typed = scene.fixtures + scene.objects
    type_by_id = dict(all_typed)
    direct_stack_ids = [
        item_id for item_id in object_ids if scene.init_on.get(item_id) in type_by_id
    ]

    positions = build_positions(
        scene, all_typed, table_z, kind, defaults["workspace_offset"]
    )

    lines = [
        "# Source BDDL:",
        f"# {scene.path.as_posix()}",
        "# Language:",
        f"# {scene.language}",
        "# Goal:",
        f"# {scene.goal}",
        "",
        "metadata:",
        "  source: libero",
        f"  source_bddl: {scene.path.as_posix()}",
        f"  language: {scene.language}",
        f"  goal: {scene.goal}",
        f"  fixture_ids: {yaml_list(fixture_ids)}",
        f"  object_ids: {yaml_list(object_ids)}",
        "  assets_root: assets/libero/assets",
        f"  direct_stack_ids: {yaml_list(direct_stack_ids)}",
        f"  pre_task_settle_steps: {0 if direct_stack_ids else 200}",
        "",
        "camera:",
        "  camera_pos: [2.0, 0.0, 2.5]",
        f"  camera_lookat: {yaml_list(defaults['lookat'])}",
        "  camera_fov: 40",
        "  max_FPS: 60",
        "",
        "sim_options:",
        "  dt: 0.002",
        "  gravity: [0.0, 0.0, -9.81]",
        "",
        "rigid_options:",
        "  iterations: 100",
        "  ls_iterations: 100",
        "  noslip_iterations: 5",
        "  constraint_timeconst: 0.01",
        "  tolerance: 0.000001",
        "",
        "entities:",
    ]

    emit_entity(
        lines,
        {
            "id": "franka",
            "robot": True,
            "type": "mjcf",
            "file": "xml/franka_emika_panda/panda.xml",
            "position": defaults["robot"],
            "gravity_compensation": 1.0,
            "robot_adapter_kwargs": {
                "default_qpos": LIBERO_FRANKA_DEFAULT_QPOS,
            },
        },
    )

    for item_id, type_name in scene.fixtures:
        entity: dict[str, object] = {
            "id": item_id,
            "type": "mjcf",
            "file": TYPE_TO_FILE[type_name],
            "position": positions[item_id],
        }
        euler = item_euler(item_id, type_name, scene, is_fixture=True)
        if euler is not None:
            entity["euler"] = euler
        if type_name == "living_room_table":
            entity["position"] = [0.0, 0.0, 0.1]
        elif type_name in {"kitchen_table", "study_table", "table"}:
            entity["position"] = [0.0, 0.0, 0.0]
        emit_entity(lines, entity)

        if type_name == "living_room_table":
            emit_entity(
                lines,
                {
                    "id": "living_room_background",
                    "type": "mjcf",
                    "file": f"{ASSET_PREFIX}/scenes/living_room/living_room_unisis_visual.xml",
                    "position": [-1.7, 0.0, 0.1],
                },
            )
            emit_entity(
                lines,
                {
                    "id": "wall_rear",
                    "type": "box",
                    "size": [0.02, 3.0, 3.0],
                    "position": [-2.0, 0.0, 1.5],
                    "fixed": True,
                    "surface_color": [0.72, 0.72, 0.7],
                },
            )

    for item_id, type_name in scene.objects:
        entity = {
            "id": item_id,
            "type": "mjcf",
            "file": TYPE_TO_FILE[type_name],
            "position": positions[item_id],
        }
        euler = item_euler(item_id, type_name, scene, is_fixture=False)
        if euler is not None:
            entity["euler"] = euler
        emit_entity(lines, entity)

    lines.extend(
        [
            "sensors:",
            "  - alias: agentview",
            "    entity_id: franka",
            "    config:",
            "      type: camera",
            "      link: hand",
            "      pos: [0.05, 0.0, 0.0]",
            "      lookat: [0.2, 0.0, 0.0]",
            "      res: [224, 224]",
            "      fov: 75",
            "      near: 0.01",
            "      output: [rgb]",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Libero scene YAML files from BDDL."
    )
    parser.add_argument("--bddl-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for bddl_path in sorted(args.bddl_dir.glob("*.bddl")):
        scene = parse_bddl(bddl_path)
        output_path = args.output_dir / bddl_path.with_suffix(".yaml").name
        output_path.write_text(build_yaml(scene), encoding="utf-8")
        print(output_path)


if __name__ == "__main__":
    main()
