from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass
from pathlib import Path


ASSET_PREFIX = "../../../../../assets/libero/assets"

TYPE_TO_FILE = {
    "akita_black_bowl": f"{ASSET_PREFIX}/stable_scanned_objects/akita_black_bowl/akita_black_bowl.xml",
    "alphabet_soup": f"{ASSET_PREFIX}/stable_hope_objects/alphabet_soup/alphabet_soup.xml",
    "basket": f"{ASSET_PREFIX}/stable_scanned_objects/basket/basket.xml",
    "black_book": f"{ASSET_PREFIX}/turbosquid_objects/black_book/black_book.xml",
    "butter": f"{ASSET_PREFIX}/stable_hope_objects/butter/butter.xml",
    "chefmate_8_frypan": f"{ASSET_PREFIX}/stable_scanned_objects/chefmate_8_frypan/chefmate_8_frypan.xml",
    "chocolate_pudding": f"{ASSET_PREFIX}/stable_hope_objects/chocolate_pudding/chocolate_pudding.xml",
    "cream_cheese": f"{ASSET_PREFIX}/stable_hope_objects/cream_cheese/cream_cheese.xml",
    "desk_caddy": f"{ASSET_PREFIX}/turbosquid_objects/desk_caddy/desk_caddy.xml",
    "flat_stove": f"{ASSET_PREFIX}/articulated_objects/flat_stove.xml",
    "ketchup": f"{ASSET_PREFIX}/stable_hope_objects/ketchup/ketchup.xml",
    "kitchen_table": f"{ASSET_PREFIX}/scenes/libero_kitchen_tabletop_base_style.xml",
    "living_room_table": f"{ASSET_PREFIX}/scenes/living_room_table/living_room_table.xml",
    "microwave": f"{ASSET_PREFIX}/articulated_objects/microwave.xml",
    "milk": f"{ASSET_PREFIX}/stable_hope_objects/milk/milk.xml",
    "moka_pot": f"{ASSET_PREFIX}/turbosquid_objects/moka_pot/moka_pot.xml",
    "new_salad_dressing": f"{ASSET_PREFIX}/stable_hope_objects/new_salad_dressing/new_salad_dressing.xml",
    "orange_juice": f"{ASSET_PREFIX}/stable_hope_objects/orange_juice/orange_juice.xml",
    "plate": f"{ASSET_PREFIX}/stable_scanned_objects/plate/plate.xml",
    "porcelain_mug": f"{ASSET_PREFIX}/turbosquid_objects/porcelain_mug/porcelain_mug.xml",
    "red_coffee_mug": f"{ASSET_PREFIX}/turbosquid_objects/red_coffee_mug/red_coffee_mug.xml",
    "study_table": f"{ASSET_PREFIX}/scenes/libero_study_base_style.xml",
    "tomato_sauce": f"{ASSET_PREFIX}/stable_hope_objects/tomato_sauce/tomato_sauce.xml",
    "white_bowl": f"{ASSET_PREFIX}/stable_scanned_objects/white_bowl/white_bowl.xml",
    "white_cabinet": f"{ASSET_PREFIX}/articulated_objects/white_cabinet.xml",
    "white_yellow_mug": f"{ASSET_PREFIX}/turbosquid_objects/white_yellow_mug/white_yellow_mug.xml",
    "wine_bottle": f"{ASSET_PREFIX}/turbosquid_objects/wine_bottle/wine_bottle.xml",
    "wine_rack": f"{ASSET_PREFIX}/turbosquid_objects/wine_rack/wine_rack.xml",
    "wooden_cabinet": f"{ASSET_PREFIX}/articulated_objects/wooden_cabinet.xml",
    "wooden_tray": f"{ASSET_PREFIX}/turbosquid_objects/wooden_tray/wooden_tray.xml",
    "wooden_two_layer_shelf": f"{ASSET_PREFIX}/turbosquid_objects/wooden_two_layer_shelf/wooden_two_layer_shelf.xml",
    "yellow_book": f"{ASSET_PREFIX}/turbosquid_objects/yellow_book/yellow_book.xml",
}

SCENE_DEFAULTS = {
    "Kitchen": {
        "table_id": "kitchen_table",
        "table_z": 0.82,
        "robot": [-0.66, 0.0, 0.82],
        "lookat": [0.0, 0.0, 0.8],
    },
    "Living_Room": {
        "table_id": "living_room_table",
        "table_z": 0.57,
        "robot": [-0.51, 0.0, 0.54],
        "lookat": [0.0, 0.0, 0.5],
    },
    "Study": {
        "table_id": "study_table",
        "table_z": 0.9,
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
    regions_block = re.search(r"\(:regions\s*(.*?)\n\s*\)\s*\n\s*\(:fixtures", text, re.S)
    if not regions_block:
        raise ValueError("Missing :regions block")

    regions: dict[str, Region] = {}
    region_text = "\n" + regions_block.group(1)
    matches = list(re.finditer(r"\n\s{6}\((\S+)\n", region_text))
    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(region_text)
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
        yaw_match = re.search(r":yaw_rotation\s*\(\s*\(\s*([-0-9.eE]+)\s+([-0-9.eE]+)\s*\)", body)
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
        init_on={item: region for item, region in re.findall(r"\(On\s+(\S+)\s+(\S+)\)", init)},
    )


def scene_kind(problem: str) -> str:
    for key in SCENE_DEFAULTS:
        if key in problem:
            return key
    raise ValueError(f"Unsupported problem kind: {problem}")


def region_position(region: Region, table_z: float) -> list[float]:
    if region.ranges is None:
        raise ValueError(f"Region on {region.target} has no ranges")
    x1, y1, x2, y2 = region.ranges
    return [round((x1 + x2) / 2, 6), round(-((y1 + y2) / 2), 6), table_z]


def region_euler(region: Region) -> list[float] | None:
    if region.yaw is None:
        return None
    yaw = sum(region.yaw) / 2
    if abs(yaw) < 1e-8:
        return None
    return [0.0, 0.0, round(math.degrees(yaw), 6)]


def item_position(item_id: str, scene: BddlScene, positions: dict[str, list[float]], table_z: float) -> list[float]:
    init_region_name = scene.init_on.get(item_id)
    if init_region_name is None:
        return [0.0, 0.0, table_z]

    for region_name, region in scene.regions.items():
        if init_region_name == f"{region.target}_{region_name}" and region.ranges is not None:
            return region_position(region, table_z)

    for suffix, offset in STATIC_REGION_OFFSETS.items():
        if init_region_name.endswith(f"_{suffix}"):
            target_id = init_region_name[: -len(f"_{suffix}")]
            base = positions.get(target_id, [0.0, 0.0, table_z])
            return [round(base[0] + offset[0], 6), round(base[1] + offset[1], 6), round(base[2] + offset[2], 6)]

    return [0.0, 0.0, table_z]


def item_euler(item_id: str, scene: BddlScene) -> list[float] | None:
    init_region_name = scene.init_on.get(item_id)
    if init_region_name is None:
        return None
    for region_name, region in scene.regions.items():
        if init_region_name == f"{region.target}_{region_name}":
            return region_euler(region)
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

    positions: dict[str, list[float]] = {}
    for item_id, _ in all_typed:
        positions[item_id] = item_position(item_id, scene, positions, table_z)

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

    emit_entity(lines, {"id": "ground", "type": "plane", "position": [0.0, 0.0, 0.0]})
    emit_entity(
        lines,
        {
            "id": "franka",
            "robot": True,
            "type": "mjcf",
            "file": "xml/franka_emika_panda/panda.xml",
            "position": defaults["robot"],
        },
    )

    for item_id, type_name in scene.fixtures:
        entity: dict[str, object] = {
            "id": item_id,
            "type": "mjcf",
            "file": TYPE_TO_FILE[type_name],
            "position": positions[item_id],
        }
        euler = item_euler(item_id, scene)
        if euler is not None:
            entity["euler"] = euler
        if type_name == "living_room_table":
            entity["position"] = [0.0, 0.0, 0.1]
            entity["euler"] = [0.0, 0.0, -90.0]
        elif type_name in {"kitchen_table", "study_table"}:
            entity["position"] = [0.0, 0.0, 0.0]
        emit_entity(lines, entity)

        if type_name == "living_room_table":
            emit_entity(
                lines,
                {
                    "id": "living_room_background",
                    "type": "mjcf",
                    "file": f"{ASSET_PREFIX}/scenes/living_room/living_room.xml",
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
        euler = item_euler(item_id, scene)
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
    parser = argparse.ArgumentParser(description="Generate Libero scene YAML files from BDDL.")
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
