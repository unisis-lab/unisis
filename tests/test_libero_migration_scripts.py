from __future__ import annotations

import py_compile
import sys
from itertools import combinations
from math import hypot
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples.synthesis.scene_yaml.libero.compare_libero_scene_layouts import (
    build_bddl_layout,
    build_yaml_layout,
    compare_layouts,
)
from examples.synthesis.scene_yaml.libero.generate_libero_scene_yamls import (
    build_yaml,
    parse_bddl,
)
from examples.synthesis.scene_yaml.libero.render_libero_visual_compare import (
    mirrored_genesis_camera_from_mujoco,
)

BDDL_ROOT = ROOT / "assets" / "libero" / "bddl_files"
SCENE_ROOT = ROOT / "examples" / "synthesis" / "scene_yaml" / "libero"
SCRIPT_ROOT = ROOT / "examples" / "synthesis" / "libero"
MIGRATED_SUITES = ("libero_90", "libero_goal", "libero_spatial")
OBJECT_PLANAR_RADII = {
    "akita_black_bowl": 0.045,
    "alphabet_soup": 0.035,
    "black_book": 0.045,
    "butter": 0.035,
    "chefmate_8_frypan": 0.07,
    "chocolate_pudding": 0.035,
    "cookies": 0.035,
    "cream_cheese": 0.035,
    "glazed_rim_porcelain_ramekin": 0.04,
    "ketchup": 0.03,
    "milk": 0.035,
    "moka_pot": 0.04,
    "new_salad_dressing": 0.035,
    "orange_juice": 0.035,
    "plate": 0.055,
    "porcelain_mug": 0.035,
    "red_coffee_mug": 0.035,
    "tomato_sauce": 0.035,
    "white_bowl": 0.045,
    "white_yellow_mug": 0.035,
    "wine_bottle": 0.025,
    "yellow_book": 0.045,
}
OBJECT_ORIGIN_XY_OFFSETS = {
    "akita_black_bowl": (0.0, -0.1),
    "new_salad_dressing": (0.0, 0.05),
}


def _bddl_paths(suite: str) -> list[Path]:
    paths = sorted((BDDL_ROOT / suite).glob("*.bddl"))
    if not paths:
        pytest.skip("Initialize the assets submodule to validate BDDL scene layouts")
    return paths


def test_generated_franka_uses_complete_asset_preset() -> None:
    scene = parse_bddl(_bddl_paths("libero_spatial")[0])
    generated = yaml.safe_load(build_yaml(scene))
    robot = next(entity for entity in generated["entities"] if entity["id"] == "franka")
    assert robot["file_preset"] == "franka"
    assert "file" not in robot


def test_remaining_libero_suites_have_script_for_each_scene_yaml() -> None:
    missing = []
    for suite in MIGRATED_SUITES:
        for scene_yaml_path in sorted((SCENE_ROOT / suite).glob("*.yaml")):
            script_path = SCRIPT_ROOT / suite / f"{scene_yaml_path.name}.py"
            if not script_path.is_file():
                missing.append(script_path.relative_to(ROOT).as_posix())

    assert missing == []


def test_remaining_libero_scripts_are_valid_python() -> None:
    for suite in MIGRATED_SUITES:
        for script_path in sorted((SCRIPT_ROOT / suite).glob("*.yaml.py")):
            py_compile.compile(str(script_path), doraise=True)


def test_remaining_libero_scene_layouts_match_bddl_originals() -> None:
    mismatches = []
    for suite in MIGRATED_SUITES:
        for bddl_path in _bddl_paths(suite):
            scene = parse_bddl(bddl_path)
            yaml_path = SCENE_ROOT / suite / bddl_path.with_suffix(".yaml").name
            diffs = compare_layouts(
                build_bddl_layout(scene),
                build_yaml_layout(yaml_path),
            )
            for diff in diffs:
                if diff.status != "ok":
                    mismatches.append(
                        {
                            "scene": bddl_path.relative_to(BDDL_ROOT).as_posix(),
                            "item": diff.item_id,
                            "dx": diff.dx,
                            "dy": diff.dy,
                            "dyaw_deg": diff.dyaw_deg,
                        }
                    )

    assert mismatches == []


def test_libero_direct_object_on_object_init_relations_are_preserved() -> None:
    mismatches = []
    for suite in MIGRATED_SUITES:
        for bddl_path in _bddl_paths(suite):
            scene = parse_bddl(bddl_path)
            type_by_id = dict(scene.fixtures + scene.objects)
            direct_on_relations = [
                (object_id, target_id)
                for object_id, target_id in scene.init_on.items()
                if target_id in type_by_id
            ]
            if not direct_on_relations:
                continue

            yaml_path = SCENE_ROOT / suite / bddl_path.with_suffix(".yaml").name
            positions = _semantic_positions(yaml_path, type_by_id)
            for object_id, target_id in direct_on_relations:
                object_pos = positions[object_id]
                target_pos = positions[target_id]
                if object_pos[:2] != target_pos[:2] or object_pos[2] <= target_pos[2]:
                    mismatches.append(
                        {
                            "scene": bddl_path.relative_to(BDDL_ROOT).as_posix(),
                            "relation": f"{object_id} on {target_id}",
                            "object_position": object_pos,
                            "target_position": target_pos,
                        }
                    )

    assert mismatches == []


def test_libero_spatial_bowl_on_ramekin_uses_stabilized_initial_pose() -> None:
    scene_path = (
        SCENE_ROOT
        / "libero_spatial"
        / "pick_up_the_black_bowl_on_the_ramekin_and_place_it_on_the_plate.yaml"
    )
    positions = _entity_positions(scene_path)

    # 9aa73a3 lowered this scene's bowl and added settling after generation.
    # The generator's nominal LIBERO stack offset is not this calibrated pose.
    assert positions["akita_black_bowl_1"][2] == 0.85
    dz = (
        positions["akita_black_bowl_1"][2]
        - positions["glazed_rim_porcelain_ramekin_1"][2]
    )
    assert round(dz, 6) == 0.049655
    scene = yaml.safe_load(scene_path.read_text(encoding="utf-8"))
    assert scene["metadata"]["pre_task_settle_steps"] == 200


def test_libero_non_stacked_objects_do_not_start_embedded() -> None:
    embedded_pairs = []
    for suite in MIGRATED_SUITES:
        for bddl_path in _bddl_paths(suite):
            scene = parse_bddl(bddl_path)
            type_by_id = dict(scene.objects)
            direct_stack_pairs = {
                tuple(sorted((object_id, target_id)))
                for object_id, target_id in scene.init_on.items()
                if target_id in dict(scene.fixtures + scene.objects)
            }
            yaml_path = SCENE_ROOT / suite / bddl_path.with_suffix(".yaml").name
            positions = _semantic_positions(yaml_path, type_by_id)

            for first_id, second_id in combinations(sorted(type_by_id), 2):
                if tuple(sorted((first_id, second_id))) in direct_stack_pairs:
                    continue
                first_pos = positions[first_id]
                second_pos = positions[second_id]
                dz = abs(first_pos[2] - second_pos[2])
                if dz >= 0.08:
                    continue

                planar_distance = hypot(
                    first_pos[0] - second_pos[0],
                    first_pos[1] - second_pos[1],
                )
                required_distance = 0.6 * (
                    OBJECT_PLANAR_RADII.get(type_by_id[first_id], 0.03)
                    + OBJECT_PLANAR_RADII.get(type_by_id[second_id], 0.03)
                )
                if planar_distance < required_distance:
                    embedded_pairs.append(
                        {
                            "scene": bddl_path.relative_to(BDDL_ROOT).as_posix(),
                            "pair": f"{first_id} / {second_id}",
                            "distance": round(planar_distance, 6),
                            "required_distance": round(required_distance, 6),
                        }
                    )

    assert embedded_pairs == []


def test_open_middle_drawer_bowl_collision_center_starts_clear_of_cream_cheese() -> (
    None
):
    positions = _entity_positions(
        SCENE_ROOT / "libero_goal" / "open_the_middle_drawer_of_the_cabinet.yaml"
    )
    bowl_pos = positions["akita_black_bowl_1"]
    cream_cheese_pos = positions["cream_cheese_1"]
    bowl_collision_center = [bowl_pos[0], bowl_pos[1] - 0.1]
    planar_distance = hypot(
        bowl_collision_center[0] - cream_cheese_pos[0],
        bowl_collision_center[1] - cream_cheese_pos[1],
    )

    assert planar_distance >= 0.06


def test_kitchen_scene3_visual_orientation_matches_libero_reference() -> None:
    entities = _entities_by_id(
        SCENE_ROOT / "libero_90" / "KITCHEN_SCENE3_put_the_frying_pan_on_the_stove.yaml"
    )

    assert "euler" not in entities["flat_stove_1"]
    assert entities["chefmate_8_frypan_1"]["euler"] == [0.0, 0.0, -90.0]
    assert "euler" not in entities["moka_pot_1"]


def test_living_room_object_origin_heights_are_relative_to_living_room_table() -> None:
    entities = _entities_by_id(
        SCENE_ROOT
        / "libero_90"
        / "LIVING_ROOM_SCENE2_pick_up_the_alphabet_soup_and_put_it_in_the_basket.yaml"
    )

    assert entities["cream_cheese_1"]["position"][2] == 0.559936


def test_study_table_regions_include_libero_workspace_offset() -> None:
    entities = _entities_by_id(
        SCENE_ROOT
        / "libero_90"
        / "STUDY_SCENE4_pick_up_the_book_in_the_middle_and_place_it_on_the_cabinet_shelf.yaml"
    )

    assert entities["wooden_two_layer_shelf_1"]["position"][:2] == [-0.2, -0.28]
    assert entities["black_book_1"]["position"][:2] == [-0.15, 0.15]


def test_libero_visual_compare_mirrors_agentview_camera_to_genesis_axes() -> None:
    camera = mirrored_genesis_camera_from_mujoco(
        xpos=(0.658613, 0.25, 1.61035),
        xmat=(
            (-0.0, -0.628266, 0.777998),
            (1.0, 0.0, 0.0),
            (-0.0, 0.777998, 0.628266),
        ),
        fovy=45.0,
    )

    assert camera["pos"] == [0.658613, -0.25, 1.61035]
    assert camera["lookat"] == [-0.119385, -0.25, 0.982084]
    assert camera["up"] == [-0.628266, -0.0, 0.777998]
    assert camera["fov"] == 45.0


def test_study_desk_caddy_faces_agentview_after_mirroring() -> None:
    entities = _entities_by_id(
        SCENE_ROOT
        / "libero_90"
        / "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy.yaml"
    )

    assert entities["desk_caddy_1"]["file"].endswith(
        "desk_caddy_genesis_mirror_y_unisis_visual.xml"
    )
    assert entities["desk_caddy_1"]["euler"] == [0.0, 0.0, 180.0]


def _semantic_positions(
    scene_yaml_path: Path,
    type_by_id: dict[str, str],
) -> dict[str, list[float]]:
    positions = _entity_positions(scene_yaml_path)
    return {
        entity_id: _semantic_position(position, type_by_id.get(entity_id, ""))
        for entity_id, position in positions.items()
    }


def _semantic_position(position: list[float], type_name: str) -> list[float]:
    x_offset, y_offset = OBJECT_ORIGIN_XY_OFFSETS.get(type_name, (0.0, 0.0))
    return [
        round(position[0] + x_offset, 6),
        round(position[1] + y_offset, 6),
        position[2],
    ]


def _entity_positions(scene_yaml_path: Path) -> dict[str, list[float]]:
    return {
        entity_id: entity["position"]
        for entity_id, entity in _entities_by_id(scene_yaml_path).items()
        if "position" in entity
    }


def _entities_by_id(scene_yaml_path: Path) -> dict[str, dict[str, object]]:
    with scene_yaml_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return {
        str(entity["id"]): entity
        for entity in raw.get("entities", [])
        if isinstance(entity, dict) and "id" in entity and "position" in entity
    }
