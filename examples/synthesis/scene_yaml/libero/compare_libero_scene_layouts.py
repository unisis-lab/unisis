from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.synthesis.scene_yaml.libero.generate_libero_scene_yamls import (
    BddlScene,
    build_positions,
    item_euler,
    parse_bddl,
    scene_kind,
)

BDDL_ROOT = REPO_ROOT / "assets" / "libero" / "bddl_files"
YAML_ROOT = REPO_ROOT / "examples" / "synthesis" / "scene_yaml" / "libero"
OUTPUT_ROOT = REPO_ROOT / "output" / "libero_scene_layout_compare"


@dataclass(frozen=True)
class LayoutItem:
    item_id: str
    kind: str
    x: float
    y: float
    yaw_deg: float | None


@dataclass(frozen=True)
class LayoutDiff:
    item_id: str
    dx: float
    dy: float
    dyaw_deg: float | None
    status: str


def build_bddl_layout(scene: BddlScene) -> list[LayoutItem]:
    table_z = _table_z(scene)
    kind_name = scene_kind(scene.problem)
    typed_items = scene.fixtures + scene.objects
    positions = build_positions(scene, typed_items, table_z, kind_name)
    fixture_ids = {item_id for item_id, _ in scene.fixtures}
    items = []
    for item_id, kind in typed_items:
        position = positions[item_id]
        items.append(
            LayoutItem(
                item_id=item_id,
                kind=kind,
                x=position[0],
                y=-position[1],
                yaw_deg=_euler_yaw(item_euler(item_id, kind, scene, is_fixture=item_id in fixture_ids)),
            )
        )
    return items


def build_yaml_layout(yaml_path: Path) -> list[LayoutItem]:
    with yaml_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    items = []
    for entity in raw.get("entities", []):
        if entity.get("id") in {"ground", "franka", "living_room_background", "wall_rear"}:
            continue
        position = entity.get("position")
        if not isinstance(position, list) or len(position) < 2:
            continue
        euler = entity.get("euler")
        yaw = None
        if isinstance(euler, list) and len(euler) >= 3:
            yaw = _normalize_angle_deg(float(euler[2]))
        items.append(
            LayoutItem(
                item_id=str(entity["id"]),
                kind=_kind_from_file(str(entity.get("file", ""))),
                x=float(position[0]),
                y=-float(position[1]),
                yaw_deg=yaw,
            )
        )
    return items


def compare_layouts(
    bddl_items: list[LayoutItem],
    yaml_items: list[LayoutItem],
    *,
    pos_tol: float = 1e-5,
    yaw_tol: float = 1e-3,
) -> list[LayoutDiff]:
    yaml_by_id = {item.item_id: item for item in yaml_items}
    diffs = []
    for item in bddl_items:
        other = yaml_by_id.get(item.item_id)
        if other is None:
            diffs.append(LayoutDiff(item.item_id, math.inf, math.inf, None, "missing"))
            continue
        dx = other.x - item.x
        dy = other.y - item.y
        dyaw = None
        yaw_ok = True
        if item.yaw_deg is not None or other.yaw_deg is not None:
            dyaw = _angle_delta_deg(other.yaw_deg or 0.0, item.yaw_deg or 0.0)
            yaw_ok = abs(dyaw) <= yaw_tol
        pos_ok = abs(dx) <= pos_tol and abs(dy) <= pos_tol
        diffs.append(
            LayoutDiff(
                item_id=item.item_id,
                dx=round(dx, 6),
                dy=round(dy, 6),
                dyaw_deg=None if dyaw is None else round(dyaw, 6),
                status="ok" if pos_ok and yaw_ok else "mismatch",
            )
        )
    return diffs


def render_comparison(
    bddl_items: list[LayoutItem],
    yaml_items: list[LayoutItem],
    diffs: list[LayoutDiff],
    output_path: Path,
    *,
    title: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    size = (1400, 800)
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    draw.text((20, 20), title, fill=(0, 0, 0), font=font)
    draw.text((180, 58), "BDDL original layout", fill=(0, 0, 0), font=font)
    draw.text((880, 58), "YAML layout converted back to LIBERO axes", fill=(0, 0, 0), font=font)
    _draw_panel(draw, bddl_items, x0=40, y0=90, width=620, height=650, mismatch_ids=set(), font=font)
    mismatch_ids = {diff.item_id for diff in diffs if diff.status != "ok"}
    _draw_panel(draw, yaml_items, x0=740, y0=90, width=620, height=650, mismatch_ids=mismatch_ids, font=font)
    image.save(output_path)


def compare_scene(bddl_path: Path, yaml_path: Path, output_dir: Path) -> dict[str, object]:
    scene = parse_bddl(bddl_path)
    bddl_items = build_bddl_layout(scene)
    yaml_items = build_yaml_layout(yaml_path)
    diffs = compare_layouts(bddl_items, yaml_items)
    stem = yaml_path.with_suffix("").name
    image_path = output_dir / f"{stem}.png"
    render_comparison(
        bddl_items,
        yaml_items,
        diffs,
        image_path,
        title=f"{bddl_path.parent.name}/{bddl_path.name}",
    )
    return {
        "scene": bddl_path.name,
        "suite": bddl_path.parent.name,
        "image": str(image_path),
        "diffs": [asdict(diff) for diff in diffs],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Render BDDL-vs-YAML Libero layout comparisons.")
    parser.add_argument("--suite", required=True)
    parser.add_argument("--scene", help="Optional scene filename without or with .bddl/.yaml suffix.")
    parser.add_argument("--yaml-root", type=Path, default=YAML_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()

    bddl_dir = BDDL_ROOT / args.suite
    yaml_dir = args.yaml_root / args.suite
    if args.scene:
        stem = Path(args.scene).stem
        bddl_paths = [bddl_dir / f"{stem}.bddl"]
    else:
        bddl_paths = sorted(bddl_dir.glob("*.bddl"))

    reports = []
    for bddl_path in bddl_paths:
        yaml_path = yaml_dir / bddl_path.with_suffix(".yaml").name
        reports.append(compare_scene(bddl_path, yaml_path, args.output_dir / args.suite))

    report_path = args.output_dir / args.suite / "layout_report.json"
    report_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    mismatch_count = sum(
        1
        for report in reports
        for diff in report["diffs"]
        if diff["status"] != "ok"
    )
    print(f"wrote {len(reports)} comparisons to {args.output_dir / args.suite}")
    print(f"mismatches: {mismatch_count}")


def _draw_panel(
    draw: ImageDraw.ImageDraw,
    items: list[LayoutItem],
    *,
    x0: int,
    y0: int,
    width: int,
    height: int,
    mismatch_ids: set[str],
    font: ImageFont.ImageFont,
) -> None:
    draw.rectangle((x0, y0, x0 + width, y0 + height), outline=(40, 40, 40), width=2)
    xs = [item.x for item in items] or [0.0]
    ys = [item.y for item in items] or [0.0]
    pad = 0.12
    min_x, max_x = min(xs) - pad, max(xs) + pad
    min_y, max_y = min(ys) - pad, max(ys) + pad

    def project(x: float, y: float) -> tuple[float, float]:
        px = x0 + 30 + (x - min_x) / max(max_x - min_x, 1e-6) * (width - 60)
        py = y0 + height - 30 - (y - min_y) / max(max_y - min_y, 1e-6) * (height - 60)
        return px, py

    draw.line((*project(min_x, 0.0), *project(max_x, 0.0)), fill=(220, 220, 220))
    draw.line((*project(0.0, min_y), *project(0.0, max_y)), fill=(220, 220, 220))
    for item in items:
        px, py = project(item.x, item.y)
        color = (210, 40, 40) if item.item_id in mismatch_ids else (25, 95, 180)
        draw.ellipse((px - 6, py - 6, px + 6, py + 6), fill=color)
        if item.yaw_deg is not None:
            rad = math.radians(item.yaw_deg)
            ex = px + math.cos(rad) * 30
            ey = py - math.sin(rad) * 30
            draw.line((px, py, ex, ey), fill=color, width=3)
            draw.ellipse((ex - 3, ey - 3, ex + 3, ey + 3), fill=color)
        draw.text((px + 8, py - 8), item.item_id, fill=color, font=font)


def _table_z(scene: BddlScene) -> float:
    problem = scene.problem
    if "Living_Room" in problem:
        return 0.57
    if "Study" in problem:
        return 0.9
    return 0.82


def _euler_yaw(euler: list[float] | None) -> float | None:
    if euler is None or len(euler) < 3:
        return None
    return _normalize_angle_deg(float(euler[2]))


def _kind_from_file(file_path: str) -> str:
    if not file_path:
        return ""
    return Path(file_path).with_suffix("").name


def _normalize_angle_deg(angle: float) -> float:
    return ((angle + 180.0) % 360.0) - 180.0


def _angle_delta_deg(actual: float, expected: float) -> float:
    return _normalize_angle_deg(actual - expected)


if __name__ == "__main__":
    main()
