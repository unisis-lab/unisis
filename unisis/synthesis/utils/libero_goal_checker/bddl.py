from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .goal import GoalPredicate, flatten_goal_predicates, parse_goal_expression

REPO_ROOT = Path(__file__).resolve().parents[4]


@dataclass(frozen=True, slots=True)
class LiberoRegion:
    name: str
    target: str
    full_name: str
    ranges: tuple[float, float, float, float] | None = None
    yaw: tuple[float, float] | None = None


@dataclass(frozen=True, slots=True)
class LiberoBddlProblem:
    path: Path | None
    problem_name: str | None
    language: str | None
    goal: str
    goal_state: tuple[GoalPredicate, ...]
    regions: dict[str, LiberoRegion]
    fixtures: dict[str, str]
    objects: dict[str, str]
    obj_of_interest: tuple[str, ...]

    @property
    def object_types(self) -> dict[str, str]:
        merged = dict(self.fixtures)
        merged.update(self.objects)
        return merged

    def region(self, name: str) -> LiberoRegion | None:
        region = self.regions.get(name)
        if region is not None:
            return region

        split_region = self.split_region_name(name)
        if split_region is None:
            return None
        target, region_name = split_region
        return LiberoRegion(
            name=region_name,
            target=target,
            full_name=name,
        )

    def split_region_name(self, name: str) -> tuple[str, str] | None:
        for object_id in sorted(self.object_types, key=len, reverse=True):
            prefix = f"{object_id}_"
            if name.startswith(prefix):
                return object_id, name.removeprefix(prefix)
        return None


def load_bddl_problem(path: str | Path) -> LiberoBddlProblem:
    resolved = resolve_bddl_path(path)
    return parse_bddl_text(resolved.read_text(encoding="utf-8"), path=resolved)


def parse_bddl_text(text: str, *, path: str | Path | None = None) -> LiberoBddlProblem:
    problem_match = re.search(r"\(problem\s+([^)]+)\)", text)
    language_match = re.search(r"\(:language\s+(.+?)\)", text)
    goal = _extract_goal(text)
    goal_expr = parse_goal_expression(goal)
    return LiberoBddlProblem(
        path=None if path is None else Path(path),
        problem_name=problem_match.group(1) if problem_match else None,
        language=language_match.group(1).strip() if language_match else None,
        goal=goal,
        goal_state=flatten_goal_predicates(goal_expr),
        regions=_parse_regions(text),
        fixtures=dict(_parse_typed_block(text, "fixtures")),
        objects=dict(_parse_typed_block(text, "objects")),
        obj_of_interest=tuple(_parse_obj_of_interest(text)),
    )


def load_scene_yaml_metadata(path: str | Path) -> dict[str, Any]:
    scene_path = Path(path).expanduser().resolve()
    with scene_path.open("r", encoding="utf-8") as file:
        doc = yaml.safe_load(file)
    if not isinstance(doc, dict):
        raise ValueError(f"Scene YAML {scene_path} must contain a mapping.")
    scene = doc.get("scene", doc)
    if not isinstance(scene, dict):
        raise ValueError(f"Scene YAML {scene_path} scene block must be a mapping.")
    metadata = scene.get("metadata") or {}
    if not isinstance(metadata, dict):
        raise ValueError(f"Scene YAML {scene_path} metadata must be a mapping.")
    return dict(metadata)


def problem_from_scene_yaml(path: str | Path) -> LiberoBddlProblem:
    scene_path = Path(path).expanduser().resolve()
    metadata = load_scene_yaml_metadata(scene_path)
    goal = metadata.get("goal")
    source_bddl = metadata.get("source_bddl")

    if source_bddl is not None:
        bddl_path = resolve_bddl_path(source_bddl, base_dir=scene_path.parent)
        return load_bddl_problem(bddl_path)

    if goal is None:
        raise ValueError(f"Scene YAML {scene_path} does not contain metadata.goal.")

    goal_text = str(goal)
    goal_expr = parse_goal_expression(goal_text)
    return LiberoBddlProblem(
        path=None,
        problem_name=None,
        language=None
        if metadata.get("language") is None
        else str(metadata["language"]),
        goal=goal_text,
        goal_state=flatten_goal_predicates(goal_expr),
        regions={},
        fixtures={str(item): "" for item in metadata.get("fixture_ids", []) or []},
        objects={str(item): "" for item in metadata.get("object_ids", []) or []},
        obj_of_interest=(),
    )


def problem_from_goal(
    goal: str, *, bddl_file: str | Path | None = None
) -> LiberoBddlProblem:
    if bddl_file is not None:
        base_problem = load_bddl_problem(bddl_file)
        goal_expr = parse_goal_expression(goal)
        return LiberoBddlProblem(
            path=base_problem.path,
            problem_name=base_problem.problem_name,
            language=base_problem.language,
            goal=goal,
            goal_state=flatten_goal_predicates(goal_expr),
            regions=base_problem.regions,
            fixtures=base_problem.fixtures,
            objects=base_problem.objects,
            obj_of_interest=base_problem.obj_of_interest,
        )

    goal_expr = parse_goal_expression(goal)
    return LiberoBddlProblem(
        path=None,
        problem_name=None,
        language=None,
        goal=goal,
        goal_state=flatten_goal_predicates(goal_expr),
        regions={},
        fixtures={},
        objects={},
        obj_of_interest=(),
    )


def resolve_bddl_path(
    path: str | Path,
    *,
    base_dir: str | Path | None = None,
) -> Path:
    raw = Path(str(path)).expanduser()
    candidates: list[Path] = []
    if raw.is_absolute():
        candidates.append(raw)
    else:
        if base_dir is not None:
            candidates.append(Path(base_dir).expanduser().resolve() / raw)
        candidates.append(REPO_ROOT / raw)

    parts = raw.parts
    if "bddl_files" in parts:
        index = parts.index("bddl_files")
        suffix = Path(*parts[index + 1 :])
        candidates.append(REPO_ROOT / "assets" / "libero" / "bddl_files" / suffix)

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()

    attempted = ", ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(f"Could not resolve LIBERO BDDL path {path!r}: {attempted}")


def _extract_goal(text: str) -> str:
    match = re.search(r"\(:goal\s*(.*?)\n\s*\)\s*\n\s*\)", text, re.S)
    if not match:
        raise ValueError("BDDL text does not contain a supported :goal block.")
    return match.group(1).strip()


def _parse_typed_block(text: str, block_name: str) -> list[tuple[str, str]]:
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


def _parse_regions(text: str) -> dict[str, LiberoRegion]:
    block = re.search(r"\(:regions\s*(.*?)\n\s*\)\s*\n\s*\(:fixtures", text, re.S)
    if not block:
        return {}

    regions: dict[str, LiberoRegion] = {}
    region_text = "\n" + block.group(1)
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
            raise ValueError(f"Missing target for LIBERO region {name!r}.")
        target = target_match.group(1)

        ranges = None
        range_match = re.search(r"\(([-0-9.eE\s]+)\)", body)
        if range_match and ":ranges" in body:
            values = tuple(float(value) for value in range_match.group(1).split())
            if len(values) != 4:
                raise ValueError(
                    f"Invalid ranges for LIBERO region {name!r}: {values!r}"
                )
            ranges = values

        yaw = None
        yaw_match = re.search(
            r":yaw_rotation\s*\(\s*\(\s*([-0-9.eE]+)\s+([-0-9.eE]+)\s*\)",
            body,
        )
        if yaw_match:
            yaw = (float(yaw_match.group(1)), float(yaw_match.group(2)))

        full_name = f"{target}_{name}"
        regions[full_name] = LiberoRegion(
            name=name,
            target=target,
            full_name=full_name,
            ranges=ranges,
            yaw=yaw,
        )
    return regions


def _parse_obj_of_interest(text: str) -> list[str]:
    block = re.search(r"\(:obj_of_interest\s*(.*?)\n\s*\)", text, re.S)
    if not block:
        return []
    return [line.strip() for line in block.group(1).splitlines() if line.strip()]
