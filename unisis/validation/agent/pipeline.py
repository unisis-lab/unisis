"""Two-round LLM: plan JSON -> bundle JSON; stderr logs full prompts and raw replies when verbose."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Optional

try:
    import yaml  # type: ignore
except Exception:  # pragma: no cover
    yaml = None

from unisis.utils.llm_client import chat_completion_raw, parse_json_object
from unisis.utils.llm_config import LLMConfig
from unisis.validation.agent import asset_library
from unisis.validation.agent.dedup import (
    find_too_close_catalog_line,
    task_name_taken,
)
from unisis.validation.agent.prompts import (
    SYSTEM_BUNDLE,
    SYSTEM_PLAN,
    user_bundle,
    user_plan,
)
from unisis.validation.agent.scene_contract import validate_llm_scene_contract
from unisis.validation.ontology import ALL_KINDS, normalize_ontology_inputs
from unisis.validation.spec import SceneSpec, load_bundle, task_from_dict
from unisis.validation.subtemplate_registry import (
    filter_by_ontology,
    format_for_prompt,
    load_all,
)
from unisis.validation.task_catalog import (
    BundleTaskEntry,
    catalog_task_definition_lines,
    existing_task_names,
    filter_entries_for_ontology,
    format_entries_for_prompt,
    format_full_catalog_for_dedup,
    load_bundle_entry,
    scan_bundle_directory,
)

_MAX_PLAN_ATTEMPTS = 4
_MAX_BUNDLE_ATTEMPTS = 10


def ontology_tag_subdir(kinds: list[str]) -> str:
    """Folder name under bundles/: one tag, or ``A+B+...`` in REQUEST order (canonical kinds)."""
    return "+".join(kinds)


def _sanitize_bundle_yaml_filename(raw: str) -> str:
    """LLM-chosen basename only; must end with .yaml."""
    s = (raw or "").strip()
    if not s:
        raise ValueError("bundle_yaml_filename must be non-empty.")
    if any(c in s for c in "/\\"):
        raise ValueError("bundle_yaml_filename must be a basename only (no path separators).")
    if s.startswith("."):
        raise ValueError("bundle_yaml_filename must not start with '.'.")
    if not s.endswith(".yaml"):
        if s.endswith(".yml"):
            s = s[:-4] + ".yaml"
        else:
            s = s + ".yaml"
    stem = s[:-5]
    if not stem:
        raise ValueError("bundle_yaml_filename: empty stem before .yaml")
    if not re.match(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]*\.yaml$", s):
        raise ValueError(
            "bundle_yaml_filename: single basename, letters/digits/._-, must end with .yaml "
            "(e.g. franka_soft_cup_lift.yaml)."
        )
    return s


def _resolve_bundle_output_path(bundles_dir: Path, kinds: list[str], bundle_yaml_filename: str) -> Path:
    """``bundles_dir / <ontology_subdir> / <filename>``; creates subdir; avoids overwrite."""
    subdir = (bundles_dir / ontology_tag_subdir(kinds)).resolve()
    subdir.mkdir(parents=True, exist_ok=True)
    name = _sanitize_bundle_yaml_filename(bundle_yaml_filename)
    out = (subdir / name).resolve()
    if not out.exists():
        return out
    stem = Path(name).stem
    for i in range(2, 10_000):
        alt = (subdir / f"{stem}_{i}.yaml").resolve()
        if not alt.exists():
            return alt
    raise RuntimeError("Could not allocate a unique bundle filename in ontology subdir.")


def _verbose_flag(explicit: Optional[bool]) -> bool:
    if explicit is not None:
        return explicit
    return os.environ.get("UNISIS_AGENT_VERBOSE", "").lower() in ("1", "true", "yes")


def _log(verbose: bool, title: str, system: str, user: str, raw: str, parsed: Any = None) -> None:
    if not verbose:
        return
    sep = "=" * 72
    print(f"\n{sep}\n{title}\n{sep}", file=sys.stderr)
    print("--- SYSTEM ---", file=sys.stderr)
    print(system, file=sys.stderr)
    print("--- USER ---", file=sys.stderr)
    print(user, file=sys.stderr)
    print("--- RAW RESPONSE ---", file=sys.stderr)
    print(raw, file=sys.stderr)
    if parsed is not None:
        print("--- PARSED JSON ---", file=sys.stderr)
        try:
            print(json.dumps(parsed, ensure_ascii=False, indent=2), file=sys.stderr)
        except TypeError:
            print(str(parsed), file=sys.stderr)
    print(sep + "\n", file=sys.stderr)


def _validate_task_description_against_plan(task: dict[str, Any], plan: dict[str, Any]) -> None:
    """Ensure YAML carries a real scenario narrative, not boilerplate (task_definition alone is not enough)."""
    desc = str(task.get("description", "")).strip()
    if len(desc) < 120:
        raise ValueError(
            "task.description must be at least 120 characters: multi-sentence scenario prose that "
            "includes manipulable object, hazards, layout, and why this task is distinct (see SYSTEM_BUNDLE)."
        )
    low = desc.lower()
    if low in ("notes.", "notes", "n/a", "tbd", "todo", "description"):
        raise ValueError("task.description must not be a placeholder token.")
    moc = str(plan.get("manipulable_object_concept", "")).strip().lower()
    diff = str(plan.get("differentiation", "")).strip().lower()
    # Loose check: key content words from plan should appear (synonyms ok for a few misses)
    def _coverage(fragment: str, text: str, *, min_hits: int) -> bool:
        if len(fragment) < 12:
            return True
        words = {w for w in re.findall(r"[a-z0-9]+", fragment) if len(w) > 2}
        words -= {
            "the",
            "and",
            "for",
            "with",
            "from",
            "this",
            "that",
            "one",
            "not",
            "any",
            "row",
        }
        if len(words) < 2:
            return True
        hits = sum(1 for w in words if w in text)
        return hits >= min_hits

    if not _coverage(moc, low, min_hits=2):
        raise ValueError(
            "task.description must clearly reflect PLAN.manipulable_object_concept (same domain words)."
        )
    if not _coverage(diff, low, min_hits=2):
        raise ValueError(
            "task.description must clearly reflect PLAN.differentiation (why this scenario is not redundant)."
        )


def _validate_scene_structure(scene: dict[str, Any], task: dict[str, Any]) -> None:
    ent = scene.get("entities")
    if not isinstance(ent, list) or len(ent) < 1:
        raise ValueError(
            "scene.entities must be a non-empty list; do not flatten entities as scene keys."
        )
    ids: set[str] = set()
    for e in ent:
        if not isinstance(e, dict) or not e.get("id"):
            raise ValueError("each scene.entities[] item must be a dict with id")
        ids.add(str(e["id"]))
    tid = task.get("tracked_entity_id")
    if tid and str(tid) not in ids:
        raise ValueError(
            f"tracked_entity_id {tid!r} not found in scene.entities ids {sorted(ids)}"
        )
    allow = task.get("tracked_entity_allowlist")
    if isinstance(allow, list):
        for a in allow:
            if str(a) not in ids:
                raise ValueError(
                    f"tracked_entity_allowlist entry {a!r} not in scene.entities ids"
                )
    sens = scene.get("sensors")
    if not isinstance(sens, list) or len(sens) < 1:
        raise ValueError("scene.sensors must be a non-empty tactile list.")


class ValidationScenarioAgent:
    """Ontology-filtered catalog + two LLM rounds -> YAML bundle."""

    def __init__(
        self,
        *,
        bundles_dir: Path,
        llm_config: LLMConfig,
    ):
        self.bundles_dir = bundles_dir.resolve()
        self.llm_config = llm_config

    def generate_bundle(
        self,
        ontology_tokens: list[str],
        *,
        output_path: Optional[Path] = None,
        extra_instruction: str = "",
        verbose: Optional[bool] = None,
    ) -> Path:
        if yaml is None:
            raise RuntimeError("PyYAML required")
        vb = _verbose_flag(verbose)
        kinds = normalize_ontology_inputs(ontology_tokens)
        for k in kinds:
            if k not in ALL_KINDS:
                raise ValueError(f"Unknown ontology kind: {k}")

        catalog_all = scan_bundle_directory(self.bundles_dir)
        explicit_out = output_path is not None
        if explicit_out:
            output_path = output_path.resolve()
            # Dedup against every other bundle; allow overwriting same output file name in catalog
            catalog_forbidden = [e for e in catalog_all if e.path.resolve() != output_path.resolve()]

            full_catalog_text = format_full_catalog_for_dedup(
                catalog_forbidden, bundle_root=self.bundles_dir
            )
            td_lines = catalog_task_definition_lines(catalog_forbidden)
            taken_names = existing_task_names(catalog_forbidden)
            # If overwriting an existing YAML, treat its old task as forbidden too.
            if output_path.is_file():
                try:
                    old_ent = load_bundle_entry(output_path)
                except Exception:
                    old_ent = None
                if isinstance(old_ent, BundleTaskEntry):
                    if old_ent.task_definition:
                        td_lines.append(old_ent.task_definition.strip())
                    taken_names.add(old_ent.task_name)
        else:
            output_path = None  # set after plan (AI filename + ontology subdir)
            catalog_forbidden = list(catalog_all)
            full_catalog_text = format_full_catalog_for_dedup(
                catalog_forbidden, bundle_root=self.bundles_dir
            )
            td_lines = catalog_task_definition_lines(catalog_forbidden)
            taken_names = existing_task_names(catalog_forbidden)

        filtered = filter_entries_for_ontology(catalog_all, kinds)
        filtered_text = format_entries_for_prompt(filtered, bundle_root=self.bundles_dir)

        subs = filter_by_ontology(load_all(), kinds)
        sub_text = format_for_prompt(subs)
        assets = asset_library.list_glb_basenames(self.bundles_dir.parent / "assets")
        asset_text = ", ".join(assets)
        forbidden_names_str = ", ".join(sorted(taken_names)) if taken_names else "(none)"
        ontology_subdir = ontology_tag_subdir(kinds)

        plan: dict[str, Any] | None = None
        last_plan_err = ""
        for attempt in range(_MAX_PLAN_ATTEMPTS):
            u = user_plan(
                ontology_kinds=kinds,
                ontology_subdir=ontology_subdir,
                forbidden_catalog_text=full_catalog_text,
                forbidden_task_names=forbidden_names_str,
                subtemplate_excerpt=sub_text,
                extra_instruction=extra_instruction,
                validation_error=last_plan_err,
            )
            raw = chat_completion_raw(
                config=self.llm_config,
                system=SYSTEM_PLAN,
                user=u,
                temperature=0.25 if attempt == 0 else 0.15,
            )
            try:
                p = parse_json_object(raw)
            except Exception as e:
                last_plan_err = f"JSON parse: {e}"
                _log(vb, f"LLM round 1 PLAN (attempt {attempt + 1}) — PARSE FAILED", SYSTEM_PLAN, u, raw)
                if attempt + 1 >= _MAX_PLAN_ATTEMPTS:
                    raise RuntimeError(last_plan_err) from e
                continue

            _log(vb, f"LLM round 1 PLAN (attempt {attempt + 1})", SYSTEM_PLAN, u, raw, p)

            req = (
                "task_definition",
                "task_name",
                "subtemplate_id",
                "differentiation",
                "manipulable_object_concept",
                "bundle_yaml_filename",
            )
            missing = [k for k in req if not str(p.get(k, "")).strip()]
            if missing:
                last_plan_err = f"Missing keys: {missing}"
                if attempt + 1 >= _MAX_PLAN_ATTEMPTS:
                    raise ValueError(last_plan_err)
                continue

            try:
                byf = _sanitize_bundle_yaml_filename(str(p["bundle_yaml_filename"]))
            except ValueError as e:
                last_plan_err = str(e)
                if attempt + 1 >= _MAX_PLAN_ATTEMPTS:
                    raise ValueError(last_plan_err) from e
                continue

            p = {**p, "bundle_yaml_filename": byf}

            td = str(p["task_definition"]).strip()
            tn = str(p["task_name"]).strip()
            if task_name_taken(tn, taken_names):
                last_plan_err = f"task_name {tn!r} already in FORBIDDEN_TASK_NAMES"
                if attempt + 1 >= _MAX_PLAN_ATTEMPTS:
                    raise ValueError(last_plan_err)
                continue

            close = find_too_close_catalog_line(td, td_lines, threshold=0.34)
            if close is not None:
                last_plan_err = (
                    f"task_definition too close to existing catalog line (token overlap). "
                    f"Conflicts with: {close!r}"
                )
                if attempt + 1 >= _MAX_PLAN_ATTEMPTS:
                    raise ValueError(last_plan_err)
                continue

            plan = p
            break

        if plan is None:
            raise RuntimeError("Plan phase failed")

        if not explicit_out:
            output_path = _resolve_bundle_output_path(
                self.bundles_dir, kinds, str(plan["bundle_yaml_filename"])
            )

        bundle: dict[str, Any] | None = None
        last_b_err = ""
        for attempt in range(_MAX_BUNDLE_ATTEMPTS):
            ub = user_bundle(
                plan=plan,
                ontology_kinds=kinds,
                ontology_subdir=ontology_subdir,
                filtered_catalog_excerpt=filtered_text,
                subtemplate_excerpt=sub_text,
                asset_list=asset_text,
                extra_instruction=extra_instruction,
                validation_error=last_b_err,
            )
            raw_b = chat_completion_raw(
                config=self.llm_config,
                system=SYSTEM_BUNDLE,
                user=ub,
                temperature=0.2 if attempt == 0 else 0.1,
            )
            try:
                data = parse_json_object(raw_b)
            except Exception as e:
                last_b_err = f"JSON parse: {e}"
                _log(
                    vb,
                    f"LLM round 2 BUNDLE (attempt {attempt + 1}) — PARSE FAILED",
                    SYSTEM_BUNDLE,
                    ub,
                    raw_b,
                )
                if attempt + 1 >= _MAX_BUNDLE_ATTEMPTS:
                    raise RuntimeError(last_b_err) from e
                continue

            _log(vb, f"LLM round 2 BUNDLE (attempt {attempt + 1})", SYSTEM_BUNDLE, ub, raw_b, data)

            try:
                bdoc = self._coerce_bundle_doc(data)
                task = bdoc["task"]
                task.setdefault("ontology_tags", kinds)
                if str(task.get("task_definition", "")).strip() != str(plan["task_definition"]).strip():
                    raise ValueError(
                        "task.task_definition must match PLAN task_definition exactly (verbatim)."
                    )
                if str(task.get("name", "")).strip() != str(plan["task_name"]).strip():
                    raise ValueError("task.name must match PLAN task_name exactly.")
                _validate_task_description_against_plan(task, plan)
                task_from_dict(task, default_name=str(task.get("name", "task")))
                validate_llm_scene_contract(bdoc["scene"])
                SceneSpec(raw=dict(bdoc["scene"]))
                _validate_scene_structure(bdoc["scene"], task)
                bundle = {"schema": bdoc["schema"], "scene": bdoc["scene"], "task": task}
                break
            except Exception as e:
                last_b_err = f"{type(e).__name__}: {e}"
                if attempt + 1 >= _MAX_BUNDLE_ATTEMPTS:
                    raise RuntimeError(
                        f"Bundle validation failed after {_MAX_BUNDLE_ATTEMPTS} attempts: {last_b_err}"
                    ) from e

        assert bundle is not None
        output_path.parent.mkdir(parents=True, exist_ok=True)
        header = (
            f"# Generated by ValidationScenarioAgent (2-round LLM, ontology={list(kinds)}).\n"
            f"# Review thresholds and meshes before merge.\n"
        )
        body = yaml.safe_dump(
            bundle,
            allow_unicode=True,
            default_flow_style=False,
            sort_keys=False,
        )
        with open(output_path.with_suffix(".tmp.yaml"), "w", encoding="utf-8") as f:
            f.write(header)
            f.write(body)
        tmp_path = output_path.with_suffix(".tmp.yaml")
        try:
            _s, t = load_bundle(tmp_path)
            if not t.name:
                raise RuntimeError("Generated task missing name")
            os.replace(tmp_path, output_path)
        except Exception:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        return output_path

    @staticmethod
    def _coerce_bundle_doc(data: dict[str, Any]) -> dict[str, Any]:
        if "bundle" not in data:
            raise ValueError("JSON must contain top-level key 'bundle' (round 2 output).")
        b = data["bundle"]
        if not isinstance(b, dict):
            raise ValueError("'bundle' must be an object")
        if b.get("schema") != "unisis.validation/v1":
            b["schema"] = "unisis.validation/v1"
        if "scene" not in b or "task" not in b:
            raise ValueError("bundle must contain scene and task")
        return {"schema": b["schema"], "scene": b["scene"], "task": b["task"]}
