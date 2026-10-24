"""Universal RealSense Franka teleop entry: load any LIBERO synthesis scene YAML.

Keeps the existing teleop loop (UDP/synthetic, keyboard, gesture grasp, success
auto-reset). Scene geometry comes from the YAML; goal check uses the same YAML.
Does not delete or replace per-task scene .py files.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

_LIBERO_DIR = Path(__file__).resolve().parent
_TELEOP_DIR = _LIBERO_DIR.parent
_PROJECT_ROOT = _TELEOP_DIR.parents[2]
_SYNTHESIS_LIBERO_YAML = (
    _PROJECT_ROOT / "examples" / "synthesis" / "scene_yaml" / "libero"
)
for _p in (_TELEOP_DIR, _LIBERO_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from realsense_franka_genesis import run  # noqa: E402
from libero_common import libero_teleop_anchors  # noqa: E402
from unisis import Unisis  # noqa: E402
from unisis.validation.scene import _resolve_entity_mesh_file  # noqa: E402
from unisis.validation.scene_position import (  # noqa: E402
    resolve_position_in_entity_config,
)

PANDA_ARM_JOINTS = (
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "joint6",
    "joint7",
)
PANDA_FINGER_JOINTS = ("finger_joint1", "finger_joint2")
PANDA_EE_CANDIDATES = ("hand", "link7")
_YAML_ONLY_KEYS = frozenset(
    {
        "robot",
        "robot_adapter",
        "robot_adapter_kwargs",
        "initial_joints",
        "joint_positions",
    }
)


def resolve_scene_yaml(scene: str) -> Path:
    path = Path(scene).expanduser()
    if path.is_file():
        return path.resolve()
    if not path.suffix:
        path = path.with_suffix(".yaml")
    if path.is_file():
        return path.resolve()
    matches = sorted(_SYNTHESIS_LIBERO_YAML.rglob(path.name))
    if not matches:
        raise FileNotFoundError(
            f"No scene YAML matched {scene!r} under {_SYNTHESIS_LIBERO_YAML}"
        )
    if len(matches) > 1:
        joined = "\n".join(f"  - {m}" for m in matches)
        raise RuntimeError(f"Ambiguous scene {scene!r}:\n{joined}")
    return matches[0].resolve()


def _load_doc(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Scene YAML root must be a mapping: {path}")
    if "scene" in raw and isinstance(raw["scene"], dict):
        scene = dict(raw["scene"])
        if scene.get("metadata") is None and raw.get("metadata") is not None:
            scene["metadata"] = raw["metadata"]
        if scene.get("camera") is None and raw.get("camera") is not None:
            scene["camera"] = raw["camera"]
        return scene
    return raw


def _resolve_entity_cfg(
    entity_cfg: dict[str, Any], *, bundle_dir: Path
) -> dict[str, Any]:
    resolved = dict(entity_cfg)
    file_path = resolved.get("file")
    if isinstance(file_path, str):
        candidate = Path(file_path).expanduser()
        if not candidate.is_absolute():
            found = _resolve_entity_mesh_file(bundle_dir, file_path)
            if found is not None:
                resolved["file"] = str(found)
    eid = str(resolved.get("id") or resolved.get("name") or "")
    resolve_position_in_entity_config(resolved, entity_id=eid, episode_index=0)
    return resolved


def _payload_for_add(entity_cfg: dict[str, Any]) -> dict[str, Any]:
    payload = {k: v for k, v in entity_cfg.items() if k not in _YAML_ONLY_KEYS}
    if bool(entity_cfg.get("robot", False)):
        payload["robot"] = True
        payload.setdefault("use_fixed_base", True)
        payload.setdefault("fixed", True)
        if "gravity_compensation" not in payload:
            payload["gravity_compensation"] = 1.0
    return payload


def _joint_dict_from_default_qpos(default_qpos: Any) -> dict[str, float]:
    vals = [float(x) for x in list(default_qpos)]
    names = list(PANDA_ARM_JOINTS) + list(PANDA_FINGER_JOINTS)
    n = min(len(vals), len(names))
    return {names[i]: vals[i] for i in range(n)}


def _initial_joints_from_cfg(entity_cfg: dict[str, Any]) -> dict[str, float] | None:
    raw = entity_cfg.get("initial_joints")
    if raw is None:
        raw = entity_cfg.get("joint_positions")
    if isinstance(raw, dict) and raw:
        out: dict[str, float] = {}
        for name, conf in raw.items():
            if isinstance(conf, dict):
                out[str(name)] = float(conf["position"])
            else:
                out[str(name)] = float(conf)
        return out
    adapter_kwargs = entity_cfg.get("robot_adapter_kwargs")
    if isinstance(adapter_kwargs, dict) and adapter_kwargs.get("default_qpos") is not None:
        return _joint_dict_from_default_qpos(adapter_kwargs["default_qpos"])
    return None


def build_add_scene_from_yaml(scene_yaml: Path):
    doc = _load_doc(scene_yaml)
    bundle_dir = scene_yaml.parent
    entities_raw = list(doc.get("entities") or [])
    if not entities_raw:
        raise ValueError(f"No entities in {scene_yaml}")
    metadata = doc.get("metadata") if isinstance(doc.get("metadata"), dict) else {}
    object_ids = {str(x) for x in (metadata.get("object_ids") or []) if x}

    def add_scene(
        sim: Unisis,
    ) -> tuple[Any, list[Any], list[tuple[Any, dict[str, float]]]]:
        has_plane = False
        robot = None
        by_id: dict[str, Any] = {}
        joint_inits: list[tuple[Any, dict[str, float]]] = []
        for entity_cfg in entities_raw:
            if not isinstance(entity_cfg, dict):
                continue
            resolved = _resolve_entity_cfg(entity_cfg, bundle_dir=bundle_dir)
            etype = str(resolved.get("type", "")).lower()
            eid = str(resolved.get("id") or resolved.get("name") or "").lower()
            if etype == "plane" or eid == "floor":
                has_plane = True
            payload = _payload_for_add(resolved)
            entity = sim.add_entity(payload)
            eid = str(resolved.get("id") or resolved.get("name") or entity.id)
            by_id[eid] = entity
            if bool(resolved.get("robot", False)):
                if robot is not None:
                    raise RuntimeError(f"Multiple robots in {scene_yaml}")
                robot = entity
            joints = _initial_joints_from_cfg(resolved)
            if joints:
                joint_inits.append((entity, joints))
        if not has_plane:
            sim.add_entity({"type": "plane", "position": [0.0, 0.0, 0.0]})
        if robot is None:
            raise RuntimeError(f"No robot: true entity in {scene_yaml}")
        if object_ids:
            graspable = [by_id[i] for i in object_ids if i in by_id]
        else:
            graspable = [
                ent
                for eid, ent in by_id.items()
                if ent is not robot and eid
            ]
        return robot, graspable, joint_inits

    return add_scene, doc


def _camera_from_doc(
    doc: dict[str, Any],
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    cam = doc.get("camera") if isinstance(doc.get("camera"), dict) else {}
    pos = tuple(float(x) for x in (cam.get("camera_pos") or (2.0, 0.0, 2.5))[:3])
    look = tuple(float(x) for x in (cam.get("camera_lookat") or (0.0, 0.0, 0.8))[:3])
    up = tuple(float(x) for x in (cam.get("camera_up") or (0.0, 0.0, 1.0))[:3])
    return pos, look, up  # type: ignore[return-value]


def _robot_base_from_doc(doc: dict[str, Any]) -> np.ndarray:
    for entity_cfg in doc.get("entities") or []:
        if isinstance(entity_cfg, dict) and bool(entity_cfg.get("robot", False)):
            pos = entity_cfg.get("position") or [0.0, 0.0, 0.0]
            return np.asarray(pos, dtype=float).reshape(-1)[:3].copy()
    return np.array([0.0, 0.0, 0.0], dtype=float)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RealSense Franka teleop on any LIBERO synthesis scene YAML",
    )
    parser.add_argument(
        "--scene",
        required=True,
        help="Scene YAML path or filename under examples/synthesis/scene_yaml/libero",
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--hand", choices=("right",), default="right")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--synthetic-grasp", action="store_true")
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--no-viewer", action="store_true")
    parser.add_argument("--debug-gesture", action="store_true")
    parser.add_argument("--gesture-grasp", action="store_true")
    parser.add_argument(
        "--no-auto-reset",
        action="store_true",
        help="Disable LIBERO success auto-reset",
    )
    parser.add_argument(
        "--paper-exp",
        action="store_true",
        help="Paper Exp1: log under Paper/exp1_libero/ (method=ours)",
    )
    parser.add_argument(
        "--paper-exp2",
        action="store_true",
        help="Paper Exp2 ablation: log under Paper/exp2_ablation/ (not mixed with Exp1)",
    )
    parser.add_argument(
        "--paper-exp3",
        action="store_true",
        help="Paper Exp3 data collection: demos under Paper/exp3_policy/datasets/ for server train",
    )
    parser.add_argument(
        "--paper-method",
        default="ours",
        help="Method label for Exp1/Exp3 (ours|anyteleop). Exp2 uses ablation_* names.",
    )
    parser.add_argument(
        "--paper-operator",
        default="",
        help="Operator id written to trials.csv",
    )
    parser.add_argument(
        "--ablate-no-stage",
        action="store_true",
        help="Exp2: turn OFF stage constraints (orient lock / V-axis)",
    )
    parser.add_argument(
        "--ablate-no-recovery",
        action="store_true",
        help="Exp2: turn OFF recovery (undo)",
    )
    parser.add_argument(
        "--ablate-no-adaptive",
        action="store_true",
        help="Exp2: turn OFF adaptive target filter",
    )
    args = parser.parse_args()
    paper_flags = sum(bool(x) for x in (args.paper_exp, args.paper_exp2, args.paper_exp3))
    if paper_flags > 1:
        parser.error("use only one of --paper-exp / --paper-exp2 / --paper-exp3")

    scene_yaml = resolve_scene_yaml(args.scene)
    add_scene, doc = build_add_scene_from_yaml(scene_yaml)
    camera_pos, camera_lookat, camera_up = _camera_from_doc(doc)
    franka_base = _robot_base_from_doc(doc)
    column_xy, skeleton_origin, palm_lock_origin = libero_teleop_anchors(franka_base)

    paper_trial = None
    paper_demo_buffer = None
    enable_stage = True
    enable_recovery = True
    enable_adaptive = True
    if args.paper_exp:
        from paper_exp1 import (
            PaperTrial,
            default_exp1_root,
            normalize_exp1_method,
            resolve_timeout_s,
        )

        # This entry is the full method only (stage / recovery / adaptive ON).
        method = normalize_exp1_method(str(args.paper_method or "ours"))
        if method != "ours":
            parser.error(
                "Exp1 full-method entry only accepts --paper-method ours; "
                "use examples/teleop/anyteleop/run_anyteleop_libero_yaml_teleop.sh "
                "for the AnyTeleop baseline"
            )
        paper_trial = PaperTrial(
            root=default_exp1_root(_PROJECT_ROOT, method),
            scene=scene_yaml.name,
            method=method,
            operator=str(args.paper_operator),
            timeout_s=resolve_timeout_s(),
            log_prefix="paper-exp1",
            extra={"entry": "ours", "mechanisms": "stage+recovery+adaptive"},
        )
        enable_stage = True
        enable_recovery = True
        enable_adaptive = True
    elif args.paper_exp2:
        from paper_exp2 import make_exp2_trial

        enable_stage = not bool(args.ablate_no_stage)
        enable_recovery = not bool(args.ablate_no_recovery)
        enable_adaptive = not bool(args.ablate_no_adaptive)
        paper_trial = make_exp2_trial(
            project_root=_PROJECT_ROOT,
            scene=scene_yaml.name,
            operator=str(args.paper_operator),
            stage=enable_stage,
            recovery=enable_recovery,
            adaptive=enable_adaptive,
        )
    elif args.paper_exp3:
        from paper_exp3 import Exp3DemoBuffer, default_exp3_root, make_exp3_trial

        method = str(args.paper_method or "ours")
        paper_trial = make_exp3_trial(
            project_root=_PROJECT_ROOT,
            scene=scene_yaml.name,
            method=method,
            operator=str(args.paper_operator),
        )
        task_lang = ""
        try:
            meta = doc.get("metadata") if isinstance(doc.get("metadata"), dict) else {}
            task_lang = str(meta.get("language") or meta.get("task") or "")
        except Exception:
            task_lang = ""
        if not task_lang:
            task_lang = scene_yaml.stem.replace("_", " ")
        paper_demo_buffer = Exp3DemoBuffer(
            root=default_exp3_root(_PROJECT_ROOT),
            method=method,
            scene=scene_yaml.name,
            task_language=task_lang,
            operator=str(args.paper_operator),
        )

    print(f"[libero-yaml-teleop] scene={scene_yaml}", flush=True)
    run(
        args.port,
        args.hand,
        show_viewer=not args.no_viewer,
        synthetic=args.synthetic or args.synthetic_grasp,
        synthetic_grasp=args.synthetic_grasp,
        max_steps=args.max_steps,
        debug_gesture=args.debug_gesture,
        gesture_grasp=args.gesture_grasp or args.synthetic_grasp,
        add_scene_fn=add_scene,
        skeleton_origin=skeleton_origin,
        palm_lock_origin=palm_lock_origin,
        camera_pos=camera_pos,
        camera_lookat=camera_lookat,
        camera_up=camera_up,
        franka_column_xy=column_xy,
        franka_base_z=float(franka_base[2]),
        arm_joints=PANDA_ARM_JOINTS,
        finger_joints=PANDA_FINGER_JOINTS,
        ee_candidates=PANDA_EE_CANDIDATES,
        ee_fallback="hand",
        # Paper mode must not auto-reset; success ends the trial.
        scene_yaml=scene_yaml,
        auto_reset_on_success=(not bool(args.no_auto_reset)) and paper_trial is None,
        paper_trial=paper_trial,
        paper_demo_buffer=paper_demo_buffer,
        enable_stage_constraints=enable_stage,
        enable_recovery=enable_recovery,
        enable_adaptive=enable_adaptive,
        # Floor mount (LIBERO-Object): stock low reach stops ~16 cm above the ground.
        reach_z_low_rel=0.0 if float(franka_base[2]) <= 0.35 else None,
    )


if __name__ == "__main__":
    main()
