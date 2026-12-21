"""Cross-backend scene physics verification and multi-view camera capture."""

from __future__ import annotations

import copy
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

from unisis.validation.scene import materialize_scene
from unisis.validation.scene_check_static import (
    run_static_scene_validation,
    sha256_file,
)
from unisis.validation.scene_contract_general import (
    is_robot_like_entity,
    make_scene_error,
)
from unisis.validation.spec import SceneSpec

SCENE_CHECK_SCHEMA = "unisis.scene_check/v1"
PHYSICS_CHECK_SCHEMA = "unisis.physics_check/v1"
IMAGES_MANIFEST_SCHEMA = "unisis.scene_images/v1"
SUPPORTED_CHECK_BACKENDS = frozenset({"genesis", "mujoco", "newton"})
SUPPORTED_NEWTON_SOLVERS = frozenset({"auto", "xpbd", "mujoco", "steel"})


def _resolve_check_device(device: Any):
    from unisis.engine.config import Device

    if isinstance(device, Device):
        return device
    norm = str(device).strip().lower()
    if norm == "cpu":
        return Device.CPU
    if norm == "gpu":
        return Device.GPU
    raise ValueError(f"Unsupported device {device!r}; expected 'cpu' or 'gpu'")


def _resolve_newton_solver(backend: str, newton_solver: str | None) -> str | None:
    if newton_solver is None:
        return None
    if backend != "newton":
        raise ValueError("newton_solver can only be set when backend='newton'")
    norm = str(newton_solver).strip().lower()
    if norm not in SUPPORTED_NEWTON_SOLVERS:
        raise ValueError(
            f"Unsupported newton_solver {newton_solver!r}; expected one of {sorted(SUPPORTED_NEWTON_SOLVERS)}"
        )
    return norm


def write_json_atomic(path: Path, payload: Any) -> None:
    """Atomically write JSON with UTF-8 encoding and strict finite numbers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def _to_float_vec3(raw: Any) -> list[float] | None:
    if raw is None:
        return None
    if hasattr(raw, "detach"):
        raw = raw.detach()
    if hasattr(raw, "cpu"):
        raw = raw.cpu()
    if hasattr(raw, "numpy"):
        raw = raw.numpy()
    try:
        import numpy as np

        arr = np.asarray(raw, dtype=float).reshape(-1)
        if arr.size < 3:
            return None
        return [float(arr[0]), float(arr[1]), float(arr[2])]
    except (TypeError, ValueError):
        return None


def _is_finite_vec3(vec: list[float] | None) -> bool:
    return vec is not None and len(vec) == 3 and all(math.isfinite(x) for x in vec)


def _to_unit_quat(raw: Any) -> tuple[list[float] | None, bool]:
    """Return ``(unit_quat, is_valid_or_absent)``.

    ``is_valid_or_absent`` is False only when a non-None quaternion is malformed or non-finite.
    """
    if raw is None:
        return None, True
    if hasattr(raw, "detach"):
        raw = raw.detach()
    if hasattr(raw, "cpu"):
        raw = raw.cpu()
    if hasattr(raw, "numpy"):
        raw = raw.numpy()
    try:
        import numpy as np

        arr = np.asarray(raw, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return None, False
    if arr.size < 4 or not all(math.isfinite(float(arr[i])) for i in range(4)):
        return None, False
    q = [float(arr[i]) for i in range(4)]
    norm = math.sqrt(sum(v * v for v in q))
    if norm < 1e-6:
        return None, False
    return [v / norm for v in q], True


def _quat_angle_deg(q0: list[float], q1: list[float]) -> float:
    dot = abs(sum(q0[k] * q1[k] for k in range(4)))
    dot = min(1.0, max(0.0, dot))
    return math.degrees(2.0 * math.acos(dot))


def _estimate_scene_focus(scene_raw: Mapping[str, Any]) -> tuple[list[float], float]:
    points: list[list[float]] = []
    for ent in scene_raw.get("entities") or []:
        if not isinstance(ent, Mapping):
            continue
        if str(ent.get("type", "")).strip().lower() == "plane":
            continue
        pos = ent.get("position")
        if isinstance(pos, (list, tuple)) and len(pos) == 3:
            try:
                pt = [float(pos[0]), float(pos[1]), float(pos[2])]
                if all(math.isfinite(x) for x in pt):
                    points.append(pt)
            except (TypeError, ValueError):
                continue
    if not points:
        return [0.0, 0.0, 0.25], 1.5
    mins = [min(p[k] for p in points) for k in range(3)]
    maxs = [max(p[k] for p in points) for k in range(3)]
    center = [0.5 * (mins[k] + maxs[k]) for k in range(3)]
    span = math.sqrt(sum((maxs[k] - mins[k]) ** 2 for k in range(3)))
    return center, max(span * 1.4, 1.5)


def _compute_auto_inspection_cameras(scene_raw: Mapping[str, Any]) -> list[dict[str, Any]]:
    center, dist = _estimate_scene_focus(scene_raw)
    return [
        {
            "scope": "scene",
            "alias": "auto_front_iso",
            "config": {
                "type": "camera",
                "pos": [
                    round(center[0] + dist * 0.85, 4),
                    round(center[1] - dist * 0.85, 4),
                    round(center[2] + dist * 0.65, 4),
                ],
                "lookat": [round(x, 4) for x in center],
                "up": [0.0, 0.0, 1.0],
                "res": [320, 240],
                "fov": 50.0,
                "output": ["rgb"],
            },
        },
        {
            "scope": "scene",
            "alias": "auto_top_down",
            "config": {
                "type": "camera",
                "pos": [
                    round(center[0], 4),
                    round(center[1], 4),
                    round(center[2] + dist * 1.25, 4),
                ],
                "lookat": [round(x, 4) for x in center],
                "up": [0.0, 1.0, 0.0],
                "res": [320, 240],
                "fov": 50.0,
                "output": ["rgb"],
            },
        },
    ]


def _normalize_rgb_uint8(rgb: Any) -> Any:
    import numpy as np

    if rgb is None:
        return None
    if hasattr(rgb, "detach"):
        rgb = rgb.detach()
    if hasattr(rgb, "cpu"):
        rgb = rgb.cpu()
    if hasattr(rgb, "numpy"):
        rgb = rgb.numpy()
    arr = np.asarray(rgb)
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.ndim != 3 or arr.shape[2] < 3 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        return None
    arr = arr[:, :, :3]
    if np.issubdtype(arr.dtype, np.floating):
        arr = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
        if float(np.max(arr)) <= 1.0:
            arr = arr * 255.0
        arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)
    else:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def _save_rgb_png(rgb: Any, out_path: Path) -> tuple[int, int] | None:
    arr = _normalize_rgb_uint8(rgb)
    if arr is None:
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    height, width = int(arr.shape[0]), int(arr.shape[1])
    try:
        from PIL import Image

        Image.fromarray(arr).save(out_path)
        return width, height
    except ImportError as exc:
        import cv2

        ok = cv2.imwrite(str(out_path), arr[:, :, ::-1])
        if not ok:
            raise RuntimeError(f"cv2.imwrite failed for {out_path}") from exc
        return width, height


def _prepare_scene_cameras_for_check(
    scene_raw: Mapping[str, Any], *, render_views: bool
) -> tuple[dict[str, Any], list[str], bool]:
    scene_copy = copy.deepcopy(dict(scene_raw))
    sensors = list(scene_copy.get("sensors") or [])
    camera_aliases: list[str] = []
    used_aliases: set[str] = set()

    for s in sensors:
        if isinstance(s, dict) and s.get("alias"):
            used_aliases.add(str(s["alias"]).strip())

    for idx, sensor in enumerate(sensors):
        if not isinstance(sensor, dict):
            continue
        if str(sensor.get("scope", "entity")).strip().lower() == "scene":
            alias = str(sensor.get("alias") or "").strip()
            if not alias:
                alias = f"scene_cam_{idx}"
                while alias in used_aliases:
                    alias = f"{alias}_x"
                sensor["alias"] = alias
                used_aliases.add(alias)
            camera_aliases.append(alias)

    auto_cameras_added = False
    if not camera_aliases and render_views:
        for cam_entry in _compute_auto_inspection_cameras(scene_copy):
            sensors.append(cam_entry)
            camera_aliases.append(str(cam_entry["alias"]))
        auto_cameras_added = True

    scene_copy["sensors"] = sensors
    return scene_copy, camera_aliases, auto_cameras_added


def _capture_views(
    sim: Any,
    aliases_map: Mapping[str, str],
    camera_aliases: list[str],
    *,
    phase: str,
    views_dir: Path | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    warnings_out: list[dict[str, Any]] = []
    from unisis.engine.config import FrameSource

    for alias in camera_aliases:
        handle = aliases_map.get(alias)
        if handle is None:
            continue
        try:
            out = sim.get_sensor_output(handle, source=FrameSource.PHYSICS)
            rgb = out.get("rgb") if isinstance(out, Mapping) else None
            arr = _normalize_rgb_uint8(rgb)
            if arr is None:
                warnings_out.append(
                    make_scene_error(
                        category="camera_render_empty",
                        severity="warning",
                        description=f"Camera {alias!r} returned empty/None RGB during {phase} capture.",
                    )
                )
                continue
            height, width = int(arr.shape[0]), int(arr.shape[1])
            rec: dict[str, Any] = {
                "alias": alias,
                "phase": phase,
                "width": width,
                "height": height,
            }
            if views_dir is not None:
                png_path = views_dir / f"{alias}_{phase}.png"
                _save_rgb_png(arr, png_path)
                rec["path"] = f"views/{png_path.name}"
                rec["sha256"] = sha256_file(png_path)
            records.append(rec)
        except Exception as exc:
            warnings_out.append(
                make_scene_error(
                    category="camera_render_failed",
                    severity="warning",
                    description=f"Camera {alias!r} render failed during {phase}: {type(exc).__name__}: {exc}",
                )
            )
    return records, warnings_out


def _evaluate_entity_stability(
    scene_raw: Mapping[str, Any],
    initial_positions: Mapping[str, list[float] | None],
    final_positions: Mapping[str, list[float] | None],
    *,
    steps: int,
    tolerance: float,
    initial_quats: Mapping[str, tuple[list[float] | None, bool]] | None = None,
    final_quats: Mapping[str, tuple[list[float] | None, bool]] | None = None,
    angle_tolerance_deg: float = 15.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    reports: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    for ent in scene_raw.get("entities") or []:
        if not isinstance(ent, Mapping):
            continue
        eid = str(ent.get("id") or ent.get("name") or "")
        etype = str(ent.get("type", "")).strip().lower()
        is_fixed = bool(ent.get("fixed", False)) or etype == "plane"
        is_robot = is_robot_like_entity(ent)
        role = "fixed" if is_fixed else ("robot" if is_robot else "dynamic")

        p0 = initial_positions.get(eid)
        p1 = final_positions.get(eid)
        q0, q0_ok = (initial_quats or {}).get(eid, (None, True))
        q1, q1_ok = (final_quats or {}).get(eid, (None, True))
        entry: dict[str, Any] = {
            "id": eid,
            "type": etype,
            "role": role,
            "initial_pos": [round(x, 6) for x in p0] if p0 is not None else None,
            "final_pos": [round(x, 6) for x in p1] if p1 is not None else None,
        }
        if q0 is not None:
            entry["initial_quat"] = [round(x, 6) for x in q0]
        if q1 is not None:
            entry["final_quat"] = [round(x, 6) for x in q1]

        if not _is_finite_vec3(p0) or not _is_finite_vec3(p1) or not q0_ok or not q1_ok:
            entry["stable"] = False
            errors.append(
                make_scene_error(
                    category="physics_nan",
                    entities=[eid],
                    description=f"Entity {eid!r} produced non-finite pose during simulation.",
                    evidence={"initial_pos": p0, "final_pos": p1, "steps": steps},
                    suggested_fix="Check initial pose, overlaps, mesh validity, and solver timestep dt.",
                )
            )
            reports.append(entry)
            continue

        assert p0 is not None and p1 is not None
        delta = [p1[k] - p0[k] for k in range(3)]
        disp = math.sqrt(sum(d * d for d in delta))
        entry["delta"] = [round(d, 6) for d in delta]
        entry["displacement_m"] = round(disp, 6)
        rot_deg: float | None = None
        if q0 is not None and q1 is not None:
            rot_deg = _quat_angle_deg(q0, q1)
            entry["rotation_deg"] = round(rot_deg, 4)

        if role == "dynamic" and disp > tolerance:
            entry["stable"] = False
            if delta[2] < -tolerance:
                category = "unsupported_fall"
                desc = (
                    f"Dynamic entity {eid!r} fell by {abs(delta[2]):.4f}m "
                    f"(total displacement {disp:.4f}m > tolerance {tolerance:.4f}m)."
                )
                fix = (
                    f"Lower or support {eid!r} so its bottom rests flush on a plane or fixed support surface "
                    "(do not flip non-fixed objects to fixed: true)."
                )
            else:
                category = "physics_instability"
                desc = (
                    f"Dynamic entity {eid!r} drifted by {disp:.4f}m "
                    f"(> tolerance {tolerance:.4f}m) over {steps} steps."
                )
                fix = (
                    f"Resolve initial interpenetration or tipping pose for {eid!r}; verify support contact "
                    "and center of mass over supporting geometry."
                )
            errors.append(
                make_scene_error(
                    category=category,
                    entities=[eid],
                    description=desc,
                    evidence={
                        "initial_pos": entry["initial_pos"],
                        "final_pos": entry["final_pos"],
                        "delta": entry["delta"],
                        "displacement_m": entry["displacement_m"],
                        "tolerance_m": tolerance,
                        "steps": steps,
                    },
                    suggested_fix=fix,
                )
            )
        elif role == "dynamic" and rot_deg is not None and rot_deg > angle_tolerance_deg:
            entry["stable"] = False
            errors.append(
                make_scene_error(
                    category="object_tipped",
                    entities=[eid],
                    description=(
                        f"Dynamic entity {eid!r} rotated/tipped by {rot_deg:.2f} deg "
                        f"(> tolerance {angle_tolerance_deg:.2f} deg) over {steps} steps."
                    ),
                    evidence={
                        "initial_quat": entry.get("initial_quat"),
                        "final_quat": entry.get("final_quat"),
                        "rotation_deg": entry["rotation_deg"],
                        "angle_tolerance_deg": angle_tolerance_deg,
                        "steps": steps,
                    },
                    suggested_fix=(
                        f"Adjust initial orientation or support contact for {eid!r} so it rests stably "
                        "without tipping (do not fix dynamic entities or disable collisions)."
                    ),
                )
            )
        else:
            entry["stable"] = True
        reports.append(entry)

    return reports, errors


def check_scene(
    scene_path: Path | str,
    *,
    backend: str = "genesis",
    device: Any = "cpu",
    newton_solver: str | None = None,
    steps: int = 200,
    tolerance: float = 0.05,
    angle_tolerance_deg: float = 15.0,
    static_only: bool = False,
    output_dir: Path | str | None = None,
    require_cameras: bool = False,
    render_views: bool = True,
    project_root: str | None = None,
) -> dict[str, Any]:
    """Run static validation, cross-backend simulation check, and multi-view camera capture."""
    norm_backend = str(backend).strip().lower()
    if norm_backend not in SUPPORTED_CHECK_BACKENDS:
        raise ValueError(
            f"Unsupported backend {backend!r}; expected one of {sorted(SUPPORTED_CHECK_BACKENDS)}"
        )
    resolved_device = _resolve_check_device(device)
    norm_newton_solver = _resolve_newton_solver(norm_backend, newton_solver)
    if steps < 1:
        raise ValueError("steps must be >= 1")
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance must be positive and finite")
    if not math.isfinite(angle_tolerance_deg) or not (0.0 < angle_tolerance_deg <= 180.0):
        raise ValueError("angle_tolerance_deg must be in (0, 180]")

    out_dir = Path(output_dir).expanduser().resolve() if output_dir is not None else None
    static_raw = run_static_scene_validation(
        Path(scene_path),
        project_root=project_root,
        require_cameras=require_cameras,
    )
    scene_raw = static_raw.pop("_scene_raw")
    resolved_assets = static_raw.pop("_resolved_assets")

    validation_report = dict(static_raw)
    if out_dir is not None:
        write_json_atomic(out_dir / "validation.json", validation_report)

    artifacts: dict[str, str] = {}
    if out_dir is not None:
        artifacts["validation"] = str(out_dir / "validation.json")

    if not validation_report["passed"] or static_only:
        summary: dict[str, Any] = {
            "schema": SCENE_CHECK_SCHEMA,
            "passed": bool(validation_report["passed"]),
            "static_passed": bool(validation_report["passed"]),
            "physics_passed": None if static_only else False,
            "physics_skipped": bool(static_only),
            "backend": norm_backend,
            "device": resolved_device.value,
            "steps": 0 if static_only else steps,
            "tolerance_m": tolerance,
            "angle_tolerance_deg": angle_tolerance_deg,
            "scene_path": validation_report["scene_path"],
            "digests": dict(validation_report["digests"]),
            "asset_references": list(validation_report["asset_references"]),
            "camera_count": len(validation_report["camera_aliases"]),
            "views_captured": 0,
            "entities": [],
            "scene_errors": list(validation_report["errors"]),
            "warnings": list(validation_report["warnings"]),
            "artifacts": artifacts,
        }
        if out_dir is not None:
            check_file = out_dir / "scene_check.json"
            artifacts["scene_check"] = str(check_file)
            write_json_atomic(check_file, summary)
        return summary

    scene_copy, camera_aliases, auto_cameras_added = _prepare_scene_cameras_for_check(
        scene_raw, render_views=render_views
    )
    requested_newton_solver: str | None = None
    if norm_backend == "newton":
        create_cfg = dict(scene_copy.get("create_scene") or {})
        requested_newton_solver = (
            norm_newton_solver
            if norm_newton_solver is not None
            else str(create_cfg.get("newton_solver") or "auto").strip().lower()
        )
        if norm_newton_solver is not None:
            create_cfg["newton_solver"] = norm_newton_solver
        # Never allow silent NaN state restoration to report a false-pass in check_scene.
        create_cfg["nan_recovery"] = "raise"
        scene_copy["create_scene"] = create_cfg

    views_dir = (out_dir / "views") if out_dir is not None else None
    all_warnings = list(validation_report["warnings"])
    all_views: list[dict[str, Any]] = []
    entity_reports: list[dict[str, Any]] = []
    physics_errors: list[dict[str, Any]] = []
    active_solver: str | None = None
    nan_step_error: tuple[int, str] | None = None

    from unisis import Unisis
    from unisis.engine.base_engine import NumericalInstabilityError

    sim = Unisis(
        backend=norm_backend,
        service=None,
        device=resolved_device,
    )
    sim.initialize()
    try:
        entities_by_id, sensor_aliases = materialize_scene(
            sim,
            SceneSpec(raw=scene_copy),
            bundle_path=Path(validation_report["scene_path"]),
            project_root=project_root,
            show_viewer=False,
            enable_unity_sync=False,
            tactile_fallback=True,
        )
        active_solver = getattr(sim.get_scene(), "active_solver_name", None)
        if (
            norm_backend == "newton"
            and active_solver == "mujoco"
            and requested_newton_solver == "auto"
        ):
            all_warnings.append(
                make_scene_error(
                    category="newton_solver_fallback",
                    severity="warning",
                    description=(
                        "Newton backend selected SolverMuJoCo under newton_solver='auto' for an MJCF/USD scene; "
                        "pass newton_solver='steel' for independent non-MuJoCo dynamics."
                    ),
                )
            )
        initial_positions = {
            eid: _to_float_vec3(ent.get_pos()) for eid, ent in entities_by_id.items()
        }
        initial_quats = {
            eid: _to_unit_quat(ent.get_quat() if hasattr(ent, "get_quat") else None)
            for eid, ent in entities_by_id.items()
        }
        if render_views and camera_aliases:
            init_views, init_warns = _capture_views(
                sim, sensor_aliases, camera_aliases, phase="initial", views_dir=views_dir
            )
            all_views.extend(init_views)
            all_warnings.extend(init_warns)

        for step_idx in range(steps):
            try:
                sim.step()
            except NumericalInstabilityError as exc:
                nan_step_error = (step_idx + 1, str(exc))
                break

        final_positions = {
            eid: _to_float_vec3(ent.get_pos()) for eid, ent in entities_by_id.items()
        }
        final_quats = {
            eid: _to_unit_quat(ent.get_quat() if hasattr(ent, "get_quat") else None)
            for eid, ent in entities_by_id.items()
        }
        if render_views and camera_aliases:
            final_views, final_warns = _capture_views(
                sim, sensor_aliases, camera_aliases, phase="final", views_dir=views_dir
            )
            all_views.extend(final_views)
            all_warnings.extend(final_warns)

        entity_reports, physics_errors = _evaluate_entity_stability(
            scene_copy,
            initial_positions,
            final_positions,
            steps=steps,
            tolerance=tolerance,
            initial_quats=initial_quats,
            final_quats=final_quats,
            angle_tolerance_deg=angle_tolerance_deg,
        )
        if nan_step_error is not None and not any(
            err.get("category") == "physics_nan" for err in physics_errors
        ):
            physics_errors.append(
                make_scene_error(
                    category="physics_nan",
                    description=nan_step_error[1],
                    evidence={"step": nan_step_error[0], "steps": steps},
                    suggested_fix=(
                        "Check initial overlaps, mesh validity, solver iterations, and timestep dt."
                    ),
                )
            )
    finally:
        sim.close_scene()

    if require_cameras and len(all_views) == 0:
        physics_errors.append(
            make_scene_error(
                category="camera_render_failed",
                description="Camera views were required but zero camera frames rendered.",
                suggested_fix="Ensure scope: scene camera config is valid and offscreen GL rendering is available.",
            )
        )

    digests = dict(validation_report["digests"])
    if resolved_assets:
        for k, abs_p in resolved_assets.items():
            p = Path(abs_p)
            if p.is_file() and k not in digests:
                digests[k] = sha256_file(p)

    images_manifest = {
        "schema": IMAGES_MANIFEST_SCHEMA,
        "auto_cameras_used": auto_cameras_added,
        "camera_aliases": camera_aliases,
        "views": all_views,
    }
    if out_dir is not None:
        images_file = out_dir / "images.json"
        write_json_atomic(images_file, images_manifest)
        artifacts["images"] = str(images_file)
        digests["images.json"] = sha256_file(images_file)

    physics_passed = len(physics_errors) == 0
    physics_report: dict[str, Any] = {
        "schema": PHYSICS_CHECK_SCHEMA,
        "passed": physics_passed,
        "backend": norm_backend,
        "device": resolved_device.value,
        "steps": steps,
        "tolerance_m": tolerance,
        "angle_tolerance_deg": angle_tolerance_deg,
        "entities": entity_reports,
        "errors": physics_errors,
    }
    if active_solver is not None:
        physics_report["solver"] = active_solver
    if out_dir is not None:
        physics_file = out_dir / "physics_check.json"
        write_json_atomic(physics_file, physics_report)
        artifacts["physics_check"] = str(physics_file)
        digests["physics_check.json"] = sha256_file(physics_file)

    all_errors = list(validation_report["errors"]) + physics_errors
    summary = {
        "schema": SCENE_CHECK_SCHEMA,
        "passed": len(all_errors) == 0,
        "static_passed": bool(validation_report["passed"]),
        "physics_passed": physics_passed,
        "physics_skipped": False,
        "backend": norm_backend,
        "device": resolved_device.value,
        "steps": steps,
        "tolerance_m": tolerance,
        "angle_tolerance_deg": angle_tolerance_deg,
        "scene_path": validation_report["scene_path"],
        "digests": digests,
        "asset_references": list(validation_report["asset_references"]),
        "camera_count": len(camera_aliases),
        "auto_cameras_used": auto_cameras_added,
        "views_captured": len(all_views),
        "views": all_views,
        "entities": entity_reports,
        "scene_errors": all_errors,
        "warnings": all_warnings,
        "artifacts": artifacts,
    }
    if active_solver is not None:
        summary["solver"] = active_solver
    if out_dir is not None:
        check_file = out_dir / "scene_check.json"
        artifacts["scene_check"] = str(check_file)
        write_json_atomic(check_file, summary)
    return summary
