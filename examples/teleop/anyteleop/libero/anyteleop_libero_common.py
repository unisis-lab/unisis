"""Shared launcher for AnyTeleop × LIBERO Genesis scenes."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np

_ANYTELEOP_DIR = Path(__file__).resolve().parent.parent
_REALSENSE_LIBERO = Path(__file__).resolve().parents[2] / "realsense" / "libero"
_REALSENSE_LIBERO10 = _REALSENSE_LIBERO / "libero_10"
for _p in (_ANYTELEOP_DIR, _REALSENSE_LIBERO, _REALSENSE_LIBERO10):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

_BASELINE = _ANYTELEOP_DIR / "anyteleop_realsense_franka_genesis_pcb_cylinder.py"
_SPEC = importlib.util.spec_from_file_location("anyteleop_baseline", _BASELINE)
assert _SPEC is not None and _SPEC.loader is not None
_BASE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_BASE)


def make_anyteleop_libero_main(
    *,
    description: str,
    scene_name: str,
    object_configs_fn: Callable[[], list[dict[str, Any]]],
    franka_base_pos: np.ndarray | list[float],
    camera_pos: tuple[float, float, float],
    camera_lookat: tuple[float, float, float],
    hover: np.ndarray | list[float] | None = None,
    base_yaw_rad: float = 0.0,
    scene_yaml: Path | str | None = None,
) -> Callable[[], None]:
    base = np.asarray(franka_base_pos, dtype=float).reshape(3)
    if hover is None:
        hover = [float(base[0]) + 0.45, float(base[1]), float(base[2]) + 0.28]
    repo_root = Path(__file__).resolve().parents[4]
    resolved_yaml = (
        None
        if scene_yaml is None
        else (
            repo_root / scene_yaml
            if not Path(scene_yaml).is_absolute()
            else Path(scene_yaml)
        )
    )

    def main() -> None:
        parser = argparse.ArgumentParser(description=description)
        parser.add_argument(
            "--dex-retargeting-dir",
            type=Path,
            default=_BASE.DEFAULT_DEX_RETARGETING_DIR,
        )
        parser.add_argument("--no-viewer", action="store_true")
        parser.add_argument("--motion-gain", type=float, default=1.0)
        parser.add_argument(
            "--lateral-span",
            type=float,
            default=_BASE.DEFAULT_LATERAL_SPAN_M,
        )
        parser.add_argument("--no-preview", action="store_true")
        parser.add_argument("--duration", type=float, default=0.0)
        parser.add_argument("--check-deps", action="store_true")
        parser.add_argument(
            "--no-auto-reset",
            action="store_true",
            help="Disable LIBERO success auto-reset",
        )
        args = parser.parse_args()
        if args.check_deps:
            retargeting = _BASE._load_anyteleop_retargeter(args.dex_retargeting_dir)
            detector = _BASE._load_anyteleop_hand_detector(args.dex_retargeting_dir)
            detector._landmarker.close()
            print(f"AnyTeleop LIBERO deps OK; joints={retargeting.joint_names}")
            return
        _BASE.run(
            dex_retargeting_dir=args.dex_retargeting_dir,
            show_viewer=not args.no_viewer,
            motion_gain=args.motion_gain,
            lateral_span=args.lateral_span,
            show_preview=not args.no_preview,
            duration=args.duration,
            libero_scene={
                "name": scene_name,
                "object_configs": object_configs_fn(),
                "franka_base_pos": base,
                "camera_pos": camera_pos,
                "camera_lookat": camera_lookat,
                "hover": hover,
                "base_yaw_rad": float(base_yaw_rad),
                "scene_yaml": resolved_yaml,
                "auto_reset_on_success": not bool(args.no_auto_reset),
            },
        )

    return main
