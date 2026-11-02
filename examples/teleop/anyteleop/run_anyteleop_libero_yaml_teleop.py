"""AnyTeleop on LIBERO YAML scenes using in-process RealSense tracking."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

_ANYTELEOP_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _ANYTELEOP_DIR.parents[2]
_REALSENSE_LIBERO = _ANYTELEOP_DIR.parent / "realsense" / "libero"
for _p in (_ANYTELEOP_DIR, _REALSENSE_LIBERO):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from run_libero_yaml_teleop import (  # noqa: E402
    _camera_from_doc,
    _robot_base_from_doc,
    build_add_scene_from_yaml,
    resolve_scene_yaml,
)

_BASELINE = _ANYTELEOP_DIR / "anyteleop_realsense_franka_genesis_pcb_cylinder.py"
_SPEC = importlib.util.spec_from_file_location("anyteleop_baseline", _BASELINE)
assert _SPEC is not None and _SPEC.loader is not None
_BASE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_BASE)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AnyTeleop on any LIBERO synthesis scene YAML",
    )
    parser.add_argument(
        "--scene",
        required=True,
        help="Scene YAML path or filename under examples/synthesis/scene_yaml/libero",
    )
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
    parser.add_argument("--check-deps", action="store_true")
    args = parser.parse_args()
    if args.check_deps:
        retargeting = _BASE._load_anyteleop_retargeter(args.dex_retargeting_dir)
        detector = _BASE._load_anyteleop_hand_detector(args.dex_retargeting_dir)
        detector._landmarker.close()
        print(f"AnyTeleop LIBERO YAML deps OK; joints={retargeting.joint_names}")
        return

    scene_yaml = resolve_scene_yaml(args.scene)
    add_scene, doc = build_add_scene_from_yaml(scene_yaml)
    camera_pos, camera_lookat, _camera_up = _camera_from_doc(doc)
    franka_base = _robot_base_from_doc(doc)
    hover = [
        float(franka_base[0]) + 0.45,
        float(franka_base[1]),
        float(franka_base[2]) + 0.28,
    ]

    print(f"[anyteleop-yaml-teleop] scene={scene_yaml}", flush=True)
    _BASE.run(
        dex_retargeting_dir=args.dex_retargeting_dir,
        show_viewer=not args.no_viewer,
        motion_gain=args.motion_gain,
        lateral_span=args.lateral_span,
        show_preview=not args.no_preview,
        duration=0.0,
        libero_scene={
            "name": scene_yaml.stem,
            "object_configs": [],
            "add_scene_fn": add_scene,
            "franka_base_pos": np.asarray(franka_base, dtype=float),
            "camera_pos": camera_pos,
            "camera_lookat": camera_lookat,
            "hover": hover,
            "base_yaw_rad": 0.0,
            "scene_yaml": scene_yaml,
            "auto_reset_on_success": True,
        },
    )


if __name__ == "__main__":
    main()
