"""
Path resolution: asset files (URDF/MJCF/XML), policy log directories, example root directories.
"""

import importlib.util
import os
import sys
from pathlib import Path
from typing import List, Optional


def resolve_project_root() -> str:
    """Use this checkout's root, or the working directory for an installed package."""
    checkout = Path(__file__).resolve().parents[2]
    if (checkout / "pyproject.toml").is_file():
        return str(checkout)
    return str(Path.cwd())


def _first_existing(paths: List[Optional[str]]) -> Optional[str]:
    for p in paths:
        if not p:
            continue
        p = os.path.normpath(os.path.abspath(p))
        if os.path.isfile(p):
            return p
    return None


def get_example_root(caller_file: str, path_depth: int = 2) -> str:
    """Get project root from examples subdirectory and insert into sys.path. Pass __file__ as caller_file."""
    root = os.path.abspath(
        os.path.join(os.path.dirname(caller_file), *([".."] * path_depth))
    )
    if root not in sys.path:
        sys.path.insert(0, root)
    return root


def resolve_asset_path(
    asset_key: str,
    project_root: Optional[str] = None,
    env_var: Optional[str] = None,
    extra_relative_paths: Optional[List[str]] = None,
    genesis_asset_subpath: Optional[str] = None,
) -> str:
    """Resolve asset path in order: environment variable → project relative path → Genesis package/sibling directory."""
    root = project_root if project_root else os.getcwd()
    candidates: List[Optional[str]] = []
    if env_var:
        env_path = os.environ.get(env_var)
        if env_path:
            candidates.append(env_path)
    if extra_relative_paths:
        for base in (root, os.getcwd()):
            for rel in extra_relative_paths:
                candidates.append(os.path.join(base, rel))
    if genesis_asset_subpath:
        try:
            spec = importlib.util.find_spec("genesis")
            if spec and spec.origin:
                candidates.append(
                    os.path.join(str(Path(spec.origin).parent), genesis_asset_subpath)
                )
        except (ImportError, ValueError, AttributeError, OSError):
            spec = None
        parent = os.path.dirname(root)
        for prefix in ("Genesis", "genesis"):
            candidates.append(
                os.path.join(parent, prefix, "genesis", genesis_asset_subpath)
            )
            candidates.append(os.path.join(parent, prefix, genesis_asset_subpath))
    out = _first_existing(candidates)
    if out:
        return out
    hint = (
        f"Set {env_var} or place in " + ", ".join(extra_relative_paths or [])
        if (env_var or extra_relative_paths)
        else "Please provide a valid path"
    )
    raise FileNotFoundError(f"Could not find {asset_key}. {hint}")


_ASSET_PRESETS = {
    "go2": (
        "GO2_URDF_PATH",
        ["urdf/go2/urdf/go2.urdf", "models/go2.urdf"],
        "assets/urdf/go2/urdf/go2.urdf",
    ),
    "franka": (
        "FRANKA_XML_PATH",
        ["xml/franka_emika_panda/panda.xml"],
        "assets/xml/franka_emika_panda/panda.xml",
    ),
    # FR3 + Franka Hand URDF under repo `assets/franka_emika_panda` (Newton: no MJCF; prefer this over panda.xml).
    "franka_emika_urdf": (
        "FRANKA_EMIKA_URDF_PATH",
        [
            "assets/franka_emika_panda/urdf/fr3_franka_hand.urdf",
        ],
        "assets/franka_emika_panda/urdf/fr3_franka_hand.urdf",
    ),
    "g1": (
        "G1_URDF_PATH",
        ["assets/g1_description/g1_29dof_rev_1_0.urdf"],
        "assets/g1_description/g1_29dof_rev_1_0.urdf",
    ),
    "g1_dual_arm": (
        "G1_DUAL_ARM_URDF_PATH",
        ["assets/g1_description/g1_dual_arm.urdf"],
        "assets/g1_description/g1_dual_arm.urdf",
    ),
    "ur5": (
        "UR5_URDF_PATH",
        ["assets/ur_description/ur5.urdf"],
        "assets/ur_description/ur5.urdf",
    ),
    "icub": (
        "ICUB_URDF_PATH",
        ["assets/icub_description/icub.urdf"],
        "assets/icub_description/icub.urdf",
    ),
    "atlas": (
        "ATLAS_URDF_PATH",
        ["assets/atlas_description/atlas.urdf"],
        "assets/atlas_description/atlas.urdf",
    ),
    "r2": (
        "R2_URDF_PATH",
        ["assets/r2_description/r2_upperbody.urdf"],
        "assets/r2_description/r2_upperbody.urdf",
    ),
    "shadow_hand": (
        "SHADOW_HAND_URDF_PATH",
        ["assets/shadow_hand_description/shadow_hand.urdf"],
        "assets/shadow_hand_description/shadow_hand.urdf",
    ),
    "r1": (
        "R1_URDF_PATH",
        ["assets/r1_description/R1.urdf"],
        "assets/r1_description/R1.urdf",
    ),
    "h1": (
        "H1_URDF_PATH",
        ["assets/h1_description/urdf/h1.urdf"],
        "assets/h1_description/urdf/h1.urdf",
    ),
    "franka_urdf": (
        "FRANKA_URDF_PATH",
        ["assets/franka_panda/panda.urdf", "franka_panda/panda.urdf"],
        "assets/franka_panda/panda.urdf",
    ),
}


def list_asset_presets() -> dict[str, dict[str, object]]:
    """Return metadata for all built-in asset/robot path presets."""
    out: dict[str, dict[str, object]] = {}
    for preset, (env_var, rel_paths, genesis_subpath) in _ASSET_PRESETS.items():
        out[preset] = {
            "preset": preset,
            "env_var": env_var,
            "relative_paths": list(rel_paths),
            "genesis_subpath": genesis_subpath,
        }
    return out


def resolve_asset_path_preset(
    preset: str,
    project_root: Optional[str] = None,
) -> str:
    """Preset resolution: preset can be "go2", "franka", "franka_emika_urdf", "franka_urdf", "g1", ..."""
    if preset not in _ASSET_PRESETS:
        raise ValueError(f"Unknown preset: {preset}, available: {list(_ASSET_PRESETS)}")
    env_var, rel_paths, genesis_subpath = _ASSET_PRESETS[preset]
    asset_key = genesis_subpath.split("/")[-1]
    return resolve_asset_path(
        asset_key=asset_key,
        project_root=project_root,
        env_var=env_var,
        extra_relative_paths=rel_paths,
        genesis_asset_subpath=genesis_subpath,
    )


def resolve_policy_log_dir(
    project_root: str,
    model_dir: Optional[str] = None,
    exp_name: str = "go2-walking",
    cfgs_filename: str = "cfgs.pkl",
) -> str:
    """Resolve policy log directory: model_dir → project_root/models → project_root/logs/<exp_name>."""
    if model_dir:
        return os.path.abspath(model_dir)
    log_dir = os.path.join(project_root, "models")
    if not os.path.isdir(log_dir) or not os.path.isfile(
        os.path.join(log_dir, cfgs_filename)
    ):
        log_dir = os.path.join(project_root, "logs", exp_name)
    if not os.path.isdir(log_dir):
        log_dir = os.path.join(os.path.dirname(project_root), "models")
    return os.path.abspath(log_dir)
