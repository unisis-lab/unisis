"""
路径解析：资产文件（URDF/MJCF/XML）、策略 log 目录、example 根目录。
"""

import os
import sys
from typing import List, Optional


def _first_existing(paths: List[Optional[str]]) -> Optional[str]:
    for p in paths:
        if not p:
            continue
        p = os.path.normpath(os.path.abspath(p))
        if os.path.isfile(p):
            return p
    return None


def get_example_root(caller_file: str, path_depth: int = 2) -> str:
    """从 examples 子目录求项目根，并插入 sys.path。caller_file 传 __file__。"""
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
    """按顺序解析资产路径：环境变量 → 项目相对路径 → Genesis 包/兄弟目录。"""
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
            import genesis as gs

            candidates.append(
                os.path.join(os.path.dirname(gs.__file__), genesis_asset_subpath)
            )
        except Exception:
            pass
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
        f"可设置 {env_var} 或置于 " + ", ".join(extra_relative_paths or [])
        if (env_var or extra_relative_paths)
        else "请提供有效路径"
    )
    raise FileNotFoundError(f"未找到 {asset_key}。{hint}")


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
    "g1": (
        "G1_URDF_PATH",
        ["assets/g1_description/g1_29dof_rev_1_0.urdf"],
        "assets/g1_description/g1_29dof_rev_1_0.urdf",
    ),
}


def resolve_asset_path_preset(
    preset: str,
    project_root: Optional[str] = None,
) -> str:
    """预设解析：preset 取 "go2"、"franka" 或 "g1"。"""
    if preset not in _ASSET_PRESETS:
        raise ValueError(f"未知预设: {preset}，可选: {list(_ASSET_PRESETS)}")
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
    """解析策略 log 目录：model_dir → project_root/models → project_root/logs/<exp_name>。"""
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
