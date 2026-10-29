"""Replay one Exp1 trial in Genesis (robot + recorded object poses).

Usage (repo root):
  uv run python examples/teleop/realsense/libero/replay_paper_exp1.py --run-id 20261018T151858Z
  uv run python examples/teleop/realsense/libero/replay_paper_exp1.py --run-dir Paper/exp1_libero/runs/...
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_LIBERO_DIR = Path(__file__).resolve().parent
_TELEOP_DIR = _LIBERO_DIR.parent
_PROJECT_ROOT = _TELEOP_DIR.parents[2]
for _p in (_TELEOP_DIR, _LIBERO_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from paper_exp1 import REPLAY_FORMAT, default_exp1_root  # noqa: E402
from realsense_franka_genesis import (  # noqa: E402
    apply_libero_initial_joints,
    franka_joint_indices,
)
from run_libero_yaml_teleop import (  # noqa: E402
    PANDA_ARM_JOINTS,
    PANDA_EE_CANDIDATES,
    PANDA_FINGER_JOINTS,
    _camera_from_doc,
    build_add_scene_from_yaml,
    resolve_scene_yaml,
)

from unisis import Unisis  # noqa: E402
from unisis.engine.config import (  # noqa: E402
    CameraConfig,
    Device,
    RigidOptionsConfig,
    SimOptionsConfig,
)


def _resolve_run_dir(run_id: str | None, run_dir: str | None) -> Path:
    if run_dir:
        path = Path(run_dir).expanduser()
        if not path.is_absolute():
            path = (_PROJECT_ROOT / path).resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"run dir not found: {path}")
        return path
    if not run_id:
        raise ValueError("need --run-id or --run-dir")
    path = default_exp1_root(_PROJECT_ROOT) / "runs" / run_id
    if not path.is_dir():
        raise FileNotFoundError(f"run not found: {path}")
    return path


def _load_replay(run_path: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    summary_path = run_path / "summary.json"
    meta_path = run_path / "meta.json"
    summary = {}
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    elif meta_path.is_file():
        summary = json.loads(meta_path.read_text(encoding="utf-8"))
    replay_path = Path(summary.get("replay") or (run_path / "replay.npz"))
    if not replay_path.is_file():
        replay_path = run_path / "replay.npz"
    if not replay_path.is_file():
        raise FileNotFoundError(
            f"No replay.npz in {run_path} (old trials only had useless trajectory.npz; "
            "re-run the trial to record replayable data)"
        )
    data = dict(np.load(replay_path, allow_pickle=True))
    fmt = (
        str(np.asarray(data.get("format", "")).reshape(-1)[0])
        if "format" in data
        else ""
    )
    if fmt and fmt != REPLAY_FORMAT:
        print(
            f"[replay] warning: format={fmt!r} expected {REPLAY_FORMAT!r}", flush=True
        )
    return summary, data


def _by_id_map(sim: Unisis) -> dict[str, Any]:
    out: dict[str, Any] = {}
    manager = getattr(sim, "_entity_manager", None)
    entities = []
    if manager is not None and hasattr(manager, "get_all_entities"):
        entities = list(manager.get_all_entities())
    for ent in entities:
        eid = str(getattr(ent, "id", "") or "")
        if eid:
            out[eid] = ent
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay Exp1 paper trial in Genesis")
    parser.add_argument(
        "--run-id", default="", help="Folder name under Paper/exp1_libero/runs/"
    )
    parser.add_argument(
        "--run-dir", default="", help="Full path to a runs/<id> directory"
    )
    parser.add_argument(
        "--speed", type=float, default=1.0, help="Playback speed (1=realtime)"
    )
    parser.add_argument("--no-viewer", action="store_true")
    args = parser.parse_args()
    if args.speed <= 0:
        parser.error("--speed must be > 0")

    run_path = _resolve_run_dir(args.run_id or None, args.run_dir or None)
    summary, data = _load_replay(run_path)
    scene_name = str(summary.get("scene") or "")
    if not scene_name:
        raise RuntimeError(f"summary/meta missing scene: {run_path}")
    scene_yaml = resolve_scene_yaml(scene_name)
    add_scene, doc = build_add_scene_from_yaml(scene_yaml)
    camera_pos, camera_lookat, camera_up = _camera_from_doc(doc)

    t = np.asarray(data["t"], dtype=np.float64).reshape(-1)
    robot_q = np.asarray(data["robot_qpos"], dtype=np.float64)
    obj_pos = np.asarray(data["object_pos"], dtype=np.float64)
    obj_quat = np.asarray(data["object_quat"], dtype=np.float64)
    if "object_ids" in data:
        object_ids = [
            str(x) for x in np.asarray(data["object_ids"], dtype=object).tolist()
        ]
    else:
        object_ids = [str(x) for x in (summary.get("object_ids") or [])]
    n = int(t.shape[0])
    if n == 0:
        raise RuntimeError(f"empty replay: {run_path}")

    print(
        f"[replay] run={run_path.name} scene={scene_yaml.name} "
        f"method={summary.get('method')} result={summary.get('result')} "
        f"frames={n} duration={float(t[-1]):.1f}s speed={args.speed:g}x",
        flush=True,
    )

    sim = Unisis(backend="genesis", service=None, device=Device.CPU)
    sim.initialize()
    franka, _graspable, joint_inits = add_scene(sim)
    sim.create_scene(
        auto_build=False,
        camera=CameraConfig(
            camera_pos=camera_pos,
            camera_lookat=camera_lookat,
            camera_up=camera_up,
            camera_fov=45,
            max_FPS=60,
            res=(960, 720),
        ),
        sim_options=SimOptionsConfig(dt=0.004, gravity=(0.0, 0.0, -9.81)),
        rigid_options=RigidOptionsConfig(
            iterations=50,
            ls_iterations=50,
            noslip_iterations=2,
            enable_collision=True,
            enable_joint_limit=True,
        ),
        show_viewer=not args.no_viewer,
        enable_unity_sync=False,
    )
    sim.build_scene(sync_entity_pose=True)
    apply_libero_initial_joints(joint_inits)
    motor = franka_joint_indices(franka, PANDA_ARM_JOINTS + PANDA_FINGER_JOINTS)
    if len(motor) != 9:
        raise RuntimeError(f"expected 9 panda dofs, got {motor}")
    _ = franka.resolve_preferred_link_name(PANDA_EE_CANDIDATES, "hand")
    id_map = _by_id_map(sim)

    wall0 = time.monotonic()
    for i in range(n):
        if not args.no_viewer:
            scene = sim.get_scene()
            viewer = getattr(scene, "viewer", None) if scene is not None else None
            if (
                viewer is not None
                and hasattr(viewer, "is_alive")
                and not viewer.is_alive()
            ):
                print("[replay] viewer closed", flush=True)
                break
        q = robot_q[i]
        if q.size >= 9 and np.isfinite(q[:9]).all():
            cmd = q[:9].astype(float).tolist()
            franka.set_dofs_position(cmd, motor)
            franka.control_joint_positions(cmd, joint_indices=motor)
        for j, oid in enumerate(object_ids):
            ent = id_map.get(oid)
            if ent is None:
                continue
            if j >= obj_pos.shape[1]:
                break
            pos = obj_pos[i, j]
            quat = obj_quat[i, j]
            if np.isfinite(pos).all():
                ent.set_position(pos.astype(float).tolist())
            if np.isfinite(quat).all():
                ent.set_rotation(quat.astype(float).tolist())
        sim.step()
        target = wall0 + float(t[i]) / float(args.speed)
        delay = target - time.monotonic()
        if delay > 0:
            time.sleep(delay)

    print("[replay] done", flush=True)
    sim.close_scene()


if __name__ == "__main__":
    main()
