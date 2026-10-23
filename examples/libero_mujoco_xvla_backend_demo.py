"""
Unisis：LIBERO（robosuite / MuJoCo）后端 + X-VLA（LeRobot ``lerobot/xvla-libero``）子进程 autopilot。

主循环里「是否发新观测给策略、如何从队列取绝对位姿、chunk 之间如何 hold、等待首包时为何用 delta+noop」与
``LIBERO/benchmark_scripts/run_xvla_autopilot_task.py`` 一致；单步推理在 ``examples/xvla_libero_policy_worker.py`` 中
复刻该脚本 ``_worker_loop`` 内的 ``preprocess_observation → env_pre → policy_pre → select_action → policy_post → env_post``。

运行（仓库根目录）::

    uv sync --extra libero
    uv run --extra libero python examples/libero_mujoco_xvla_backend_demo.py

可选：``LIBERO_SUITE``、``LIBERO_TASK_ID``、``XVLA_MODEL``、``DEVICE``、``N_ACTION_STEPS``、``POLICY_HZ``、
``NUM_STEPS_WAIT``、``FLIP_INPUT``、``SWAP_CAMERAS``（含义与 benchmark 脚本相同）。

默认策略进程使用当前解释器（``sys.executable``）；若需独立环境，可设 ``XVLA_PYTHON`` 或 ``--policy-server-python``。
"""

from __future__ import annotations

import argparse
import atexit
import base64
import json
import os
import queue
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from unisis import Unisis
from unisis.engine.config import Device, ServiceConfig, load_default


def main() -> None:
    raise SystemExit(
        "Unisis(backend='libero') was removed from the engine registry: "
        "LIBERO is a benchmark suite, not a physics backend. "
        "Use backend='genesis' (or later mujoco) with examples/synthesis/libero "
        "and examples/teleop/realsense/LIBERO instead."
    )
    parser = argparse.ArgumentParser(description="Unisis LIBERO + X-VLA (LeRobot) demo.")
    parser.add_argument(
        "--no-client",
        dest="client",
        action="store_false",
        default=True,
        help="Disable Unity sync (run LIBERO env standalone).",
    )
    parser.add_argument(
        "--no-policy",
        dest="policy",
        action="store_false",
        default=True,
        help="Disable X-VLA autopilot (manual control only).",
    )
    parser.add_argument(
        "--policy-server-python",
        default=os.environ.get("XVLA_PYTHON", sys.executable),
        help="Python used to run examples/xvla_libero_policy_worker.py (default: current interpreter).",
    )
    parser.add_argument(
        "--policy-model",
        default=os.environ.get("XVLA_MODEL", "lerobot/xvla-libero"),
        help="LeRobot X-VLA model id.",
    )
    parser.add_argument(
        "--policy-device",
        default=os.environ.get("DEVICE", "cpu"),
        help="Policy worker torch device: cpu|mps|cuda|auto (default cpu).",
    )
    parser.add_argument(
        "--unity-port",
        type=int,
        default=8888,
        help="Unity sync TCP port.",
    )
    parser.add_argument(
        "--mesh-port",
        type=int,
        default=8889,
        help="Mesh HTTP port.",
    )
    args = parser.parse_args()

    suite = os.environ.get("LIBERO_SUITE", "libero_spatial")
    task_id = int(os.environ.get("LIBERO_TASK_ID", "0"))
    hz = float(os.environ.get("HZ", "20"))
    horizon = int(os.environ.get("HORIZON", "5000"))
    n_action_steps = int(os.environ.get("N_ACTION_STEPS", "30"))
    policy_hz = float(
        os.environ.get("POLICY_HZ", str(max(1e-6, hz / max(1, n_action_steps))))
    )
    num_steps_wait = int(os.environ.get("NUM_STEPS_WAIT", "10"))
    flip_input = os.environ.get("FLIP_INPUT", "0") == "1"
    swap_cameras = os.environ.get("SWAP_CAMERAS", "0") == "1"
    pos_step = float(os.environ.get("POS_STEP", "0.20"))
    rot_step = float(os.environ.get("ROT_STEP", "0.30"))

    enable_unity = bool(args.client)

    cfg = load_default()
    if enable_unity:
        base = cfg["service"]
        service = ServiceConfig(
            host=base.host,
            port=int(args.unity_port),
            mesh_http_port=int(args.mesh_port),
            mesh_url_host=base.mesh_url_host,
        )
    else:
        service = None

    sim = Unisis(backend="libero", service=service, device=Device.CPU)
    print("engine_is_available:", sim._backend.is_available(), flush=True)  # type: ignore[attr-defined]
    sim.add_entity({"id": "libero_env", "type": "mjcf"})
    sim.initialize()
    print("creating scene...", flush=True)
    scene = sim.create_scene(
        add_default_ground=False,
        enable_unity_sync=enable_unity,
        suite=suite,
        task_id=task_id,
        control_freq=int(round(hz)),
        horizon=horizon,
    )
    print("building scene...", flush=True)
    scene.build()
    print("backend:", "libero (robosuite+mujoco)")
    print("suite:", suite, "task_id:", task_id)
    print("task:", getattr(scene, "task_name", ""))
    print("instruction:", getattr(scene, "task_language", ""))
    print("hz:", hz, "horizon:", horizon, "n_action_steps:", n_action_steps, "policy_hz:", policy_hz, flush=True)
    print(
        "keys: P autopilot | Q quit | Space gripper | WASD/RF move | UO/IK/JL rotate",
        flush=True,
    )

    libero_dummy_action = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
    for _ in range(max(0, num_steps_wait)):
        if enable_unity:
            sim.step(action=libero_dummy_action.tolist())
        else:
            scene.step(libero_dummy_action.tolist())
    for robot in scene.env.robots:
        robot.controller.use_delta = True

    import cv2

    win = "Unisis LIBERO + X-VLA"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 640, 640)

    dt_ms = int(max(1, (1.0 / hz) * 1000))
    gripper = 1.0
    autopilot = False
    prev_autopilot = autopilot
    next_policy_t = time.time()
    action_queue: list[np.ndarray] = []
    queue_lock = threading.Lock()
    last_policy_abs: np.ndarray | None = None
    last_infer_s: float | None = None
    last_policy_step = -1
    obs_q: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=1)
    policy_proc: subprocess.Popen | None = None
    policy_infer_thread: threading.Thread | None = None
    policy_stop = threading.Event()

    def _pack_img(arr: np.ndarray) -> dict:
        arr = np.asarray(arr)
        return {
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "data_b64": base64.b64encode(arr.tobytes()).decode("utf-8"),
        }

    def _build_xvla_payload(raw_obs: dict, task_text: str, step_i: int) -> dict:
        env = scene.env
        mat = np.asarray(env.robots[0].controller.ee_ori_mat, dtype=np.float64)
        obs_j: Dict[str, Any] = {
            "agentview_image": _pack_img(raw_obs["agentview_image"]),
            "robot0_eye_in_hand_image": _pack_img(raw_obs["robot0_eye_in_hand_image"]),
            "robot0_eef_pos": np.asarray(raw_obs["robot0_eef_pos"], dtype=np.float32).reshape(3).tolist(),
            "robot0_eef_quat": np.asarray(raw_obs["robot0_eef_quat"], dtype=np.float32).reshape(4).tolist(),
            "robot0_gripper_qpos": np.asarray(raw_obs["robot0_gripper_qpos"], dtype=np.float32).reshape(-1).tolist(),
            "robot0_eef_mat": mat.reshape(3, 3).tolist(),
        }
        for k in ("robot0_gripper_qvel", "robot0_joint_pos", "robot0_joint_vel"):
            if k in raw_obs and raw_obs[k] is not None:
                obs_j[k] = np.asarray(raw_obs[k], dtype=np.float32).reshape(-1).tolist()
        return {"task": task_text, "step": step_i, "obs": obs_j}

    def _try_put_latest(q: "queue.Queue[dict]", item: dict) -> None:
        try:
            while True:
                q.get_nowait()
        except queue.Empty:
            pass
        try:
            q.put_nowait(item)
        except queue.Full:
            pass

    def _wait_policy_worker_ready(proc: subprocess.Popen, log_path: str, timeout_s: float = 600.0) -> dict:
        t0 = time.time()
        if proc.stdout is None:
            raise RuntimeError("policy worker has no stdout pipe")
        while time.time() - t0 < timeout_s:
            if proc.poll() is not None:
                raise RuntimeError(f"policy worker exited early code={proc.returncode} (log: {log_path})")
            line = proc.stdout.readline()
            if not line:
                time.sleep(0.02)
                continue
            s = line.strip()
            if not s:
                continue
            try:
                b = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(b, dict) and b.get("ready") is True:
                return b
        raise RuntimeError(f"policy worker ready timeout after {timeout_s:.0f}s (log: {log_path})")

    def _policy_infer_loop() -> None:
        nonlocal last_infer_s, last_policy_step
        assert policy_proc is not None
        assert policy_proc.stdin is not None and policy_proc.stdout is not None
        while not policy_stop.is_set():
            try:
                item = obs_q.get(timeout=0.1)
            except queue.Empty:
                continue
            t0 = time.time()
            try:
                obs_local = item["obs"]
                step_local = int(item["step"])
                task_text_local = str(item.get("task") or "")
                payload = _build_xvla_payload(obs_local, task_text_local, step_local)
                policy_proc.stdin.write(json.dumps(payload) + "\n")
                policy_proc.stdin.flush()
                out = policy_proc.stdout.readline().strip()
                obj = json.loads(out)
                if isinstance(obj, dict) and obj.get("error"):
                    raise RuntimeError(str(obj["error"]))
                chunk = obj.get("chunk")
                if not isinstance(chunk, list) or not chunk:
                    raise RuntimeError(f"invalid worker response: {out[:500]}")
                rows = [np.asarray(row, dtype=np.float32).reshape(7) for row in chunk]
                with queue_lock:
                    action_queue[:] = rows
                last_policy_step = step_local
            except Exception as e:
                print(f"[policy] infer thread: {e}", flush=True)
            last_infer_s = time.time() - t0

    def _cleanup_policy_proc() -> None:
        nonlocal policy_proc, policy_infer_thread
        policy_stop.set()
        if policy_infer_thread is not None and policy_infer_thread.is_alive():
            policy_infer_thread.join(timeout=3.0)
        policy_infer_thread = None
        if policy_proc is None:
            return
        try:
            policy_proc.terminate()
        except Exception:
            pass
        policy_proc = None

    atexit.register(_cleanup_policy_proc)

    if args.policy:
        try:
            py = args.policy_server_python
            worker = os.path.join(str(_ROOT), "examples", "xvla_libero_policy_worker.py")
            if not py or not os.path.exists(py):
                raise RuntimeError(f"policy python not found: {py}")
            if not os.path.exists(worker):
                raise RuntimeError(f"policy worker not found: {worker}")
            log_dir = os.path.join(str(_ROOT), ".unisis_logs")
            os.makedirs(log_dir, exist_ok=True)
            log_path = os.path.join(
                log_dir,
                f"xvla_policy_worker_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log",
            )
            lf = open(log_path, "w", encoding="utf-8")
            policy_proc = subprocess.Popen(
                [
                    py,
                    "-u",
                    worker,
                    "--model",
                    args.policy_model,
                    "--device",
                    args.policy_device,
                    "--n-action-steps",
                    str(n_action_steps),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=lf,
                cwd=str(_ROOT),
                text=True,
                bufsize=1,
            )
            print("[policy] Loading X-VLA (first run can take several minutes)… see", log_path, flush=True)
            ready = _wait_policy_worker_ready(policy_proc, log_path)
            dev = (ready or {}).get("device", "?")
            print(f"[policy] worker device (torch): {dev}", flush=True)
            policy_infer_thread = threading.Thread(target=_policy_infer_loop, daemon=True)
            policy_infer_thread.start()
            autopilot = True
            prev_autopilot = autopilot
            for robot in scene.env.robots:
                robot.controller.use_delta = not autopilot
            print("[policy] Autopilot ON (async infer thread)", flush=True)
        except Exception as e:
            print(f"[policy] X-VLA init failed: {e}; manual only.", flush=True)
            _cleanup_policy_proc()

    obs = scene.obs
    if not isinstance(obs, dict):
        raise RuntimeError("scene.obs must be a dict after build/settle")

    for step_i in range(horizon):
        frame = obs["agentview_image"][::-1, :, ::-1].copy()
        cv2.putText(
            frame,
            f"mode={'AUTO' if autopilot else 'MANUAL'}  policy_hz={policy_hz:g}",
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0) if autopilot else (0, 200, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow(win, frame)
        key_ex = cv2.waitKeyEx(dt_ms)
        key = key_ex & 0xFF

        if key in (ord("q"), ord("Q")):
            break
        if key in (ord("p"), ord("P")):
            autopilot = not autopilot
            if not autopilot:
                last_policy_abs = None
                for robot in scene.env.robots:
                    robot.controller.use_delta = True
            print("[mode]", "autopilot" if autopilot else "manual", flush=True)
        if autopilot and not prev_autopilot:
            next_policy_t = time.time()
        prev_autopilot = autopilot
        if key == ord(" "):
            gripper *= -1.0

        if autopilot:
            instr = getattr(scene, "task_language", "") or getattr(scene, "task_name", "") or ""
            with queue_lock:
                q_empty = len(action_queue) == 0
            if (
                policy_proc is not None
                and policy_infer_thread is not None
                and q_empty
                and time.time() >= next_policy_t
            ):
                o = dict(obs)
                if flip_input:
                    o["agentview_image"] = o["agentview_image"][::-1]
                    o["robot0_eye_in_hand_image"] = o["robot0_eye_in_hand_image"][::-1]
                if swap_cameras:
                    o["agentview_image"], o["robot0_eye_in_hand_image"] = (
                        o["robot0_eye_in_hand_image"],
                        o["agentview_image"],
                    )
                _try_put_latest(
                    obs_q,
                    {"obs": o, "task": instr, "step": step_i},
                )
                next_policy_t = time.time() + 1.0 / max(1e-6, policy_hz)

            with queue_lock:
                has_q = len(action_queue) > 0
            if has_q:
                with queue_lock:
                    act = action_queue.pop(0)
                last_policy_abs = act.copy()
                for robot in scene.env.robots:
                    robot.controller.use_delta = False
            elif last_policy_abs is not None:
                act = last_policy_abs.copy()
                for robot in scene.env.robots:
                    robot.controller.use_delta = False
            else:
                act = libero_dummy_action.copy()
                for robot in scene.env.robots:
                    robot.controller.use_delta = True
            if last_infer_s is not None and step_i % int(max(1, hz)) == 0:
                print(
                    f"[policy] last_infer={last_infer_s:.2f}s last_step={last_policy_step} ||a||={float(np.linalg.norm(act[:6])):.4f}",
                    flush=True,
                )
        else:
            dpos = np.zeros(3, dtype=np.float32)
            drot = np.zeros(3, dtype=np.float32)
            if key_ex in (63232,):
                dpos[0] += pos_step
            elif key_ex in (63233,):
                dpos[0] -= pos_step
            elif key_ex in (63234,):
                dpos[1] += pos_step
            elif key_ex in (63235,):
                dpos[1] -= pos_step
            elif key in (ord("w"), ord("W")):
                dpos[0] += pos_step
            elif key in (ord("s"), ord("S")):
                dpos[0] -= pos_step
            elif key in (ord("a"), ord("A")):
                dpos[1] += pos_step
            elif key in (ord("d"), ord("D")):
                dpos[1] -= pos_step
            elif key in (ord("r"), ord("R")):
                dpos[2] += pos_step
            elif key in (ord("f"), ord("F")):
                dpos[2] -= pos_step
            elif key in (ord("u"), ord("U")):
                drot[0] += rot_step
            elif key in (ord("o"), ord("O")):
                drot[0] -= rot_step
            elif key in (ord("i"), ord("I")):
                drot[1] += rot_step
            elif key in (ord("k"), ord("K")):
                drot[1] -= rot_step
            elif key in (ord("j"), ord("J")):
                drot[2] += rot_step
            elif key in (ord("l"), ord("L")):
                drot[2] -= rot_step

            act = np.zeros((7,), dtype=np.float32)
            act[0:3] = dpos
            act[3:6] = drot
            act[6] = gripper

        if enable_unity:
            sim.step(action=act.tolist())
            obs = scene.obs
            reward, done, info = 0.0, False, {}
        else:
            obs, reward, done, info = scene.step(act.tolist())

        if done:
            print("[done]", "reward=", reward, "info=", info, flush=True)
            break

    cv2.destroyAllWindows()
    sim.close_scene()
    _cleanup_policy_proc()


if __name__ == "__main__":
    main()
