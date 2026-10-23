"""
Unisis：LIBERO（robosuite / MuJoCo）后端示例，可选 Unity 同步，默认带 SmolVLA 子进程 autopilot。

运行（仓库根目录，先 ``conda activate`` 进你的 libero 环境）::

    python examples/libero_mujoco_backend_demo.py

若策略不在默认路径，可先设置（一次性）::

    export SMOLVLA_PYTHON=/opt/anaconda3/envs/smolvla310/bin/python
    python examples/libero_mujoco_backend_demo.py

默认跑什么任务
    环境变量 ``LIBERO_SUITE`` 默认 ``libero_goal``，``LIBERO_TASK_ID`` 默认 ``0``。
    对应当前仓库内 LIBERO 任务表：第 0 项为
    ``open_the_middle_drawer_of_the_cabinet``，语言指令为
    ``open the middle drawer of the cabinet``（启动后也会打印 task / instruction）。

步数与时长上界
    主循环 ``for step_i in range(horizon)``，``HORIZON`` 默认 ``3000``（步）；
    控制步频 ``HZ`` 默认 ``20``（Hz）。仅作上界时，最长约 ``HORIZON / HZ`` 秒；
    实际墙钟受推理速度影响；随时按 ``q`` 退出。

从哪里改
    - 任务：环境变量 ``LIBERO_SUITE``、``LIBERO_TASK_ID``
    - 步数 / 频率：``HORIZON``、``HZ``
    - 键盘灵敏度：``POS_STEP``、``ROT_STEP``
    - 关闭 Unity：``--no-client``；仅手动：``--no-policy``
    - 策略模型 / Python：``--policy-model``、``--policy-server-python`` 或 ``SMOLVLA_MODEL``、``SMOLVLA_PYTHON``
"""

import os
import time

import numpy as np

import sys
from pathlib import Path
import argparse
import json
import base64
import subprocess
import atexit
import threading
import queue
from datetime import datetime

# Allow running without installing the package
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from unisis import Unisis
from unisis.engine.config import Device, ServiceConfig, load_default


def main():
    raise SystemExit(
        "Unisis(backend='libero') was removed from the engine registry: "
        "LIBERO is a benchmark suite, not a physics backend. "
        "Use backend='genesis' (or later mujoco) with examples/synthesis/libero "
        "and examples/teleop/realsense/LIBERO instead."
    )
    parser = argparse.ArgumentParser(description="Unisis LIBERO backend demo (robosuite+mujoco).")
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
        help="Disable policy autopilot (manual control only).",
    )
    parser.add_argument(
        "--policy-server-python",
        default=os.environ.get("SMOLVLA_PYTHON", "/opt/anaconda3/envs/smolvla310/bin/python"),
        help="Python (e.g. smolvla310) used to run examples/smolvla_policy_worker.py.",
    )
    parser.add_argument(
        "--policy-model",
        default=os.environ.get("SMOLVLA_MODEL", "HuggingFaceVLA/smolvla_libero"),
        help="Model id for policy server (used when auto-starting).",
    )
    parser.add_argument(
        "--unity-port",
        type=int,
        default=8888,
        help="Unity sync TCP port to listen on (overrides config.yaml service.port).",
    )
    parser.add_argument(
        "--mesh-port",
        type=int,
        default=8889,
        help="Mesh HTTP port to serve unity_mesh_data (overrides config.yaml service.mesh_http_port).",
    )
    args = parser.parse_args()

    # Choose a LIBERO task via env vars
    suite = os.environ.get("LIBERO_SUITE", "libero_goal")
    task_id = int(os.environ.get("LIBERO_TASK_ID", "0"))
    hz = int(os.environ.get("HZ", "20"))
    horizon = int(os.environ.get("HORIZON", "3000"))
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

    # Default: CPU (safer on laptops); Unity sync enabled unless --no-client.
    sim = Unisis(backend="libero", service=service, device=Device.CPU)
    print("engine_is_available:", sim._backend.is_available(), flush=True)  # type: ignore[attr-defined]
    # Add a placeholder MJCF entity so Unity sync can request mesh/state (LIBERO owns the real scene).
    sim.add_entity({"id": "libero_env", "type": "mjcf"})
    sim.initialize()
    print("creating scene...", flush=True)
    scene = sim.create_scene(
        add_default_ground=False,
        enable_unity_sync=enable_unity,
        suite=suite,
        task_id=task_id,
        control_freq=hz,
        horizon=horizon,
    )

    # Lazy-build happens on first step; call build explicitly so we can print task metadata
    print("building scene...", flush=True)
    scene.build()
    print("backend:", "libero (robosuite+mujoco)")
    print("suite:", suite, "task_id:", task_id)
    print("task:", getattr(scene, "task_name", ""))
    print("instruction:", getattr(scene, "task_language", ""))
    print("hz:", hz, "horizon:", horizon)
    print("keys: P autopilot toggle | Q quit | Space gripper | WASD/RF move | UO/IK/JL rotate")

    import cv2

    win = "Unisis LIBERO backend demo"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 640, 640)

    autopilot = False
    gripper = 1.0
    # Keyboard sensitivity (bigger = more responsive).
    # Defaults tuned for macOS key repeat + 20Hz stepping.
    pos_step = float(os.environ.get("POS_STEP", "0.15"))
    rot_step = float(os.environ.get("ROT_STEP", "0.75"))
    print("keyboard:", f"POS_STEP={pos_step}", f"ROT_STEP={rot_step}", flush=True)
    dt_ms = int(max(1, 1000 / hz))
    action = np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float32)

    # ---------------- Policy autopilot (SmolVLA worker subprocess) ----------------
    # Default behavior: policy enabled and ON at start (no need to press P).
    policy_proc = None
    policy_infer_thread = None
    policy_stop = threading.Event()
    obs_q: "queue.Queue[dict]" = queue.Queue(maxsize=1)
    policy_lock = threading.Lock()
    policy_state = {
        "last_act": np.zeros(7, dtype=np.float32),
        "last_infer_s": None,
        "last_policy_step": -1,
    }

    def _pack_img(arr: np.ndarray) -> dict:
        arr = np.asarray(arr)
        return {
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "data_b64": base64.b64encode(arr.tobytes()).decode("utf-8"),
        }

    def _build_policy_payload(obs: dict, instr: str) -> dict:
        return {
            "task": instr,
            "obs": {
                "agentview_image": _pack_img(obs["agentview_image"]),
                "robot0_eye_in_hand_image": _pack_img(obs["robot0_eye_in_hand_image"]),
                "robot0_eef_pos": np.asarray(obs["robot0_eef_pos"], dtype=np.float32).reshape(3).tolist(),
                "robot0_eef_quat": np.asarray(obs["robot0_eef_quat"], dtype=np.float32).reshape(4).tolist(),
                "robot0_gripper_qpos": np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32).reshape(2).tolist(),
            },
        }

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

    def _policy_infer_loop():
        """Background thread: never block the main sim/UI loop on subprocess IO."""
        assert policy_proc is not None
        assert policy_proc.stdin is not None and policy_proc.stdout is not None
        while not policy_stop.is_set():
            try:
                item = obs_q.get(timeout=0.1)
            except queue.Empty:
                continue
            t0 = time.time()
            try:
                obs = item["obs"]
                instr = item["instr"]
                step_local = int(item["step"])
                if not isinstance(obs, dict):
                    continue
                payload = _build_policy_payload(obs, instr)
                policy_proc.stdin.write(json.dumps(payload) + "\n")
                policy_proc.stdin.flush()
                out = policy_proc.stdout.readline().strip()
                if out.startswith("{") and '"error"' in out:
                    raise RuntimeError(out)
                act = json.loads(out)
                if not (isinstance(act, list) and len(act) >= 7):
                    continue
                act7 = np.array(act[:7], dtype=np.float32)
                with policy_lock:
                    policy_state["last_act"][:] = act7
                    policy_state["last_infer_s"] = time.time() - t0
                    policy_state["last_policy_step"] = step_local
            except Exception as e:
                print(f"[policy] infer thread: {e}", flush=True)

    def _wait_policy_worker_ready(proc: subprocess.Popen, log_path: str, timeout_s: float = 600.0) -> dict:
        """Read lines until JSON handshake {"ready": true} (and optional device); skip HF/tqdm noise on stdout."""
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

    def _cleanup_policy_proc():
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
            worker = os.path.join(str(_ROOT), "examples", "smolvla_policy_worker.py")
            if not py or not os.path.exists(py):
                raise RuntimeError(f"policy python not found: {py}")
            if not os.path.exists(worker):
                raise RuntimeError(f"policy worker not found: {worker}")
            log_dir = os.path.join(str(_ROOT), ".unisis_logs")
            os.makedirs(log_dir, exist_ok=True)
            log_path = os.path.join(
                log_dir,
                f"smolvla_policy_worker_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log",
            )
            lf = open(log_path, "w", encoding="utf-8")
            policy_proc = subprocess.Popen(
                [py, "-u", worker, "--model", args.policy_model, "--device", "mps"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=lf,
                cwd=str(_ROOT),
                text=True,
                bufsize=1,
            )
            print(
                "[policy] Loading SmolVLA (first run can take several minutes)… see",
                log_path,
                flush=True,
            )
            ready = _wait_policy_worker_ready(policy_proc, log_path)
            dev = (ready or {}).get("device", "?")
            print(f"[policy] worker device (torch): {dev}", flush=True)
            policy_infer_thread = threading.Thread(target=_policy_infer_loop, daemon=True)
            policy_infer_thread.start()
            autopilot = True
            print("[policy] Autopilot ON (async infer thread)", flush=True)
        except Exception as e:
            print(f"[policy] Remote policy init failed: {e}; fallback to manual.", flush=True)
            _cleanup_policy_proc()

    for step_i in range(horizon):
        # Step first so Unity receives mesh/state ASAP after connect.
        if enable_unity:
            sim.step(action=action.tolist())  # Unisis step triggers Unity command pump + sync
            obs = scene.obs
            reward, done, info = 0.0, False, {}
        else:
            obs, reward, done, info = scene.step(action=action.tolist())

        # Policy: async worker updates policy_state; main never blocks on subprocess (keeps UI fluid).
        if autopilot and policy_proc is not None and policy_infer_thread is not None:
            try:
                instr = getattr(scene, "task_language", "") or getattr(scene, "task_name", "") or ""
                if isinstance(obs, dict):
                    _try_put_latest(obs_q, {"obs": obs, "instr": instr, "step": step_i})
                    with policy_lock:
                        action = policy_state["last_act"].copy()
            except Exception as e:
                print(f"[policy] step failed: {e}; switching to manual.", flush=True)
                autopilot = False
                _cleanup_policy_proc()

        rgb = scene.render_rgb()
        if rgb is not None:
            frame = rgb[::-1, :, ::-1].copy()
            cv2.imshow(win, frame)

        key_ex = cv2.waitKeyEx(dt_ms)
        key = key_ex & 0xFF
        if key in (ord("q"), ord("Q")):
            break
        if key in (ord("p"), ord("P")):
            autopilot = not autopilot
            print("[mode]", "autopilot" if autopilot else "manual", flush=True)
        if key == ord(" "):
            gripper *= -1.0

        if not autopilot:
            # Manual control in OSC_POSE delta space (must not overwrite policy actions)
            dpos = np.zeros(3, dtype=np.float32)
            drot = np.zeros(3, dtype=np.float32)

            if key_ex in (63232,):  # up
                dpos[0] += pos_step
            elif key_ex in (63233,):  # down
                dpos[0] -= pos_step
            elif key_ex in (63234,):  # left
                dpos[1] += pos_step
            elif key_ex in (63235,):  # right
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

            action = np.zeros((7,), dtype=np.float32)
            action[0:3] = dpos
            action[3:6] = drot
            action[6] = gripper

        if autopilot and step_i % max(1, hz) == 0:
            with policy_lock:
                li = policy_state["last_infer_s"]
                lp = policy_state["last_policy_step"]
                la = policy_state["last_act"]
            if li is not None:
                print(
                    f"[policy] last_infer={li:.2f}s last_step={lp} ||a||={float(np.linalg.norm(la[:6])):.4f}",
                    flush=True,
                )

        if done:
            print("[done]", "reward=", reward, "info=", info, flush=True)
            break

    cv2.destroyAllWindows()
    sim.close_scene()
    _cleanup_policy_proc()


if __name__ == "__main__":
    main()

