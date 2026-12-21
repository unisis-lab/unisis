"""
Stacked cubes + scene camera -> MP4.

- **Default (no flag):** MP4 pixels come from the **Genesis / physics** scene camera — **not**
  the Unity Game view. Same pose as configured, but rendered by Genesis.
- **Unity pixels:** pass ``--unity-rgb`` to record from the Unity client (TCP per frame; may
  freeze on some setups).

Run (Genesis camera):
  uv run python examples/basic/record_unity_video.py -c

Run (Unity renderer):
  uv run python examples/basic/record_unity_video.py -c --unity-rgb

DEBUG_BISECT_PLAIN_LOOP_ONLY=True: step loop only, no MP4. imageio runs after ``close_scene()``.

**Unity click / external forces:** Handled through ``step`` → ``process_commands``. Requires Unity sync (no ``--no-client``).

Differences that affect *feel*:
- **Run length:** edit ``DEFAULT_RECORD_STEPS`` (and ``WARMUP_STEPS``) at the top of this file.
- **``--unity-rgb``:** every sim step asks Unity for a full camera frame; Unity’s main thread
  spends time in capture each frame, so clicks/forces can feel laggy compared with state synchronization alone.
- **``SIM_DT``** is 0.01 s for contact/impulse scaling.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# Defaults so Genesis vs Unity files are not confused (user was opening the wrong MP4).
_DEFAULT_OUT_GENESIS = os.path.join(
    _PROJECT_ROOT, "outputs", "videos", "stack_cubes_genesis.mp4"
)
_DEFAULT_OUT_UNITY = os.path.join(
    _PROJECT_ROOT, "outputs", "videos", "stack_cubes_unity.mp4"
)

from unisis import Unisis
from unisis.engine.config import (
    CameraConfig,
    Device,
    FrameSource,
    RigidOptionsConfig,
    SimOptionsConfig,
)

SIM_DT = 0.02
N_CUBES = 5
CUBE_SIZE = 0.1
DEFAULT_RECORD_STEPS = 100
WARMUP_STEPS = 20
UNITY_WAIT_SEC = 300.0

# Bisect: True = plain step loop only (no MP4). False = normal Unity-frame recording.
DEBUG_BISECT_PLAIN_LOOP_ONLY = False

# Steps for DEBUG_BISECT_PLAIN_LOOP_ONLY
DEBUG_PLAIN_STEPS = 250

_CUBE_COLORS = (
    (0.92, 0.35, 0.28, 1.0),
    (0.95, 0.65, 0.22, 1.0),
    (0.42, 0.72, 0.38, 1.0),
    (0.35, 0.55, 0.92, 1.0),
    (0.75, 0.45, 0.85, 1.0),
)


def _unity_connected(sim: Unisis) -> bool:
    plug = getattr(sim, "_unity_plugin", None)
    if plug is None:
        return False
    tr = getattr(plug.server, "transport", None)
    if tr is None:
        return False
    try:
        return bool(getattr(tr, "is_connected", lambda: False)())
    except Exception:
        return False


def _wait_for_unity(sim: Unisis, timeout_s: float) -> bool:
    t0 = time.time()
    print(
        "[record_unity_video] Waiting for Unity TCP connection "
        f"(timeout {timeout_s:.0f}s). Start Unity and connect."
    )
    while time.time() - t0 < timeout_s:
        if _unity_connected(sim):
            print("[record_unity_video] Unity connected.")
            return True
        time.sleep(0.15)
    return False


def _resize_rgb_nn_uint8(rgb: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """HxWx3 RGB — nearest-neighbor resize, numpy only (no torch/cv2)."""
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8:
        rgb = (rgb.astype(np.float64) * 255.0).clip(0, 255).astype(np.uint8)
    ih, iw = rgb.shape[0], rgb.shape[1]
    if ih == out_h and iw == out_w:
        return rgb
    ys = np.linspace(0, ih - 1, out_h, dtype=np.float64).round().astype(np.intp)
    xs = np.linspace(0, iw - 1, out_w, dtype=np.float64).round().astype(np.intp)
    return rgb[np.ix_(ys, xs)]


def _write_mp4_after_close(out_path: str, frames: list[np.ndarray], fps: float) -> None:
    """Call only after Genesis teardown; loads imageio/ffmpeg here."""
    if not frames:
        print("[record_unity_video] No frames captured; skipping MP4.")
        return
    try:
        import imageio.v2 as imageio
    except ImportError as e:
        print(
            "[record_unity_video] ERROR: imageio required. "
            f"Install: uv pip install 'imageio[ffmpeg]' ({e})"
        )
        sys.exit(1)
    try:
        try:
            w = imageio.get_writer(out_path, fps=float(fps), codec="libx264")
        except Exception:
            w = imageio.get_writer(out_path, fps=float(fps))
        try:
            for fr in frames:
                w.append_data(fr)
        finally:
            w.close()
    except Exception as e:
        print(f"[record_unity_video] ERROR writing MP4: {e}")
        sys.exit(1)
    print(f"[record_unity_video] Wrote {len(frames)} frames -> {out_path}")


_BACKEND_ALIASES = {
    "g": "genesis",
    "genesis": "genesis",
    "n": "newton",
    "newton": "newton",
    "m": "mujoco",
    "mujoco": "mujoco",
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="record_unity_video: Physics / Unity RGB -> MP4 (Genesis / Newton / MuJoCo + scene camera, stacked cubes)."
    )
    parser.add_argument(
        "-b",
        "--backend",
        choices=tuple(_BACKEND_ALIASES.keys()),
        default="g",
        metavar="g|n|m",
        help="Physics backend: g=genesis (default), n=newton, m=mujoco.",
    )
    parser.add_argument("-c", "--cpu", action="store_true", help="Use CPU (recommended).")
    parser.add_argument("--gpu", action="store_true", help="Use GPU (explicit opt-in).")
    parser.add_argument(
        "-v", "--vis", action="store_true", help="Show backend viewer (optional)."
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=DEFAULT_RECORD_STEPS,
        help=f"Number of frames/steps to record (default: {DEFAULT_RECORD_STEPS}).",
    )
    parser.add_argument(
        "--no-client",
        dest="client",
        action="store_false",
        default=True,
        help="Disable Unity TCP sync. OK for default (Genesis) recording; not compatible with --unity-rgb.",
    )
    parser.add_argument(
        "--unity-rgb",
        action="store_true",
        help=(
            "Record from Unity's renderer (TCP per frame). Default: Genesis scene camera (PHYSICS), "
            "no Unity round-trip in the loop."
        ),
    )
    parser.add_argument(
        "--output",
        type=str,
        default=_DEFAULT_OUT_GENESIS,
        help=f"Output MP4 path. Default: {_DEFAULT_OUT_GENESIS}; with --unity-rgb remaps to stack_cubes_unity.mp4 unless you set this explicitly.",
    )
    parser.add_argument(
        "--video-fps",
        type=float,
        default=30.0,
        help="FPS written to the MP4 (playback speed; default 30).",
    )
    parser.add_argument(
        "--unity-timeout",
        type=float,
        default=UNITY_WAIT_SEC,
        help="Seconds to wait for Unity before aborting.",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=WARMUP_STEPS,
        help="Sim steps after Unity connects before recording (default: 20).",
    )
    parser.add_argument(
        "--frame-timeout",
        type=float,
        default=2.0,
        help="Per-frame Unity fetch timeout (seconds).",
    )
    args = parser.parse_args()

    out_arg = os.path.abspath(args.output)
    gen_abs = os.path.abspath(_DEFAULT_OUT_GENESIS)
    if args.unity_rgb and out_arg == gen_abs:
        args.output = _DEFAULT_OUT_UNITY
    print(
        "[record_unity_video] "
        f"mode={'UNITY_TCP' if args.unity_rgb else 'GENESIS_PHYSICS'} | "
        f"out={os.path.abspath(args.output)}"
    )

    if not args.client and args.unity_rgb:
        print(
            "[record_unity_video] ERROR: --unity-rgb needs Unity sync. "
            "Omit --no-client, or drop --unity-rgb to record Genesis camera only."
        )
        sys.exit(2)

    backend = _BACKEND_ALIASES[args.backend]
    sim_kw: dict = {
        "backend": backend,
        "device": Device.CPU if (args.cpu or not args.gpu) else Device.GPU,
    }
    if not args.client:
        sim_kw["service"] = None
    sim = Unisis(**sim_kw)
    sim.initialize()
    sim.start_sync()

    sim.add_entity({"type": "plane", "position": [0.0, 0.0, 0.0]})
    half = CUBE_SIZE * 0.5
    for i in range(N_CUBES):
        z = half + i * CUBE_SIZE
        sim.add_entity(
            {
                "id": f"stack_cube_{i}",
                "type": "box",
                "size": [CUBE_SIZE, CUBE_SIZE, CUBE_SIZE],
                "position": [0.0, 0.0, z],
                "rotation": [1.0, 0.0, 0.0, 0.0],
                "density": 400.0,
                "collision": True,
                "surface_color": list(_CUBE_COLORS[i]),
            }
        )

    rigid = RigidOptionsConfig(
        iterations=80,
        ls_iterations=80,
        noslip_iterations=4,
        constraint_timeconst=0.01,
        tolerance=1e-6,
    )
    sim_options = SimOptionsConfig(dt=SIM_DT, gravity=(0.0, 0.0, -9.81))

    sim.create_scene(
        auto_build=False,
        camera=CameraConfig(
            camera_pos=(2.2, -2.2, 1.4),
            camera_lookat=(0.0, 0.0, 0.25),
            camera_fov=50,
            max_FPS=60,
        ),
        sim_options=sim_options,
        rigid_options=rigid,
        show_viewer=args.vis,
        enable_unity_sync=bool(args.client),
        add_default_ground=False,
    )

    cam_res = (640, 480)
    cam_handle = sim.add_scene_camera(
        {
            "pos": (2.0, -2.0, 0.55),
            "lookat": (0.0, 0.0, 0.28),
            "res": cam_res,
            "fov": 48.0,
            "near": 0.05,
            "far": 100.0,
            "output": ("rgb",),
            "GUI": False,
        }
    )

    sim.build_scene(sync_entity_pose=True)

    if DEBUG_BISECT_PLAIN_LOOP_ONLY:
        print(
            "[record_unity_video] DEBUG_BISECT_PLAIN_LOOP_ONLY=True: "
            "add_scene_camera is on; skipping _wait_for_unity, warmup, cv2 / Unity frame fetch."
        )

    if DEBUG_BISECT_PLAIN_LOOP_ONLY:
        print("[record_unity_video] DEBUG: skipped _wait_for_unity")
    elif args.unity_rgb:
        if not _wait_for_unity(sim, args.unity_timeout):
            print("[record_unity_video] ERROR: Unity did not connect in time.")
            sim.stop_sync()
            sim.close_scene()
            sys.exit(1)
    else:
        print(
            "[record_unity_video] Recording Genesis camera (PHYSICS); "
            "Unity wait skipped (connect Unity anytime for sync)."
        )

    if DEBUG_BISECT_PLAIN_LOOP_ONLY:
        print("[record_unity_video] DEBUG: skipped warmup")
    else:
        for _ in range(max(0, int(args.warmup_steps))):
            sim.step()
            time.sleep(SIM_DT)

    if DEBUG_BISECT_PLAIN_LOOP_ONLY:
        print(
            f"[record_unity_video] DEBUG: plain sim.step() only ({DEBUG_PLAIN_STEPS} steps). "
            "Set DEBUG_BISECT_PLAIN_LOOP_ONLY=False to restore recording."
        )
        try:
            for step_i in range(DEBUG_PLAIN_STEPS):
                sim.step()
                time.sleep(SIM_DT)
                if step_i % 100 == 0:
                    print(
                        f"[record_unity_video] DEBUG step {step_i}/{DEBUG_PLAIN_STEPS}"
                    )
        finally:
            sim.stop_sync()
            sim.close_scene()
        print("[record_unity_video] DEBUG bisect finished (no MP4).")
        return

    out_path = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    w, h = cam_res[0], cam_res[1]
    frames: list[np.ndarray] = []
    if args.unity_rgb:
        print(
            f"[record_unity_video] Capturing Unity Game view (TCP) | {DEFAULT_RECORD_STEPS} frames; "
            f"~{DEFAULT_RECORD_STEPS * w * h * 3 / (1024**2):.0f} MiB RAM; MP4 after scene close."
        )
    else:
        print(
            f"[record_unity_video] Capturing Genesis scene camera | {DEFAULT_RECORD_STEPS} frames; "
            f"~{DEFAULT_RECORD_STEPS * w * h * 3 / (1024**2):.0f} MiB. "
            f"For Unity pixels use --unity-rgb (see default output filename)."
        )
    try:
        for i in range(int(args.steps)):
            sim.step()
            time.sleep(SIM_DT)
            try:
                if args.unity_rgb:
                    out = sim.get_sensor_output(
                        cam_handle,
                        source=FrameSource.UNITY,
                        timeout_s=float(args.frame_timeout),
                    )
                else:
                    out = sim.get_sensor_output(
                        cam_handle,
                        source=FrameSource.PHYSICS,
                        timeout_s=float(min(args.frame_timeout, 5.0)),
                    )
            except Exception as e:
                print(f"[record_unity_video] Frame {i} fetch failed: {e}")
                continue
            rgb = out.get("rgb")
            if rgb is None:
                continue
            frames.append(_resize_rgb_nn_uint8(rgb, h, w))
            if (i + 1) % 100 == 0:
                print(f"[record_unity_video]  captured {len(frames)} ok (step {i + 1})")
    finally:
        sim.stop_sync()
        sim.close_scene()

    print("[record_unity_video] Genesis closed; encoding MP4 (imageio/ffmpeg)...")
    _write_mp4_after_close(out_path, frames, float(args.video_fps))
    frames.clear()
    print("[record_unity_video] Done.")


if __name__ == "__main__":
    main()
