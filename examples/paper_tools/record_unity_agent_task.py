"""Record a trusted agent run(env, event) task in a macOS UnisisRender window.

This captures only the specified window, without microphone or desktop capture.
Start UnisisRender first and use its matching TCP port. The agent script is
executable Python; inspect it before running. Output must have a .mov suffix.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import signal
import subprocess
import sys
import time
from pathlib import Path

from examples.basic.record_unity_video_g import _wait_for_unity
from examples.synthesis.demo.franka_alphabet_soup_basket_demo import apply_unity_port
from unisis.engine.config import Device
from unisis.synthesis.utils import BaseEnvConfig, UnisisBaseEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("agent_script", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window-id", type=int, required=True)
    parser.add_argument("--port", type=int, default=9940)
    parser.add_argument("--capture-seconds", type=int, default=120)
    args = parser.parse_args()
    if sys.platform != "darwin":
        parser.error("Window recording requires macOS screencapture")
    if args.output.suffix != ".mov" or args.output.exists():
        parser.error("--output must be a new .mov file")
    spec = importlib.util.spec_from_file_location(
        "recorded_agent_task", args.agent_script
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    env = UnisisBaseEnv(
        BaseEnvConfig(
            device=Device.CPU,
            genesis_precision="32",
            show_viewer=False,
            enable_unity_sync=True,
        )
    )
    events = []
    recording = None
    started = None

    def event(label):
        row = {
            "seconds": round(time.monotonic() - started, 3),
            "step": env.sim.get_step_count(),
            "label": label,
        }
        events.append(row)
        args.output.with_suffix(".events.json").write_text(json.dumps(events, indent=2))
        print("PHASE " + json.dumps(row), flush=True)

    def hold(seconds):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            env.pump_interactive_ui()
            time.sleep(0.02)

    try:
        apply_unity_port(env, args.port)
        env.load_scene_from_yaml(args.scene, auto_build=False, load_sensors=False)
        env.sim.set_unity_scene_cache_meta(
            cache_profile="readme_pick_place", sync_port=args.port
        )
        env.build_scene()
        if not _wait_for_unity(env.sim, 60):
            raise TimeoutError("Start UnisisRender with the matching connection port")
        env.sim._unity_plugin.server.set_state_sync_hz(30)
        for _ in range(200):
            env.step()
            time.sleep(0.02)
        hold(3)
        started = time.monotonic()
        recording = subprocess.Popen(
            [
                "screencapture",
                "-v",
                f"-l{args.window_id}",
                f"-V{args.capture_seconds}",
                str(args.output),
            ]
        )
        hold(2)
        if recording.poll() is not None:
            raise RuntimeError("Window recorder exited before the task started")
        event("A real task in a simulated workspace")
        hold(3)
        success = module.run(env, event)
        if success is not True:
            raise RuntimeError("Agent task did not report verified success")
        event("Verified: soup can inside the basket")
        hold(4)
        if time.monotonic() - started >= args.capture_seconds:
            raise RuntimeError(
                "Task exceeded capture duration; increase --capture-seconds"
            )
        recording.wait(timeout=args.capture_seconds + 10)
        if recording.returncode != 0 or not args.output.is_file():
            raise RuntimeError("macOS window capture did not produce a recording")
        args.output.with_suffix(".result.json").write_text(
            json.dumps(
                {
                    "success": success,
                    "source": "UnisisRender macOS window capture",
                    "scene": str(args.scene),
                    "agent_script": str(args.agent_script),
                    "step": env.sim.get_step_count(),
                    "elapsed": time.monotonic() - started,
                },
                indent=2,
            )
        )
        print(f"RECORDED -> {args.output}", flush=True)
    finally:
        if recording is not None and recording.poll() is None:
            recording.send_signal(signal.SIGINT)
            try:
                recording.wait(timeout=20)
            except subprocess.TimeoutExpired:
                recording.terminate()
                recording.wait(timeout=10)
        env.close()


if __name__ == "__main__":
    main()
