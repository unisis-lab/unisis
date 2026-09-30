"""Keyboard teleoperation for one robot loaded from a scene YAML."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
from genesis.vis.keybindings import Key, KeyAction, Keybind
from scene_loader import load_scene
from teleop import GripperCommand, TeleopAction, TeleopController

DEFAULT_SCENE = Path(__file__).resolve().parent / "scenes" / "franka_block.yaml"
CONTROL_PERIOD_S = 1.0 / 50.0
GRIPPER_PRE_FORCE_S = 1.0


class KeyboardTeleop:
    """Convert held viewer keys into world-frame Cartesian commands."""

    _DIRECTIONS = {
        Key.UP: (1.0, 0.0, 0.0),
        Key.DOWN: (-1.0, 0.0, 0.0),
        Key.LEFT: (0.0, 1.0, 0.0),
        Key.RIGHT: (0.0, -1.0, 0.0),
        Key.N: (0.0, 0.0, 1.0),
        Key.M: (0.0, 0.0, -1.0),
    }

    def __init__(self, speed_m_s: float) -> None:
        self.speed_m_s = float(speed_m_s)
        if not np.isfinite(self.speed_m_s) or self.speed_m_s <= 0:
            raise ValueError("Movement speed must be finite and positive.")
        self.pressed: set[Key] = set()
        self.gripper_is_open = True
        self.pending_gripper: GripperCommand = "keep"
        self.running = True

    def _set_pressed(self, key: Key, pressed: bool) -> None:
        if pressed:
            self.pressed.add(key)
        else:
            self.pressed.discard(key)

    def _toggle_gripper(self) -> None:
        self.gripper_is_open = not self.gripper_is_open
        self.pending_gripper = "open" if self.gripper_is_open else "close"
        print(f"[teleop] gripper: {self.pending_gripper}", flush=True)

    def _stop(self) -> None:
        self.running = False

    def register(self, viewer: Any) -> None:
        keybinds = []
        for key in self._DIRECTIONS:
            keybinds.extend(
                (
                    Keybind(
                        f"teleop_{key.name.lower()}_press",
                        key,
                        KeyAction.PRESS,
                        callback=self._set_pressed,
                        args=(key, True),
                    ),
                    Keybind(
                        f"teleop_{key.name.lower()}_release",
                        key,
                        KeyAction.RELEASE,
                        callback=self._set_pressed,
                        args=(key, False),
                    ),
                )
            )
        keybinds.extend(
            (
                Keybind(
                    "teleop_toggle_gripper",
                    Key.SPACE,
                    KeyAction.PRESS,
                    callback=self._toggle_gripper,
                ),
                Keybind(
                    "teleop_quit",
                    Key.ESCAPE,
                    KeyAction.PRESS,
                    callback=self._stop,
                ),
            )
        )
        viewer.register_keybinds(*keybinds)

    def action(self, elapsed_s: float) -> TeleopAction:
        direction = np.zeros(3, dtype=np.float64)
        for key in tuple(self.pressed):
            direction += self._DIRECTIONS[key]
        length = float(np.linalg.norm(direction))
        if length > 0:
            direction /= length
        delta = direction * self.speed_m_s * min(max(elapsed_s, 0.0), 0.05)
        gripper = self.pending_gripper
        self.pending_gripper = "keep"
        return TeleopAction(
            delta_xyz=tuple(float(value) for value in delta),
            gripper=gripper,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Control one scene-YAML robot with the Genesis viewer keyboard."
    )
    parser.add_argument(
        "--scene-yaml",
        type=Path,
        default=DEFAULT_SCENE,
        help="Scene YAML to load (defaults to the Franka and wood block scene).",
    )
    parser.add_argument(
        "--robot",
        help="Robot id/name in the YAML; required when the scene has multiple robots.",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=0.08,
        help="End-effector translation speed in meters per second (default: 0.08).",
    )
    args = parser.parse_args()
    keyboard = KeyboardTeleop(args.speed)

    env, adapter = load_scene(args.scene_yaml, robot_name=args.robot)
    try:
        scene = env.sim.get_scene()
        viewer = getattr(scene, "viewer", None)
        if viewer is None:
            raise RuntimeError("The Genesis viewer is required for keyboard teleop.")
        controller = TeleopController(
            adapter,
            max_translation_step_m=max(0.01, args.speed * 0.05),
        )
        keyboard.register(viewer)
        print(
            "[teleop] Arrows: forward/back/left/right; N/M: up/down; "
            "Space: toggle gripper; Esc: quit",
            flush=True,
        )

        last_update = time.monotonic()
        last_warning = 0.0
        grasp_force_countdown: int | None = None
        while keyboard.running:
            tick_start = time.monotonic()
            action = keyboard.action(tick_start - last_update)
            last_update = tick_start
            result = controller.apply(action)
            if action.gripper == "open":
                # open_gripper clears the adapter's grasp force immediately.
                grasp_force_countdown = None
            elif action.gripper == "close":
                grasp_force_countdown = round(GRIPPER_PRE_FORCE_S / CONTROL_PERIOD_S)
            if grasp_force_countdown == 0:
                # Keep the configured closing force active while moving or idle.
                adapter.apply_grasp_force()
            if result.reason is not None and tick_start - last_warning >= 1.0:
                print(f"[teleop] movement skipped: {result.reason}", flush=True)
                last_warning = tick_start
            env.step(CONTROL_PERIOD_S * 1000.0)
            if grasp_force_countdown is not None and grasp_force_countdown > 0:
                grasp_force_countdown -= 1
            remaining = CONTROL_PERIOD_S - (time.monotonic() - tick_start)
            if remaining > 0:
                time.sleep(remaining)
    except KeyboardInterrupt:
        pass
    finally:
        env.close()


if __name__ == "__main__":
    main()
