"""Keyboard Cartesian control of a shared FR3 scene or a Genesis scene YAML."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from genesis.vis.keybindings import Key, KeyAction, Keybind

from examples.teleop.agentic.scene_loader import load_scene
from examples.teleop.agentic.teleop import (
    GripperCommand,
    TeleopAction,
    TeleopController,
)

CONTROL_PERIOD_S = 1.0 / 50.0
GRIPPER_PRE_FORCE_S = 1.0


class KeyboardTeleop:
    """Convert held keys into world translation and local-Z rotation commands."""

    _DIRECTIONS: ClassVar[dict[Key, tuple[float, float, float]]] = {
        Key.UP: (1.0, 0.0, 0.0),
        Key.DOWN: (-1.0, 0.0, 0.0),
        Key.LEFT: (0.0, 1.0, 0.0),
        Key.RIGHT: (0.0, -1.0, 0.0),
        Key.N: (0.0, 0.0, 1.0),
        Key.M: (0.0, 0.0, -1.0),
    }
    _ROTATIONS: ClassVar[dict[Key, float]] = {Key.J: 1.0, Key.K: -1.0}

    def __init__(self, speed_m_s: float, rotation_speed_rad_s: float = 0.5) -> None:
        self.speed_m_s = float(speed_m_s)
        if not np.isfinite(self.speed_m_s) or self.speed_m_s <= 0:
            raise ValueError("Movement speed must be finite and positive.")
        self.rotation_speed_rad_s = float(rotation_speed_rad_s)
        if not np.isfinite(self.rotation_speed_rad_s) or self.rotation_speed_rad_s <= 0:
            raise ValueError("Rotation speed must be finite and positive.")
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
        for key in (*self._DIRECTIONS, *self._ROTATIONS):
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
        rotation_direction = 0.0
        for key in tuple(self.pressed):
            if key in self._DIRECTIONS:
                direction += self._DIRECTIONS[key]
            else:
                rotation_direction += self._ROTATIONS[key]
        length = float(np.linalg.norm(direction))
        if length > 0:
            direction /= length
        elapsed_s = min(max(elapsed_s, 0.0), 0.05)
        delta = direction * self.speed_m_s * elapsed_s
        gripper = self.pending_gripper
        self.pending_gripper = "keep"
        return TeleopAction(
            delta_xyz=tuple(float(value) for value in delta),
            gripper=gripper,
            delta_yaw_rad=rotation_direction * self.rotation_speed_rad_s * elapsed_s,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cartesian keyboard control through the shared Unisis entity API."
    )
    parser.add_argument("-b", "--backend", choices=("g", "m", "n"), default="g")
    parser.add_argument("-v", "--vis", action="store_true", help="Show the native viewer")
    parser.add_argument(
        "--scene-yaml",
        type=Path,
        help="Optional Genesis synthesis scene; default is the same FR3 scene on all backends.",
    )
    parser.add_argument(
        "--robot",
        help="Robot id/name in the YAML; required when the scene has multiple robots.",
    )
    parser.add_argument(
        "--rotation-speed",
        type=float,
        default=0.5,
        help="Local-Z rotation speed in radians per second (default: 0.5).",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=0.08,
        help="End-effector translation speed in meters per second (default: 0.08).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=0,
        help="Stop after N control steps; 0 runs until exit",
    )
    parser.add_argument(
        "--replay-input",
        action="store_true",
        help="Replay N/Left/gripper input for a headless control-path check (not live teleop)",
    )
    parser.add_argument(
        "--screenshot", type=Path, help="Save an original scene render at exit"
    )
    parser.add_argument(
        "--client",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable UnisisRender synchronization",
    )
    args = parser.parse_args()
    if not args.replay_input and not (args.vis or args.client):
        parser.error("Live teleop requires -v or --client; use --replay-input for headless checks")
    if args.scene_yaml and not args.replay_input and not args.vis:
        parser.error("Live --scene-yaml teleop requires -v for keyboard input")
    if args.scene_yaml and args.backend != "g":
        parser.error(
            "Custom synthesis YAML currently requires Genesis; omit --scene-yaml for the portable FR3 scene"
        )
    if args.robot and not args.scene_yaml:
        parser.error("--robot selects a robot in --scene-yaml")
    if args.steps < 0:
        parser.error("--steps cannot be negative")
    if args.replay_input and args.steps == 0:
        args.steps = 150
    keyboard = KeyboardTeleop(args.speed, args.rotation_speed)

    window = None
    if args.scene_yaml:
        env, adapter = load_scene(
            args.scene_yaml,
            robot_name=args.robot,
            show_viewer=args.vis,
            capture=bool(args.screenshot),
            enable_unity_sync=args.client,
        )
    else:
        from examples.robot.franka._scene import FrankaScene

        env = adapter = FrankaScene(
            {"g": "genesis", "m": "mujoco", "n": "newton"}[args.backend],
            client=args.client,
            vis=args.vis,
            capture=bool(args.screenshot),
        )
    try:
        scene = env.sim.get_scene()
        viewer = getattr(scene, "viewer", None)
        if args.scene_yaml and viewer is None and not args.replay_input:
            raise RuntimeError("The Genesis viewer is required for keyboard teleop.")
        controller = TeleopController(
            adapter,
            max_translation_step_m=max(0.01, args.speed * 0.05),
            max_rotation_step_rad=max(0.05, args.rotation_speed * 0.05),
        )
        if not args.replay_input and args.scene_yaml:
            keyboard.register(viewer)
        elif not args.replay_input:
            import pyglet

            window = pyglet.window.Window(
                width=720, height=140, caption="Unisis keyboard teleop"
            )
            keys = {
                getattr(pyglet.window.key, key.name): key
                for key in (*keyboard._DIRECTIONS, *keyboard._ROTATIONS)
            }

            @window.event
            def on_key_press(symbol, modifiers):
                if symbol in keys:
                    keyboard._set_pressed(keys[symbol], True)
                elif symbol == pyglet.window.key.SPACE:
                    keyboard._toggle_gripper()
                elif symbol == pyglet.window.key.ESCAPE:
                    keyboard._stop()

            @window.event
            def on_key_release(symbol, modifiers):
                if symbol in keys:
                    keyboard._set_pressed(keys[symbol], False)

            @window.event
            def on_deactivate():
                keyboard.pressed.clear()

            @window.event
            def on_close():
                keyboard._stop()

            label = pyglet.text.Label(
                "Arrows: XY | N/M: Z | J/K: yaw | Space: grip | Esc: quit\nFocus this window to control the robot; Esc exits.",
                x=20,
                y=95,
                width=680,
                multiline=True,
                font_size=14,
            )
        print(
            "[teleop] Arrows: forward/back/left/right; N/M: up/down; "
            "J/K: rotate about local Z (+/-); "
            "Space: toggle gripper; Esc: quit",
            flush=True,
        )

        last_update = time.monotonic()
        last_warning = 0.0
        grasp_force_countdown: int | None = None
        step = 0
        initial_xyz = np.asarray(adapter.get_ee_pose()[0]).copy()
        raised_xyz = None
        if args.screenshot:
            from examples._capture import save_camera

            save_camera(
                env.sim,
                env.sensor_handles_by_name["overview"],
                args.screenshot.with_name(f"{args.screenshot.stem}-start.png"),
            )
        while keyboard.running and (args.steps == 0 or step < args.steps):
            tick_start = time.monotonic()
            if args.vis and not env.sim.is_interactive_viewer_running():
                break
            if window is not None:
                window.dispatch_events()
                if not keyboard.running:
                    break
                window.clear()
                label.draw()
                window.flip()
            if args.replay_input:
                keyboard.pressed.clear()
                if step < 50:
                    keyboard._set_pressed(Key.N, True)
                elif step < 100:
                    keyboard._set_pressed(Key.LEFT, True)
                elif step == 100:
                    keyboard._toggle_gripper()
            action = keyboard.action(
                CONTROL_PERIOD_S if args.replay_input else tick_start - last_update
            )
            last_update = tick_start
            result = controller.apply(action)
            if args.replay_input and result.reason:
                raise RuntimeError(f"Replayed input was rejected: {result.reason}")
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
            step += 1
            if args.replay_input and step == 50:
                raised_xyz = np.asarray(adapter.get_ee_pose()[0]).copy()
                if args.screenshot:
                    save_camera(
                        env.sim,
                        env.sensor_handles_by_name["overview"],
                        args.screenshot.with_name(f"{args.screenshot.stem}-raised.png"),
                    )
            if grasp_force_countdown is not None and grasp_force_countdown > 0:
                grasp_force_countdown -= 1
            remaining = CONTROL_PERIOD_S - (time.monotonic() - tick_start)
            if remaining > 0 and not args.replay_input:
                time.sleep(remaining)
        if args.replay_input:
            final_xyz = np.asarray(adapter.get_ee_pose()[0])
            motion = final_xyz - initial_xyz
            if not np.isfinite(motion).all() or np.linalg.norm(motion) < 0.01:
                raise RuntimeError(
                    f"Replayed keys produced insufficient measured motion: {motion}"
                )
            print(f"Verified replayed keyboard path; measured EE motion (m): {motion}")
        if args.screenshot:
            from examples._capture import save_camera

            save_camera(
                env.sim, env.sensor_handles_by_name["overview"], args.screenshot
            )
            final_xyz = np.asarray(adapter.get_ee_pose()[0])
            args.screenshot.with_suffix(".json").write_text(
                json.dumps(
                    {
                        "mode": "input_replay"
                        if args.replay_input
                        else "live_keyboard",
                        "backend": {"g": "genesis", "m": "mujoco", "n": "newton"}[
                            args.backend
                        ],
                        "steps": step,
                        "initial_ee_position_m": initial_xyz.tolist(),
                        "final_ee_position_m": final_xyz.tolist(),
                        "ee_displacement_m": (final_xyz - initial_xyz).tolist(),
                        "raised_ee_position_m": raised_xyz.tolist()
                        if raised_xyz is not None
                        else None,
                        "replay_schedule": [
                            "0-49: N (+Z)",
                            "50-99: Left (+Y)",
                            "100: close gripper",
                        ]
                        if args.replay_input
                        else None,
                    },
                    indent=2,
                )
                + "\n"
            )
    except KeyboardInterrupt:
        pass
    finally:
        if window is not None:
            window.close()
        env.close()


if __name__ == "__main__":
    main()
