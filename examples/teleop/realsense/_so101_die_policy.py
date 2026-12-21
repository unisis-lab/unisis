"""Async policy driver for the calibrated purple-die scene."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from examples.datasets._so101_replay import RECORD_FPS, RECORD_TASK
from examples.teleop.realsense._so101_die_scene import (
    _DIE_RESPAWN_RNG,
    DIE_TABLE_Z,
    OBS_CAM_RES,
    teleport_die,
    teleport_tray,
)


class So101LerobotAsyncInference:
    """Drive SO101 from a LeRobot async policy server (no teleop / auto-pick)."""

    help_line = (
        "POLICY: LeRobot async inference owns joints; "
        "Z = restore locked tray+die (or re-roll if unlocked); RealSense/keyboard EE ignored"
    )

    def __init__(
        self,
        *,
        client: Any,
        task: str = RECORD_TASK,
        camera_handles: dict[str, str] | None = None,
        action_hz: float = float(RECORD_FPS),
        image_hw: tuple[int, int] = (int(OBS_CAM_RES[1]), int(OBS_CAM_RES[0])),
        table_z: float = DIE_TABLE_Z,
        scene_init: dict[str, Any] | None = None,
        video_path: Path | str | None = None,
        max_applied: int = 0,
    ) -> None:
        self._client = client
        self._task = str(task)
        self._cams: dict[str, str] = dict(camera_handles or {})
        self._api: dict[str, Any] = {}
        self._dice: list[Any] = []
        self._tray: Any | None = None
        self._table_z = float(table_z)
        # When set, start + Z always snap tray/die to this demo pose (no random).
        self._scene_init: dict[str, Any] | None = scene_init
        self._sent = 0
        self._applied = 0
        self._last_status_t = 0.0
        # Replay actions at RECORD_FPS, independently of the physics step rate.
        self._action_period = 1.0 / max(float(action_hz), 1e-6)
        self._next_action_t = 0.0
        self._image_h = int(image_hw[0])
        self._image_w = int(image_hw[1])
        # Cap live camera grabs — ready_to_send can stay true for many physics
        # steps and re-rendering top+wrist every tick freezes the viewer.
        self._obs_min_period = max(1.0 / 10.0, float(self._action_period))
        self._next_obs_t = 0.0
        self._video_path = Path(video_path) if video_path else None
        self._max_applied = max(0, int(max_applied))
        self._video_frames: list[np.ndarray] = []
        self._video_done = False
        self._finished_message = ""

    def bind(self, **kwargs: Any) -> None:
        self._api.update(kwargs)

    def set_camera_handles(self, handles: Mapping[str, str] | dict[str, str]) -> None:
        self._cams = dict(handles)

    def set_scene_props(
        self,
        *,
        dice: list[Any] | None = None,
        tray: Any | None = None,
        table_z: float | None = None,
    ) -> None:
        if dice is not None:
            self._dice = list(dice)
        if tray is not None:
            self._tray = tray
        if table_z is not None:
            self._table_z = float(table_z)
        if self._scene_init is not None:
            self._restore_locked_scene(reason="infer start")

    def is_active(self) -> bool:
        # Always claim control so RealSense / remote follow cannot overwrite joints.
        return True

    def register_keybinds(self, **_kwargs: Any) -> list[Any]:
        return []

    def cancel(self) -> None:
        self._drain_actions()

    def _restore_locked_scene(self, *, reason: str) -> None:
        if self._scene_init is None:
            return
        from examples.teleop.realsense.realsense_so101_purple_die_body_record import (
            apply_scene_init,
        )

        apply_scene_init(self._scene_init, dice=self._dice, tray=self._tray)
        die0 = (self._scene_init.get("dice") or [{}])[0]
        print(
            f"[POLICY] locked scene ({reason}) "
            f"die_pos={die0.get('pos')} "
            f"tray={self._scene_init.get('tray', {}).get('pos')}",
            flush=True,
        )

    def on_scene_reset(self) -> None:
        """Z / scene reset: drain policy queue; restore locked demo pose or re-roll."""
        self._drain_actions()
        self._next_action_t = 0.0
        if self._scene_init is not None:
            self._restore_locked_scene(reason="Z reset")
            print(
                "[POLICY] scene reset — drained queue + locked tray/die restored",
                flush=True,
            )
            return
        if self._tray is not None:
            x, y, quat = teleport_tray(
                self._tray, table_z=self._table_z, rng=_DIE_RESPAWN_RNG
            )
            print(
                f"[POLICY] reset tray xy=[{x:.3f},{y:.3f}] "
                f"yaw={np.degrees(np.arctan2(quat[3], quat[0]) * 2.0):.0f}deg",
                flush=True,
            )
        for die in self._dice:
            if die is None:
                continue
            x, y, quat = teleport_die(die, table_z=self._table_z, rng=_DIE_RESPAWN_RNG)
            die_id = getattr(die, "id", None) or getattr(die, "name", "?")
            print(
                f"[POLICY] reset respawn die={die_id} "
                f"xy=[{x:.3f},{y:.3f}] quat={np.round(quat, 3).tolist()}",
                flush=True,
            )
        print(
            "[POLICY] scene reset — drained action queue + tray/die re-rolled",
            flush=True,
        )

    def recording_finished(self) -> bool:
        return bool(self._video_done)

    @property
    def finished_message(self) -> str:
        return str(self._finished_message or "")

    def finalize_video(self) -> Path | None:
        """Write side-by-side camera1|camera2 mp4 from buffered obs frames."""
        if self._video_path is None or not self._video_frames:
            return None
        out = Path(self._video_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fps = max(1.0, 1.0 / float(self._obs_min_period))
        try:
            import imageio.v2 as imageio

            imageio.mimsave(str(out), self._video_frames, fps=fps)
        except Exception:
            import cv2

            h, w = self._video_frames[0].shape[:2]
            writer = cv2.VideoWriter(
                str(out),
                cv2.VideoWriter_fourcc(*"mp4v"),
                float(fps),
                (int(w), int(h)),
            )
            for fr in self._video_frames:
                writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
            writer.release()
        print(
            f"[POLICY] wrote video frames={len(self._video_frames)} fps={fps:.1f} → {out}",
            flush=True,
        )
        return out

    def _drain_actions(self) -> None:
        while self._client.get_action(block=False) is not None:
            pass

    @staticmethod
    def _to_uint8_rgb(image: Any, height: int, width: int) -> np.ndarray:
        arr = np.asarray(image)
        if arr.ndim == 4 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (3, 4):
            # CHW → HWC
            arr = np.transpose(arr, (1, 2, 0))
        if arr.ndim != 3 or arr.shape[-1] not in (3, 4) or 0 in arr.shape:
            raise ValueError(f"Expected a nonempty RGB/RGBA image, got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError("Policy camera returned non-finite pixels")
        if arr.shape[-1] == 4:
            arr = arr[..., :3]
        if arr.dtype != np.uint8:
            if (
                np.issubdtype(arr.dtype, np.floating)
                and float(np.nanmax(arr)) <= 1.0 + 1e-3
            ):
                arr = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
        if int(arr.shape[0]) != int(height) or int(arr.shape[1]) != int(width):
            try:
                import cv2
            except ImportError:
                from PIL import Image

                arr = np.asarray(
                    Image.fromarray(arr).resize(
                        (int(width), int(height)), Image.Resampling.BILINEAR
                    )
                )
            else:
                arr = cv2.resize(arr, (int(width), int(height)), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(arr)

    def _read_images(self) -> dict[str, np.ndarray]:
        sim = self._api.get("sim")
        h, w = self._image_h, self._image_w
        if sim is None or not self._cams:
            raise RuntimeError("Policy observation cameras are not bound")
        out: dict[str, np.ndarray] = {}
        for name, handle in self._cams.items():
            frame = sim.get_sensor_output(handle)
            if not isinstance(frame, dict) or frame.get("rgb") is None:
                raise RuntimeError(f"Policy camera {name!r} returned no RGB image")
            out[name] = self._to_uint8_rgb(frame["rgb"], h, w)
        return out

    def _buffer_video_frame(self, images: dict[str, np.ndarray]) -> None:
        if self._video_path is None:
            return
        left = images.get("camera1")
        right = images.get("camera2")
        if left is None and right is None:
            return
        h, w = self._image_h, self._image_w
        if left is None:
            left = np.zeros((h, w, 3), dtype=np.uint8)
        if right is None:
            right = np.zeros((h, w, 3), dtype=np.uint8)
        self._video_frames.append(np.concatenate([left, right], axis=1))

    def tick(self) -> None:
        if self._video_done:
            return
        get_state = self._api.get("get_joint_state")
        apply_q = self._api.get("apply_joint_qpos")
        if not callable(get_state) or not callable(apply_q):
            return
        now = time.monotonic()
        if now >= float(self._next_obs_t) and self._client.ready_to_send_observation():
            from unisis.policies.lerobot_async import pack_so101_raw_observation

            images = self._read_images()
            self._buffer_video_frame(images)
            raw = pack_so101_raw_observation(
                state=get_state(),
                images=images,
                task=self._task,
            )
            if self._client.offer_observation(raw, task=self._task):
                self._sent += 1
                self._next_obs_t = now + float(self._obs_min_period)
            else:
                # Still paid for a render; back off briefly.
                self._next_obs_t = now + 0.05
        # Pace action playback to the dataset frame rate.
        if now < float(self._next_action_t):
            return
        action = self._client.get_action(block=False)
        if action is None:
            return
        from unisis.policies.lerobot_async import (
            action_tensor_to_so101_dict,
            so101_dict_to_qpos,
        )

        arm, grip = so101_dict_to_qpos(action_tensor_to_so101_dict(action))
        apply_q(arm, grip)
        self._applied += 1
        self._next_action_t = now + float(self._action_period)
        if (
            self._max_applied > 0
            and self._applied >= int(self._max_applied)
            and not self._video_done
        ):
            self._video_done = True
            path = self.finalize_video()
            self._finished_message = (
                f"[POLICY] headless done applied={self._applied} video={path or 'none'}"
            )
            print(self._finished_message, flush=True)
            return
        if now - float(self._last_status_t) >= 2.0:
            self._last_status_t = now
            qsz = (
                self._client.queue_size() if hasattr(self._client, "queue_size") else -1
            )
            print(
                f"[POLICY] sent={self._sent} applied={self._applied} queue={qsz} "
                f"hz={1.0 / self._action_period:.0f} "
                f"a={np.round(np.asarray(action, dtype=float).reshape(-1), 3).tolist()}",
                flush=True,
            )


