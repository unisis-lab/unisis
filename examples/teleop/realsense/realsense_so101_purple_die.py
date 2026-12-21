"""RealSense UDP teleop for SO101 grasping purple 30 mm dice on the table.

Same SO101 mount / teleop stack as ``realsense_so101_pcb_cylinder.py``, but the
scene keeps only the table (no PCB board / cubes). Dice + tray meshes live under
``assets/pcb/purple_die_30mm`` and ``assets/pcb/rounded_tray_150mm``.

Also enables keyboard EE teleop (I/K/J/L/U/O + ,/.) and starts from the
official SO-101 new_calib rest pose (LeRobot / SO101-Nexus rest_qpos).

Camera side must already be running:
    bash run_native_demo.sh   # in ego-human-demonstration

Then from Unisis root (CPU):
    uv run python examples/teleop/realsense/realsense_so101_purple_die.py

Body teleoperation (body/hand → sim IK → USB follower; no leader arm)::

    # Terminal A: RealSense tracker
    bash "$MSTELEOP_TRACKER"
    # Terminal B: stop lerobot-teleoperate first, then
    bash scripts/run_so101_purple_die_body_teleop.sh

Replay one exported LeRobot episode (joint actions @ 30 Hz, loops until Ctrl-C)::

    uv run python examples/teleop/realsense/realsense_so101_purple_die.py --replay
    uv run python examples/teleop/realsense/realsense_so101_purple_die.py --replay 0

Legacy LeRobot 0.6.1 gRPC inference (no RealSense / keyboard EE / auto-pick)::

    uv run --project profiles/lerobot-async --locked python examples/teleop/realsense/realsense_so101_purple_die.py \\
      --infer --server-address=127.0.0.1:8080 \\
      --pretrained-path="$LEROBOT_PRETRAINED_PATH" \\
      --synthetic

The --infer mode requires the isolated legacy profile and a LeRobot 0.6.1
gRPC server; LeRobot 0.7's Zenoh remote server uses a different protocol.

Camera keys follow the official robot_client naming (camera1/camera2), mapped from
the same front/wrist observation cameras used for recording.

After Unity calib: open a camera marker editor and click "Save poses → YAML"
(so101_obs_cameras.yaml beside this script); next start merges those poses.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from examples.datasets._so101_replay import (
    DATASET_ROOT,
    RECORD_CAMERA_KEYS,
    RECORD_FPS,
    RECORD_OUTPUT_DIR,
    RECORD_REPO_ID,
    RECORD_TASK,
    So101LerobotDatasetReplay,
    load_lerobot_episode,
)
from examples.teleop.realsense._so101_die_policy import (
    So101LerobotAsyncInference,
)
from examples.teleop.realsense._so101_die_scene import (
    AUTO_PICK_KEY_NAME,
    DIE_OBJ,
    DIE_SPAWN_X_MAX,
    DIE_SPAWN_X_MIN,
    DIE_SPAWN_Y_MAX,
    DIE_SPAWN_Y_MIN,
    DIE_TABLE_Z,
    DIE_XY,
    GRIP_CLOSE_WIDTH_M,
    INFER_CAMERA_KEYS,
    INFER_VIDEO_DIR,
    INFER_VIDEO_MAX_APPLIED,
    OBS_CAM_RES,
    PROJECT_ROOT,
    REPLAY_SPEED,
    TRAY_OBJ,
    TRAY_SPAWN_RADIUS_M,
    TRAY_SPAWN_X_MAX,
    TRAY_XY,
    WOOD_TABLETOP_OBJ,
    add_so101_purple_die_scene,
    register_observation_cameras,
)
from examples.teleop.realsense._so101_die_task import (
    So101DieAutoPickPlace,
    _to_np3,
)
from examples.teleop.realsense.realsense_so101_pcb_cylinder import (
    FOLDED_ARM,
    SO101_URDF,
)
from examples.teleop.realsense.realsense_so101_pcb_cylinder import (
    run as run_so101_teleop,
)
from unisis import Unisis


def run(
    port: int,
    hand: str,
    *,
    show_viewer: bool = True,
    synthetic: bool = False,
    max_steps: int = 0,
    auto_loop: bool = False,
    record_episodes: int = 0,
    infer: bool = False,
    replay_episode: int | None = None,
    policy_server_address: str = "",
    policy_pretrained_path: str = "",
    policy_type: str = "smolvla",
    policy_device: str = "cuda",
    policy_actions_per_chunk: int = 50,
    policy_chunk_size_threshold: float = 0.5,
    policy_task: str = RECORD_TASK,
) -> None:
    if not SO101_URDF.is_file():
        raise FileNotFoundError(f"SO101 URDF missing: {SO101_URDF}")
    if not DIE_OBJ.is_file():
        raise FileNotFoundError(f"Purple die OBJ missing: {DIE_OBJ}")
    if not TRAY_OBJ.is_file():
        raise FileNotFoundError(f"Rounded tray OBJ missing: {TRAY_OBJ}")

    if infer and replay_episode is not None:
        raise ValueError("--infer and --replay are mutually exclusive")
    if infer:
        if not policy_server_address:
            raise ValueError("--infer requires --server-address host:port")
        if not policy_pretrained_path:
            raise ValueError(
                "--infer requires --pretrained-path (loaded on the server)"
            )
        if auto_loop:
            print("[POLICY] --auto ignored under --infer", flush=True)
        if int(record_episodes) > 0:
            print("[POLICY] --record ignored under --infer", flush=True)
    if replay_episode is not None:
        if auto_loop:
            print("[REPLAY] --auto ignored under --replay", flush=True)
        if int(record_episodes) > 0:
            print("[REPLAY] --record ignored under --replay", flush=True)

    # Enable remote links only when their URL environment variables are set.
    if "SO101_STATE_URL" in os.environ and "SO101_STATE_HZ" not in os.environ:
        os.environ["SO101_STATE_HZ"] = "60"
    if "SO101_SIM2REAL_URL" in os.environ and "SO101_SIM2REAL_HZ" not in os.environ:
        os.environ["SO101_SIM2REAL_HZ"] = "30"

    # Hardware control requires an explicit port or remote URL.
    if (os.environ.get("SO101_LOCAL_DISABLE") or "").strip() in (
        "1",
        "true",
        "True",
        "yes",
    ):
        os.environ.pop("SO101_LOCAL_PORT", None)
        print("[LOCAL] disabled (SO101_LOCAL_DISABLE) — sim-only", flush=True)
    _local_port = (os.environ.get("SO101_LOCAL_PORT") or "").strip()
    if _local_port:
        os.environ.setdefault("SO101_LOCAL_ID", "wt_follower_arm")
        os.environ.setdefault("SO101_LOCAL_HZ", "30")

    _drive = (
        f"local USB {os.environ.get('SO101_LOCAL_PORT')}"
        if (os.environ.get("SO101_LOCAL_PORT") or "").strip()
        else (
            f"HTTP sim2real {os.environ.get('SO101_SIM2REAL_URL')}"
            if (os.environ.get("SO101_SIM2REAL_URL") or "").strip()
            else "sim-only (no real follower)"
        )
    )
    print(
        f"[PAPER PATH] RealSense/keyboard → sim IK → {_drive}; "
        f"UDP {port}; leader arm not required",
        flush=True,
    )

    scene_holder: dict[str, Any] = {
        "dice": [],
        "tray": None,
        "tray_xy": TRAY_XY,
        "record_handles": {},
    }

    def _scene_builder(sim: Unisis) -> tuple[Any, list[Any]]:
        robot, dice, tray = add_so101_purple_die_scene(sim)
        scene_holder["dice"] = dice
        scene_holder["tray"] = tray
        tpos = _to_np3(tray.get_pos()) if tray is not None else None
        if tpos is not None:
            scene_holder["tray_xy"] = (float(tpos[0]), float(tpos[1]))
        return robot, dice

    policy_client = None
    auto_pick: Any = None
    policy_owns = bool(infer) or (replay_episode is not None)
    if replay_episode is not None:
        actions, times, fps = load_lerobot_episode(DATASET_ROOT, int(replay_episode))
        teleop_extension: Any = So101LerobotDatasetReplay(
            actions=actions,
            episode_index=int(replay_episode),
            action_hz=fps * float(REPLAY_SPEED),
            dataset_root=DATASET_ROOT,
            timestamps_s=times / float(REPLAY_SPEED),
        )
        print(
            f"[REPLAY] loaded episode={int(replay_episode)} "
            f"frames={len(actions)} from {DATASET_ROOT} "
            f"speed={REPLAY_SPEED}x (~{fps * REPLAY_SPEED:.1f} Hz)",
            flush=True,
        )
    elif infer:
        from unisis.policies.lerobot_async import (
            AsyncPolicyClient,
            AsyncPolicyClientConfig,
        )

        policy_client = AsyncPolicyClient(
            AsyncPolicyClientConfig(
                server_address=str(policy_server_address),
                policy_type=str(policy_type),
                pretrained_name_or_path=str(policy_pretrained_path),
                actions_per_chunk=int(policy_actions_per_chunk),
                policy_device=str(policy_device),
                client_device="cpu",
                chunk_size_threshold=float(policy_chunk_size_threshold),
                # Match checkpoint image feature names (not Unisis record keys top/wrist).
                camera_keys=INFER_CAMERA_KEYS,
                image_height=int(OBS_CAM_RES[1]),
                image_width=int(OBS_CAM_RES[0]),
                fps=int(RECORD_FPS),
            )
        )
        if not policy_client.start():
            raise RuntimeError(
                f"Failed to connect policy server at {policy_server_address}"
            )
        policy_client.start_action_receiver()
        playback_hz = float(RECORD_FPS) * float(REPLAY_SPEED)
        # Force the single body-record demo layout so infer matches that episode.
        from examples.teleop.realsense.realsense_so101_purple_die_body_record import (
            DATASET_ROOT as _BODY_DATASET_ROOT,
        )
        from examples.teleop.realsense.realsense_so101_purple_die_body_record import (
            load_scene_init as _load_body_scene_init,
        )

        locked_scene = _load_body_scene_init(0)
        if locked_scene is None:
            raise FileNotFoundError(
                "Missing body-record scene_init for locked infer: "
                f"{_BODY_DATASET_ROOT / 'meta' / 'scene_init' / 'episode_000000.json'}"
            )
        video_path = None
        max_applied = 0
        if not show_viewer:
            stamp = time.strftime("%Y%m%d_%H%M%S")
            video_path = INFER_VIDEO_DIR / f"infer_{stamp}.mp4"
            max_applied = int(INFER_VIDEO_MAX_APPLIED)
        teleop_extension = So101LerobotAsyncInference(
            client=policy_client,
            task=str(policy_task),
            # Same wall-clock pace as --replay (debug watch). Not the real 30 Hz eval rate.
            action_hz=playback_hz,
            scene_init=locked_scene,
            video_path=video_path,
            max_applied=max_applied,
        )
        die0 = (locked_scene.get("dice") or [{}])[0]
        print(
            f"[POLICY] connected {policy_server_address} "
            f"type={policy_type} path={policy_pretrained_path} "
            f"playback={REPLAY_SPEED}x (~{playback_hz:.1f} Hz); "
            f"LOCKED die={die0.get('pos')} tray={locked_scene.get('tray', {}).get('pos')}"
            + (
                f"; headless video→{video_path} stop@{max_applied}"
                if video_path is not None
                else ""
            ),
            flush=True,
        )
    else:
        auto_pick = So101DieAutoPickPlace(
            dice=[],
            tray=None,
            tray_xy=TRAY_XY,
            table_z=DIE_TABLE_Z,
            auto_loop=bool(auto_loop),
        )
        teleop_extension = auto_pick

    def _after_create(sim: Unisis, robot: Any) -> None:
        caps = register_observation_cameras(sim, robot)
        rh = scene_holder["record_handles"]
        rh.clear()
        rh["top"] = caps["camera1"]
        rh["wrist"] = caps["camera2"]
        if replay_episode is not None:
            return
        if infer:
            # camera1=front (record top), camera2=wrist (record wrist) — same images,
            # names required by the remote SmolVLA checkpoint / official robot_client.
            teleop_extension.set_camera_handles(
                {
                    "camera1": caps["camera1"],
                    "camera2": caps["camera2"],
                }
            )
            teleop_extension.set_scene_props(
                dice=list(scene_holder.get("dice") or []),
                tray=scene_holder.get("tray"),
                table_z=DIE_TABLE_Z,
            )
            return
        assert auto_pick is not None
        auto_pick._dice = list(scene_holder.get("dice") or [])
        auto_pick.set_tray(
            scene_holder.get("tray"),
            tray_xy=scene_holder.get("tray_xy"),
        )
        auto_pick.set_scene(sim.get_scene())
        if auto_loop:
            auto_pick.enable_auto_loop(True)

    recording_spec = None
    record_handles: dict[str, str] | None = None
    record_n = 0 if policy_owns else max(0, int(record_episodes))
    if record_n > 0:
        from unisis.engine.data.recording import RecordingSpec

        # Absolute output under the repo so the train path is unambiguous.
        out_dir = str((PROJECT_ROOT / RECORD_OUTPUT_DIR).resolve())
        recording_spec = RecordingSpec.so101_vla(
            repo_id=RECORD_REPO_ID,
            task=RECORD_TASK,
            output_dir=out_dir,
            camera_keys=RECORD_CAMERA_KEYS,
            image_height=int(OBS_CAM_RES[1]),
            image_width=int(OBS_CAM_RES[0]),
            fps=RECORD_FPS,
            record_hz=float(RECORD_FPS),
            resume=True,
        )
        record_handles = scene_holder["record_handles"]

    record_tag = (
        f"; record×{record_n}→"
        + str((PROJECT_ROOT / RECORD_OUTPUT_DIR / RECORD_REPO_ID).resolve())
        if record_n > 0
        else "; record off"
    )
    if replay_episode is not None:
        mode_tag = f"; REPLAY episode={int(replay_episode)} from {DATASET_ROOT.name}"
    elif infer:
        mode_tag = f"; POLICY infer @ {policy_server_address}"
    else:
        mode_tag = (
            f"; auto-pick {AUTO_PICK_KEY_NAME}"
            f"{' LOOP' if auto_loop else ''}"
            f"{record_tag}; keyboard EE on"
        )
    print(
        f"SO101 purple-die scene; {len(DIE_XY)} die @ {DIE_OBJ.name} "
        f"spawn=[{DIE_SPAWN_X_MIN:.2f}:{DIE_SPAWN_X_MAX:.2f},"
        f"{DIE_SPAWN_Y_MIN:.2f}:{DIE_SPAWN_Y_MAX:.2f}]; "
        f"tray @ {TRAY_OBJ.name} left-disk r≤{TRAY_SPAWN_RADIUS_M:.2f}m "
        f"x≤{TRAY_SPAWN_X_MAX:.2f}; "
        f"wood tabletop mesh @ {WOOD_TABLETOP_OBJ.name}; "
        f"remote follow {os.environ.get('SO101_STATE_URL') or 'off'}; "
        f"sim2real {os.environ.get('SO101_SIM2REAL_URL') or 'off'}; "
        f"obs cams camera1/front+camera2/gripper-side+camera3/side; "
        f"Unity sync {'on' if show_viewer else 'off'}; rest start"
        f"{mode_tag}; "
        f"UDP {port}; CPU Genesis",
        flush=True,
    )
    try:
        run_so101_teleop(
            port,
            hand,
            show_viewer=show_viewer,
            synthetic=synthetic if not policy_owns else True,
            max_steps=max_steps,
            scene_builder=_scene_builder,
            initial_arm=FOLDED_ARM,
            # enable_keyboard_ee=True for manual teleop (off for --infer / --replay).
            enable_keyboard_ee=(not policy_owns),
            grip_close_width_m=GRIP_CLOSE_WIDTH_M,
            # Headless infer: skip Unity bridge (extra sync cost, no one watching).
            enable_unity_sync=bool(show_viewer),
            after_create_scene=_after_create,
            teleop_extension=teleop_extension,
            recording_spec=recording_spec,
            recording_camera_handles=record_handles,
            record_max_success_episodes=record_n,
        )
    finally:
        if hasattr(teleop_extension, "finalize_video"):
            try:
                if not getattr(teleop_extension, "recording_finished", lambda: False)():
                    teleop_extension.finalize_video()
            except Exception as exc:
                print(f"[POLICY] finalize_video failed: {exc}", flush=True)
        if policy_client is not None:
            policy_client.stop()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RealSense SO101 teleop grasping purple 30 mm dice on the table"
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--hand", choices=("right",), default="right")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--no-viewer", action="store_true")
    parser.add_argument(
        "--auto",
        action="store_true",
        help="Loop auto pick-place without pressing G; Z still random-resets then continues",
    )
    parser.add_argument(
        "--record",
        type=int,
        default=0,
        metavar="N",
        help=(
            "Record N successful place rollouts to LeRobot under "
            f"{RECORD_OUTPUT_DIR}/{RECORD_REPO_ID} (default: 0 = no recording). "
            "Appends if the dataset already exists."
        ),
    )
    parser.add_argument(
        "--infer",
        action="store_true",
        help=(
            "Pure LeRobot async policy inference (no RealSense/keyboard EE/auto-pick). "
            "Requires --server-address and --pretrained-path."
        ),
    )
    parser.add_argument(
        "--replay",
        type=int,
        nargs="?",
        const=0,
        default=None,
        metavar="EP",
        help=(
            "Replay one exported LeRobot episode (joint actions @ "
            f"{RECORD_FPS} Hz) from {RECORD_OUTPUT_DIR}/{RECORD_REPO_ID}, "
            "looping until Ctrl-C. Omit EP to use episode 0. Z restarts the episode."
        ),
    )
    parser.add_argument(
        "--server-address",
        type=str,
        default="",
        help="Policy server host:port (required with --infer)",
    )
    parser.add_argument(
        "--pretrained-path",
        type=str,
        default=os.environ.get("LEROBOT_PRETRAINED_PATH", ""),
        help="Checkpoint path/id loaded on the policy server (required with --infer)",
    )
    parser.add_argument("--policy-type", type=str, default="smolvla")
    parser.add_argument("--policy-device", type=str, default="cuda")
    parser.add_argument("--actions-per-chunk", type=int, default=25)
    parser.add_argument("--chunk-size-threshold", type=float, default=0.3)
    parser.add_argument("--task", type=str, default=RECORD_TASK)
    args = parser.parse_args()
    if int(args.record) < 0:
        parser.error("--record N must be >= 0")
    if args.replay is not None and int(args.replay) < 0:
        parser.error("--replay EP must be >= 0")
    if args.infer and args.replay is not None:
        parser.error("--infer and --replay are mutually exclusive")
    if args.infer:
        if not args.server_address:
            parser.error("--infer requires --server-address")
        if not args.pretrained_path:
            parser.error("--infer requires --pretrained-path")

    run(
        args.port,
        args.hand,
        show_viewer=not args.no_viewer,
        synthetic=bool(args.synthetic),
        max_steps=args.max_steps,
        auto_loop=bool(args.auto),
        record_episodes=int(args.record),
        infer=bool(args.infer),
        replay_episode=None if args.replay is None else int(args.replay),
        policy_server_address=str(args.server_address),
        policy_pretrained_path=str(args.pretrained_path),
        policy_type=str(args.policy_type),
        policy_device=str(args.policy_device),
        policy_actions_per_chunk=int(args.actions_per_chunk),
        policy_chunk_size_threshold=float(args.chunk_size_threshold),
        policy_task=str(args.task),
    )


if __name__ == "__main__":
    main()
