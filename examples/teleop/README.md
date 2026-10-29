# 遥操作：按输入方式选择

Teleoperation examples, grouped by input modality.

输入方式与条件：

- `webcam_shadow_hand_g.py`：普通 webcam + MediaPipe，使用 `--openpose-teleop` 开启相机模式；也支持脚本手指动作。

- ``realsense/`` — external RealSense tracker UDP (body/hand stream) → robot IK.
  Includes Franka / dual-hand PCB demos and ``LIBERO/`` scene variants.
  Keyboard EE / gripper overlays live in the Franka runner (not a separate entry).
- ``anyteleop/`` — in-process RealSense + MediaPipe / dex-retargeting (opens the camera).

Keyboard-only demos (no vision) currently live outside this tree, e.g.
``examples/newton/franka_cable_keyboard_teleop.py``. Add a ``keyboard/`` folder
here when a Unisis-first keyboard teleop entry exists.

Quick starts (repo root, CPU):

    # RealSense UDP Franka PCB (tracker must already be running)
    uv run python examples/teleop/realsense/realsense_franka_pcb_cylinder.py

    # RealSense UDP SO101 PCB cylinders (CPU)
    uv run python examples/teleop/realsense/realsense_so101_pcb_cylinder.py

    # RealSense UDP SO101 purple 30 mm dice on table (CPU; no PCB board)
    uv run python examples/teleop/realsense/realsense_so101_purple_die.py

    # Paper: body/hand RealSense → sim IK → USB follower (no leader arm)
    # 先启动外部 ego-human-demonstration 追踪器，再运行纯仿真录制：
    SO101_LOCAL_DISABLE=1 uv run python -m examples.teleop.realsense.realsense_so101_purple_die_body_record --record 50

    # RealSense UDP dual Inspire hands + cardboard box on PCB
    uv run python examples/teleop/realsense/realsense_shadow_hand_pcb_cylinder.py

    # RealSense UDP dual Inspire hands on PCB cage + scattered boards (quick pick)
    uv run python examples/teleop/realsense/realsense_shadow_hand_pcb_dex_scatter.py

    # AnyTeleop in-process camera (wrapper; may need sudo on some Macs)
    bash examples/teleop/anyteleop/run_anyteleop_realsense_franka_genesis_pcb_cylinder.sh

    # LIBERO-10 (10/10) — same one-command UX on both baselines
    bash examples/teleop/anyteleop/run_anyteleop_libero10.sh kitchen8
    bash examples/teleop/realsense/run_msteleop_libero10.sh kitchen8
    # MSTeleop auto-starts ego-human run_native_demo.sh and stops it on exit

    # Other LIBERO suites (goal / object / libero_90) — not mixed with libero_10
    bash examples/teleop/anyteleop/run_anyteleop_libero.sh bowl_plate
    bash examples/teleop/realsense/run_msteleop_libero.sh bowl_plate

体感录制的操作和数据格式见 [紫骰子录制说明](realsense/README_purple_die_body_record.md)。
外部追踪器不随本仓库提供；MSTeleop 启动脚本可通过 `MSTELEOP_TRACKER` 指定其入口路径。
