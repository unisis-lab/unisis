# AnyTeleop-style RealSense / Genesis baseline

Run from the Unisis root (stop the separate RealSense tracker first):

```bash
bash examples/teleop/anyteleop/run_anyteleop_realsense_franka_genesis_pcb_cylinder.sh
```

Default: Panda / Franka on a tabletop, six cylinders. The original central
target is retained; the other five are randomly placed at least 10cm apart
in the table workspace. The initial gripper is open, pointing down, above
the central cylinder. No automatic grasp or task assistance.
Use `--cylinder-count 1` for the original single-object task, or
`--scene-seed 2026` for reproducible placement. The PCB scene is unchanged.
The legacy `--scene single-cylinder` name is retained for launcher compatibility.

On this Mac the launcher directly uses sudo without opening depth-only streams
for privilege probes. RGB-D timeouts use the working native demo's bounded
stream-restart path (up to five attempts). Startup diagnostics identify SDK
frame waiting, depth alignment, or stream restart; a timeout preserves the
latest SDK error. No Genesis scene is started until a valid RGB-D pair arrives.

1. Hold a visible hand near the image center. Position mapping directly reuses
   `apply_palm_image_height`, `apply_palm_image_lateral` and
   `apply_palm_depth_forward` from the working Unisis interface. For this mount,
   image top/bottom maps to world Z=1.35/0.82m; left/right spans 1.4m around
   the base; measured depth 0.18–0.70m maps to forward reach 1.05–0.22m.
   These are input bounds, not a guarantee that every 6D pose is reachable.
2. Move the hand towards the mirrored preview's right / towards the camera / up to move the target in world
   +X / +Y / +Z. Mapping does not depend on startup wrist height or depth.
   It does not borrow the proposed method's phase constraints.
   The wrist-to-middle-knuckle
   direction controls the gripper's physical +Z finger-extension axis.
3. Bring thumb and index together to close the gripper; separate them to open.
   Lower between the cylinder sides, pinch, lift, and release manually.
4. Focus the RGB/depth preview: `R` recalibrates without moving/resetting the
   scene; `Q` / Escape exits. Tracking loss holds the last commands, and
   reacquisition keeps the same coordinate origin. `R` or a `Z` scene reset
   refreshes input calibration.
5. Focus the Genesis window and press `S` to START continuous recording;
   move/rotate the hand freely, then press `S` again to STOP and flush files.
   The header shows `REC ON` / `REC OFF`. Each session gets a unique directory
   under `/tmp/anyteleop-recordings/`, printed in the terminal. Per-frame NPZ
   files contain lossless raw RGB/depth, calibration, detected hand landmarks,
   wrist rotation, requested EE pose, accepted arm commands, actual EE pose,
   actual robot joints/velocities, gripper target/actual opening and object poses.
   Camera frame numbers and monotonic timestamps support synchronized analysis.
   Frames with missing hand/depth are retained with explicit status and NaNs.
   Disk writes run in a bounded background queue; errors are reported, not hidden.
   `Q` also stops and flushes an active session. No data is uploaded.
   Genesis's default `S` screenshot binding is replaced in this demo only.
   With the viewer open, only Genesis owns `S`; the RGB-D window does not
   independently toggle recording. This prevents duplicate Cocoa key handling.
6. Focus the Genesis window and press `Z` to restore the robot, gripper and
   all objects to this launch's initial physics state, including velocities.
   Servo targets are replaced by the restored joint positions. The layout is
   not resampled. Teleoperation continues on subsequent camera frames, so a
   visible moving hand can immediately command the restored robot again.
   With `--no-viewer`, the RGB-D preview owns both `S` and `Z` instead.

Detection and tracking confidence thresholds are now 0.8, matching the official
`SingleHandDetector` defaults. The upstream Panda vector optimizer is unchanged.
Higher thresholds do not reconstruct occluded fingertips or guarantee correct
pinch detection: the paper explicitly identifies self-occlusion as a failure
mode and uses additional cameras to mitigate it.

Wrist orientation reimplements the PnP estimation described in
[AnyTeleop Section IV-A](https://arxiv.org/html/2307.04577v3#S4.SS1):
hand-local 3D landmarks and corresponding raw-image 2D pixels, with camera
intrinsics/distortion, yield the local-wrist-to-camera rotation. OpenCV SQPNP
is our solver choice; the paper does not specify its exact PnP settings.
RealSense depth still supplies wrist translation, not depth-based orientation
registration. The camera/world and hand/Panda basis transforms are fixed
coordinate adapters. No wrist-twist reversal or current-pose-dependent jaw
symmetry selection is applied. The original dex-retargeting finger inputs
and optimization remain unchanged. This is a paper-based reimplementation,
not a claim to possess unpublished original wrist-estimation source code.
An invalid PnP observation holds the preceding arm command for that frame;
the next frame is estimated normally. Physics, gripper control and recording
continue. The failed wrist target is recorded as NaN with `ik_accepted=false`
and a `wrist_pnp_hold` reason, not replaced by a fabricated orientation.
Live IK requests the full EE pose with the preceding arm command as seed.
Deterministic elbow-seed offsets follow the working Unisis IK interface when
the first solve fails; live random restarts are disabled. Results must meet
small residual tolerances or improve both current pose errors. Full-turn joint
branch changes are rejected. Reached EE goals outrank partial candidates before
joint continuity is compared. Uniform joint interpolation bounds the largest
command change to 0.08rad/update. The old 12mm actual-EE anchor is removed.
These are explicit Genesis arm-interface settings, not claimed as upstream
AnyTeleop/CuRobo implementation or this paper's phase-guided assistance.

Offline regression (does not open RealSense):

```bash
uv run python examples/teleop/anyteleop/replay_recording.py /tmp/anyteleop-recordings/SESSION
```

Set explicit shared input gains/workspace when comparing methods:

```bash
bash examples/teleop/anyteleop/run_anyteleop_realsense_franka_genesis_pcb_cylinder.sh --motion-gain 1.5
bash examples/teleop/anyteleop/run_anyteleop_realsense_franka_genesis_pcb_cylinder.sh --lateral-span 0.8
bash examples/teleop/anyteleop/run_anyteleop_realsense_franka_genesis_pcb_cylinder.sh --scene pcb
```

`--scene pcb` uses the same PCB/table/robot/objects builder as the existing
Franka PCB example. A calibrated input span is not a guarantee that all positions
are reachable under every wrist orientation. Use the same feasible task region
and explicitly matched input calibration in comparisons. This runner
prints measured camera and physics rates; it does not guarantee 250 Hz on CPU.

The preview header has four permanently reserved rows: tracking, missing-hand
and error states never move the RGB/depth images or resize the panel.
Genesis uses an explicit 960x720 viewer at 30FPS rather than allocating a
display-derived 3117x2338 viewer. The RGB-D preview starts at 960x453 and
can be resized independently without changing its image buffer dimensions.

The preview header and one-second logs separate `target_xyz` / `actual_xyz`,
`finger_target` / `tool_actual`, and the independent 2D `finger_image_xy`.
This distinguishes an inferred 3D hand tilt from servo/IK tracking error.
It does not force a downward pose when the detector estimates a tilted hand.
Logs also report capture rate and time spent in detection, IK, GUI and
physics/viewer per reporting interval. A low detection rate is not automatically
reported as a low sensor capture rate.

## Dependencies and verification

The `anyteleop` extra points to the existing local upstream checkout in
`../Paper/24-ndgl-master/external/dex-retargeting`. Keep its assets submodule.
To restore only this dependency and its requirements without removing locally
built camera bindings, use (substitute your `uv` executable if necessary):

```bash
uv pip install --python .venv/bin/python -e ../Paper/24-ndgl-master/external/dex-retargeting
bash examples/teleop/anyteleop/run_anyteleop_realsense_franka_genesis_pcb_cylinder.sh --check-deps
.venv/bin/python -m pytest tests/test_anyteleop_realsense_franka_genesis.py -q
UNISIS_ANYTELEOP_INTEGRATION=1 .venv/bin/python -m pytest tests/test_anyteleop_franka_grasp_integration.py -s
```

The integration test uses known pose inputs and the real upstream gripper
retargeter to check physical lift and release. It does **not** measure human
teleoperation success. For a bounded camera/physics plumbing check:

```bash
bash examples/teleop/anyteleop/run_anyteleop_realsense_franka_genesis_pcb_cylinder.sh --no-viewer --no-preview --duration 10
```

## Method provenance

- Finger mapping: unchanged upstream Panda `vector` configuration and optimizer,
  thumb tip / index tip keypoint vector, upstream scaling and low-pass filter.
- Hand-local frame: upstream `SingleHandDetector` math; MediaPipe Tasks API is
  used to accommodate the installed MediaPipe version. Like the upstream
  non-selfie example, detection receives RAW RGB; preview mirroring occurs
  only after detection. The inferred rotation is not reflected again.
- Wrist translation: RealSense aligned depth deprojection at the wrist.
- Shared position calibration: image X/Y and measured-depth forward reach
  use the original working Unisis workspace functions. This is an
  explicit Genesis input calibration, not an upstream retargeter change or
  a proposed-paper contribution. No axis is locked.
- Coordinate adapter: horizontal selfie RGB/depth preview; arm rotation and
  wrist-depth sampling both use raw, unmirrored optical coordinates directly,
  followed by one consistent raw-optical-to-world basis including base yaw.
  No proposed-method phase locks, target snapping or task assistance.
- Arm rotation: PnP wrist pose estimation reimplemented from AnyTeleop IV-A,
  followed by fixed camera/world and hand/Panda coordinate adapters.
  The specific SQPNP solver choice and Genesis adapter are local implementation
  choices, not unpublished official code. No depth-based rigid alignment,
  twist inversion or gripper-symmetry pose selection remains in this path.
- Arm execution: Genesis seeded IK with residual rejection and native position
  servos; **not CuRobo** and no collision-free trajectory guarantee.
- Timing: independent blocking RGB-D capture with a latest-frame buffer,
  elapsed-time physics advancement; no
  retargeting optimizer modification or proposed-paper mechanisms.

This is an AnyTeleop-style / dex-retargeting-based direct visual baseline.
It is not the complete original system. Report the Genesis arm adapter when
describing the baseline in the paper.
