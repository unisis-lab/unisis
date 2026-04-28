from __future__ import annotations

"""Raw MuJoCo tube/rack scene for comparing contact behavior.

This file bypasses Unisis and Newton, converts the GLB assets into temporary OBJ
files under `output/`, and opens the MuJoCo viewer. Use it to check whether an
instability comes from the asset/collision geometry or from the Newton backend.

Run:
    .venv/bin/python examples/synthesis/diff_sim_test/raw_mujoco_tube_scene.py

Useful args:
    --collision-mode proxy    Use simple visible mesh + stable collision proxy.
    --collision-mode mesh     Use the original mesh directly as collision.
"""

import argparse
import math
import sys
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import trimesh

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

ASSETS = _PROJECT_ROOT / "assets"
TUBE_MESH = ASSETS / "mesh_resource" / "lab" / "tube.glb"
RACK_MESH = ASSETS / "mesh_resource" / "lab" / "tube_rack.glb"
GENERATED_MESH_DIR = _PROJECT_ROOT / "output" / "mujoco_tmp_assets" / "tube_scene"

# Core simulation knobs.
DT = 0.001
GRAVITY = (0.0, 0.0, -9.81)
SOLVER = "Newton"
ITERATIONS = 100
LS_ITERATIONS = 50

# Contact/material knobs.
FRICTION = (0.8, 0.02, 0.005)
SOLREF = (0.005, 1.0)
SOLIMP = (0.9, 0.95, 0.001)
CONDIM = 6
DEFAULT_COLLISION_MODE = "proxy"

# Body knobs.
TABLE_MASS = 10.0
RACK_MASS = 1.0
TUBE_MASS = 0.1
CYLINDER_MASS = 0.1

# Initial poses.
TABLE_POS = (0.5, 0.0, 0.11)
TUBE_POS = (0.45, -0.1, 0.45)
CYLINDER_POS = (0.35, -0.1, 0.45)
RACK_POS = (0.55, 0.2, 0.45)
TUBE_EULER_DEG = (0.0, 0.0, 0.0)
CYLINDER_EULER_DEG = (0.0, 90.0, 0.0)
RACK_EULER_DEG = (0.0, 0.0, 0.0)

# Proxy collision geometry estimated from the mesh bounds. The mesh remains visible,
# while these simple geoms carry contact and mass for much more stable diagnostics.
TUBE_PROXY_CENTER = (0.012, 0.0854, -0.086)
TUBE_PROXY_RADIUS = 0.008
TUBE_PROXY_HALF_LENGTH = 0.075
TUBE_PROXY_EULER_DEG = (-90.0, 0.0, 0.0)
RACK_PROXY_CENTER = (0.0, 0.0405, -0.11)
RACK_PROXY_HALF_SIZE = (0.0984, 0.0405, 0.036)


def _quat_wxyz_from_euler_deg(
    euler_xyz_deg: tuple[float, float, float],
) -> tuple[float, float, float, float]:
    rx, ry, rz = (math.radians(float(v)) for v in euler_xyz_deg)
    cx, sx = math.cos(rx * 0.5), math.sin(rx * 0.5)
    cy, sy = math.cos(ry * 0.5), math.sin(ry * 0.5)
    cz, sz = math.cos(rz * 0.5), math.sin(rz * 0.5)

    qx = sx * cy * cz - cx * sy * sz
    qy = cx * sy * cz + sx * cy * sz
    qz = cx * cy * sz - sx * sy * cz
    qw = cx * cy * cz + sx * sy * sz
    return qw, qx, qy, qz


def _mesh_to_obj(glb_path: Path, obj_name: str) -> Path:
    GENERATED_MESH_DIR.mkdir(parents=True, exist_ok=True)
    obj_path = GENERATED_MESH_DIR / obj_name

    loaded = trimesh.load(glb_path, force="scene")
    if isinstance(loaded, trimesh.Scene):
        mesh = loaded.dump(concatenate=True)
    else:
        mesh = loaded
    if mesh.is_empty:
        raise ValueError(f"Mesh is empty after loading: {glb_path}")

    mesh.export(obj_path)
    return obj_path


def _make_xml(
    tube_obj: Path, rack_obj: Path, *, collision_mode: str = DEFAULT_COLLISION_MODE
) -> str:
    gravity = " ".join(str(v) for v in GRAVITY)
    friction = " ".join(str(v) for v in FRICTION)
    solref = " ".join(str(v) for v in SOLREF)
    solimp = " ".join(str(v) for v in SOLIMP)
    tube_quat = " ".join(str(v) for v in _quat_wxyz_from_euler_deg(TUBE_EULER_DEG))
    cylinder_quat = " ".join(
        str(v) for v in _quat_wxyz_from_euler_deg(CYLINDER_EULER_DEG)
    )
    rack_quat = " ".join(str(v) for v in _quat_wxyz_from_euler_deg(RACK_EULER_DEG))
    tube_proxy_center = " ".join(str(v) for v in TUBE_PROXY_CENTER)
    tube_proxy_quat = " ".join(
        str(v) for v in _quat_wxyz_from_euler_deg(TUBE_PROXY_EULER_DEG)
    )
    rack_proxy_center = " ".join(str(v) for v in RACK_PROXY_CENTER)
    rack_proxy_half_size = " ".join(str(v) for v in RACK_PROXY_HALF_SIZE)
    if collision_mode == "mesh":
        tube_geoms = f'<geom name="tube_geom" type="mesh" mesh="tube_mesh" mass="{TUBE_MASS}" rgba="0.2 0.85 1.0 0.55"/>'
        rack_geoms = f'<geom name="rack_geom" type="mesh" mesh="rack_mesh" mass="{RACK_MASS}" rgba="0.9 0.9 0.95 0.75"/>'
    elif collision_mode == "proxy":
        tube_geoms = f"""
      <geom name="tube_visual" type="mesh" mesh="tube_mesh" density="0" contype="0" conaffinity="0" rgba="0.2 0.85 1.0 0.55"/>
      <geom name="tube_collision" type="cylinder" pos="{tube_proxy_center}" quat="{tube_proxy_quat}"
            size="{TUBE_PROXY_RADIUS} {TUBE_PROXY_HALF_LENGTH}" mass="{TUBE_MASS}" rgba="0.2 0.85 1.0 0.18"/>"""
        rack_geoms = f"""
      <geom name="rack_visual" type="mesh" mesh="rack_mesh" density="0" contype="0" conaffinity="0" rgba="0.9 0.9 0.95 0.75"/>
      <geom name="rack_collision" type="box" pos="{rack_proxy_center}" size="{rack_proxy_half_size}"
            mass="{RACK_MASS}" rgba="0.9 0.9 0.95 0.18"/>"""
    else:
        raise ValueError(f"Unsupported collision_mode: {collision_mode!r}")

    return f"""
<mujoco model="raw_mujoco_tube_scene">
  <compiler angle="radian" autolimits="true" meshdir="{GENERATED_MESH_DIR}"/>
  <option timestep="{DT}" gravity="{gravity}" solver="{SOLVER}" iterations="{ITERATIONS}" ls_iterations="{LS_ITERATIONS}"/>

  <default>
    <geom condim="{CONDIM}" friction="{friction}" solref="{solref}" solimp="{solimp}" contype="1" conaffinity="1"/>
    <joint damping="0.001"/>
  </default>

  <asset>
    <mesh name="tube_mesh" file="{tube_obj.name}"/>
    <mesh name="rack_mesh" file="{rack_obj.name}"/>
  </asset>

  <worldbody>
    <light name="light" pos="0 0 3" dir="0 0 -1"/>
    <camera name="main_camera" pos="1.2 -1.4 0.9" xyaxes="0.75 0.66 0 -0.32 0.36 0.88"/>
    <geom name="floor" type="plane" size="2 2 0.01" rgba="0.82 0.82 0.78 1"/>

    <body name="table" pos="{TABLE_POS[0]} {TABLE_POS[1]} {TABLE_POS[2]}">
      <geom name="table_box" type="box" size="0.25 0.4 0.1" mass="{TABLE_MASS}" rgba="0.55 0.42 0.30 1"/>
    </body>

    <body name="tube" pos="{TUBE_POS[0]} {TUBE_POS[1]} {TUBE_POS[2]}" quat="{tube_quat}">
      <freejoint/>
      {tube_geoms}
    </body>

    <body name="cylinder_tube" pos="{CYLINDER_POS[0]} {CYLINDER_POS[1]} {CYLINDER_POS[2]}" quat="{cylinder_quat}">
      <freejoint/>
      <geom name="cylinder_tube_geom" type="cylinder" size="0.025 0.09" mass="{CYLINDER_MASS}" rgba="1.0 0.7 0.15 0.7"/>
    </body>

    <body name="rack" pos="{RACK_POS[0]} {RACK_POS[1]} {RACK_POS[2]}" quat="{rack_quat}">
      <freejoint/>
      {rack_geoms}
    </body>
  </worldbody>
</mujoco>
"""


def _body_position(model: mujoco.MjModel, data: mujoco.MjData, name: str) -> np.ndarray:
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    return np.asarray(data.xpos[body_id], dtype=np.float64)


def main() -> None:
    parser = argparse.ArgumentParser(description="Raw MuJoCo tube/rack scene.")
    parser.add_argument(
        "--collision-mode",
        choices=("proxy", "mesh"),
        default=DEFAULT_COLLISION_MODE,
        help="Use extra simple collision geoms, or collide with the original mesh directly.",
    )
    args = parser.parse_args()

    tube_obj = _mesh_to_obj(TUBE_MESH, "tube.obj")
    rack_obj = _mesh_to_obj(RACK_MESH, "tube_rack.obj")
    model = mujoco.MjModel.from_xml_string(
        _make_xml(tube_obj, rack_obj, collision_mode=args.collision_mode)
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    print(
        "[RawMuJoCoTube] "
        f"solver={SOLVER} dt={DT} iterations={ITERATIONS} ls_iterations={LS_ITERATIONS} "
        f"friction={FRICTION} solref={SOLREF} solimp={SOLIMP} condim={CONDIM} "
        f"collision_mode={args.collision_mode} "
        f"tube_mass={TUBE_MASS} rack_mass={RACK_MASS} cylinder_mass={CYLINDER_MASS}"
    )
    print(f"[RawMuJoCoTube] generated_mesh_dir={GENERATED_MESH_DIR}")

    print(
        "[RawMuJoCoTube] "
        f"initial_tube_pos={_body_position(model, data, 'tube')} "
        f"initial_cylinder_pos={_body_position(model, data, 'cylinder_tube')} "
        f"initial_rack_pos={_body_position(model, data, 'rack')}"
    )
    mujoco.viewer.launch(model, data)


if __name__ == "__main__":
    main()
