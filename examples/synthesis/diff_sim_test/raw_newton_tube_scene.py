from __future__ import annotations

"""Raw Newton tube/rack scene for differential simulator debugging.

This file bypasses Unisis and builds the scene directly with Newton. Use it to
tune Newton solver/contact settings and compare mesh behavior against MuJoCo.

Run:
    .venv/bin/python examples/synthesis/diff_sim_test/raw_newton_tube_scene.py

Useful args:
    --steps N          Number of simulation steps to run. Default: 2000.
    --print-every N    Print object poses every N steps. Default: 100.
    --with-franka      Also load the FR3 URDF.
    --gpu              Finalize the model on the default GPU. Enabled by default.
"""

import argparse
import math
import sys
from pathlib import Path

import newton
import newton.viewer as nv
import numpy as np
import warp as wp
from newton._src.sim.collide import CollisionPipeline
from newton._src.utils.mesh import load_meshes_from_file

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

ASSETS = _PROJECT_ROOT / "assets"
FRANKA_URDF = ASSETS / "franka_emika_panda" / "urdf" / "fr3_franka_hand.urdf"
TUBE_MESH = ASSETS / "mesh_resource" / "lab" / "tube.glb"
RACK_MESH = ASSETS / "mesh_resource" / "lab" / "tube_rack.glb"

# Core simulation knobs.
DT = 0.002
SUBSTEPS = 4
XPBD_ITERATIONS = 100
MUJOCO_NJMAX = 1000
GRAVITY = (0.0, 0.0, -9.81)
RIGID_CONTACT_MAX = 50000

# Body/material knobs.
TABLE_KINEMATIC = True
RACK_KINEMATIC = False
TUBE_KINEMATIC = False
TABLE_MASS = 10.0
RACK_MASS = 1.0
TUBE_MASS = 0.05
CYLINDER_MASS = 0.05
FRICTION = 0.8
TORSIONAL_FRICTION = 0.02
ROLLING_FRICTION = 0.005
RESTITUTION = 0.0
CONTACT_KE = 50000.0
CONTACT_KD = 1000.0
CONTACT_KF = 1000.0
CONTACT_MARGIN = 0.005
MESH_MAXHULLVERT = 64

# Initial poses.
TABLE_POS = (0.5, 0.0, 0.11)
TUBE_POS = (0.45, -0.1, 0.45)
CYLINDER_POS = (0.35, -0.1, 0.45)
RACK_POS = (0.55, 0.2, 0.45)
TUBE_EULER_DEG = (0.0, 0.0, 0.0)
CYLINDER_EULER_DEG = (0.0, 90.0, 0.0)
RACK_EULER_DEG = (0.0, 0.0, 0.0)


def _quat_xyzw_from_euler_deg(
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
    return qx, qy, qz, qw


def _xform(
    pos: tuple[float, float, float],
    quat_xyzw: tuple[float, float, float, float] | None = None,
    *,
    euler_deg: tuple[float, float, float] | None = None,
):
    if euler_deg is not None:
        quat_xyzw = _quat_xyzw_from_euler_deg(euler_deg)
    if quat_xyzw is None:
        quat_xyzw = (0.0, 0.0, 0.0, 1.0)
    px, py, pz = (float(x) for x in pos)
    qx, qy, qz, qw = (float(x) for x in quat_xyzw)
    return wp.transform(wp.vec3(px, py, pz), wp.quat(qx, qy, qz, qw))


def _shape_cfg(collision: bool = True):
    cfg = newton.ModelBuilder.ShapeConfig()
    cfg.mu = FRICTION
    cfg.mu_torsional = TORSIONAL_FRICTION
    cfg.mu_rolling = ROLLING_FRICTION
    cfg.restitution = RESTITUTION
    cfg.ke = CONTACT_KE
    cfg.kd = CONTACT_KD
    cfg.kf = CONTACT_KF
    cfg.margin = CONTACT_MARGIN
    if not collision:
        cfg.has_shape_collision = False
    return cfg


def _add_mesh_body(
    builder: newton.ModelBuilder,
    *,
    label: str,
    file: Path,
    pos: tuple[float, float, float],
    mass: float,
    is_kinematic: bool,
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    collision: bool = True,
    euler_deg: tuple[float, float, float] | None = None,
) -> int:
    body = builder.add_body(
        xform=_xform(pos, euler_deg=euler_deg),
        mass=float(mass),
        label=label,
        is_kinematic=is_kinematic,
    )
    meshes = load_meshes_from_file(
        str(file),
        scale=np.asarray(scale, dtype=np.float64),
        maxhullvert=MESH_MAXHULLVERT,
    )
    cfg = _shape_cfg(collision=collision)
    for mesh in meshes:
        builder.add_shape_mesh(body, mesh=mesh, cfg=cfg, label=f"{label}_mesh")
    return body


def _add_scene(builder: newton.ModelBuilder, *, with_franka: bool) -> dict[str, int]:
    bodies: dict[str, int] = {}

    builder.default_shape_cfg.mu = FRICTION
    builder.add_shape_plane(
        body=-1,
        width=0.0,
        length=0.0,
        cfg=_shape_cfg(collision=True),
        label="ground",
    )

    if with_franka:
        builder.default_body_armature = 0.01
        builder.default_joint_cfg.armature = 0.01
        builder.default_joint_cfg.target_ke = 2000.0
        builder.default_joint_cfg.target_kd = 1.0
        builder.add_urdf(
            str(FRANKA_URDF),
            xform=_xform((0.0, 0.0, 0.0)),
            floating=False,
            enable_self_collisions=True,
            ignore_inertial_definitions=True,
        )

    table = builder.add_body(
        xform=_xform(TABLE_POS),
        mass=TABLE_MASS,
        label="table",
        is_kinematic=TABLE_KINEMATIC,
    )
    builder.add_shape_box(
        table,
        hx=0.25,
        hy=0.4,
        hz=0.1,
        cfg=_shape_cfg(collision=True),
        label="table_box",
    )
    bodies["table"] = table

    bodies["tube"] = _add_mesh_body(
        builder,
        label="tube",
        file=TUBE_MESH,
        pos=TUBE_POS,
        mass=TUBE_MASS,
        is_kinematic=TUBE_KINEMATIC,
        euler_deg=TUBE_EULER_DEG,
    )
    cylinder = builder.add_body(
        xform=_xform(CYLINDER_POS, euler_deg=CYLINDER_EULER_DEG),
        mass=CYLINDER_MASS,
        label="cylinder_tube",
        is_kinematic=False,
    )
    builder.add_shape_cylinder(
        cylinder,
        radius=0.025,
        half_height=0.09,
        cfg=_shape_cfg(collision=True),
        label="cylinder_tube_shape",
    )
    bodies["cylinder_tube"] = cylinder
    bodies["rack"] = _add_mesh_body(
        builder,
        label="rack",
        file=RACK_MESH,
        pos=RACK_POS,
        mass=RACK_MASS,
        is_kinematic=RACK_KINEMATIC,
        euler_deg=RACK_EULER_DEG,
    )
    return bodies


def _body_pose(state, body_index: int) -> tuple[np.ndarray, np.ndarray]:
    raw = state.body_q.numpy()[body_index]
    tf = wp.transform(*[float(x) for x in raw])
    pos = np.asarray(wp.transform_get_translation(tf), dtype=np.float64)
    quat_xyzw = np.asarray(wp.transform_get_rotation(tf), dtype=np.float64)
    return pos, quat_xyzw


def _simulate_step(
    model,
    solver,
    state_0,
    state_1,
    control,
    contacts,
    sim_dt: float,
    *,
    use_mujoco_solver: bool,
):
    state_0.clear_forces()
    if not use_mujoco_solver:
        model.collide(state_0, contacts)
    solver.step(state_0, state_1, control, contacts, sim_dt)
    state_0, state_1 = state_1, state_0
    if use_mujoco_solver:
        solver.update_contacts(contacts, state_0)
    elif state_0.joint_q is not None and state_0.joint_qd is not None:
        try:
            newton.eval_ik(model, state_0, state_0.joint_q, state_0.joint_qd)
        except Exception:
            pass
    return state_0, state_1


def main() -> None:
    parser = argparse.ArgumentParser(description="Raw Newton tube/rack scene.")
    parser.add_argument(
        "--gpu",
        action="store_true",
        default=True,
        help="Finalize model on default GPU.",
    )
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--print-every", type=int, default=100)
    parser.add_argument("--with-franka", action="store_true")
    args = parser.parse_args()

    builder = newton.ModelBuilder()
    bodies = _add_scene(builder, with_franka=args.with_franka)
    model = builder.finalize(device=None if args.gpu else "cpu")
    model.set_gravity(GRAVITY)
    use_mujoco_solver = True
    solver = newton.solvers.SolverMuJoCo(
        model,
        solver="newton",
        njmax=MUJOCO_NJMAX,
        nconmax=RIGID_CONTACT_MAX,
        use_mujoco_cpu=False,
    )
    state_0 = model.state()
    state_1 = model.state()
    control = model.control()
    collision_pipeline = CollisionPipeline(
        model,
        broad_phase="explicit",
        rigid_contact_max=RIGID_CONTACT_MAX,
    )
    contacts = model.contacts(collision_pipeline=collision_pipeline)
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    viewer = nv.ViewerGL(headless=False)
    if viewer is not None:
        viewer.set_model(model)

    sim_dt = DT / SUBSTEPS
    sim_time = 0.0
    print(
        "[RawNewtonTube] "
        f"solver=SolverMuJoCo dt={DT} substeps={SUBSTEPS} "
        f"njmax={MUJOCO_NJMAX} nconmax={RIGID_CONTACT_MAX} "
        f"rigid_contact_max={RIGID_CONTACT_MAX} "
        f"contact_ke={CONTACT_KE} contact_kd={CONTACT_KD} "
        f"contact_margin={CONTACT_MARGIN} "
        f"tube_mass={TUBE_MASS} rack_kinematic={RACK_KINEMATIC} "
        f"table_kinematic={TABLE_KINEMATIC} tube_kinematic={TUBE_KINEMATIC} "
        f"franka={args.with_franka}"
    )
    try:
        for step_idx in range(args.steps):
            for _ in range(SUBSTEPS):
                state_0, state_1 = _simulate_step(
                    model,
                    solver,
                    state_0,
                    state_1,
                    control,
                    contacts,
                    sim_dt,
                    use_mujoco_solver=use_mujoco_solver,
                )
                sim_time += sim_dt
            if viewer is not None:
                viewer.begin_frame(sim_time)
                viewer.log_state(state_0)
                viewer.log_contacts(contacts, state_0)
                viewer.end_frame()
            if args.print_every > 0 and step_idx % args.print_every == 0:
                tube_pos, tube_quat = _body_pose(state_0, bodies["tube"])
                cyl_pos, cyl_quat = _body_pose(state_0, bodies["cylinder_tube"])
                rack_pos, rack_quat = _body_pose(state_0, bodies["rack"])
                print(
                    f"step={step_idx} "
                    f"tube_pos={tube_pos} tube_quat_xyzw={tube_quat} "
                    f"cylinder_pos={cyl_pos} cylinder_quat_xyzw={cyl_quat} "
                    f"rack_pos={rack_pos} rack_quat_xyzw={rack_quat}"
                )
    finally:
        if viewer is not None:
            viewer.close()


if __name__ == "__main__":
    main()
