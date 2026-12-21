"""Franka finger arrays sense localized contact while physically gripping a sphere."""

import argparse
import json
from pathlib import Path

import numpy as np

from examples._capture import add_camera, save_camera
from examples.robot.franka._model import FR3_INITIAL_POSE, FR3_URDF, JOINTS_FR3
from unisis import Unisis
from unisis.engine.config import Device, RigidOptionsConfig, SimOptionsConfig

DT = 0.002
NX, NY = 12, 12
RADIUS = 0.022
PROBE_RADIUS = 0.001
TABLE_HEIGHT = 0.15
# Inner face of the URDF rubber tip: y = 7.58 mm - 15.2 mm / 2.
GRID_LO = (-0.008, -0.00002, 0.037)
GRID_HI = (0.008, -0.00002, 0.0535)


def verify_grasp(report):
    counts = np.asarray(report["gripped_active_probes"])
    ranges = np.asarray(report["gripped_depth_range_m"])
    return bool(
        report["open_max_depth_m"] < 1e-8
        and report["approach_max_depth_m"] < 1e-8
        and np.all((counts > 0) & (counts < report["probes_per_finger"]))
        and np.all(ranges[:, 1] - ranges[:, 0] > 0.0001)
        and max(report["geometry_max_depth_error_m"]["gripped"]) < 1e-5
        and report["minimum_lift_hold_height_m"]
        > report["table_height_m"] + report["sphere_radius_m"] + 0.06
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-b", "--backend", choices=("g",), default="g", help="Tactile sensors require Genesis")
    parser.add_argument("-v", "--vis", action="store_true", help="Show the native viewer")
    parser.add_argument("--output", type=Path, default=Path("outputs/tactile-sphere"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sim = Unisis(backend="genesis", device=Device.CPU)
    sim.initialize()
    history, positions, openings, times, phases = [], [], [], [], []
    snapshots = {}
    geometry_checks = {}
    tick = 0
    try:
        sim.add_entity({"type": "plane"})
        robot = sim.add_entity(
            {
                "type": "urdf",
                "file": FR3_URDF,
                "use_fixed_base": True,
                "links_to_keep": ["fr3_hand"],
            }
        )
        sim.add_entity(
            {
                "type": "box",
                "size": [0.25, 0.25, TABLE_HEIGHT],
                "position": [0.5, 0, TABLE_HEIGHT / 2],
                "fixed": True,
                "surface_color": [0.32, 0.24, 0.17],
            }
        )
        sphere = sim.add_entity(
            {
                "type": "sphere",
                "radius": RADIUS,
                "position": [0.5, 0, TABLE_HEIGHT + RADIUS],
                "surface_color": [0.95, 0.45, 0.12],
                "density": 300,
                "friction": 1.0,
            }
        )
        sim.create_scene(
            auto_build=False,
            show_viewer=args.vis,
            enable_unity_sync=False,
            sim_options=SimOptionsConfig(dt=DT),
            rigid_options=RigidOptionsConfig(
                iterations=100,
                ls_iterations=100,
                noslip_iterations=5,
                constraint_timeconst=0.01,
                tolerance=1e-6,
            ),
        )
        handles = [
            sim.add_entity_sensor(
                robot,
                {
                    "type": "tactile",
                    "mode": "contact",
                    "link": link,
                    "layout": "grid_on_plane",
                    "grid_lo": GRID_LO,
                    "grid_hi": GRID_HI,
                    "normal": (0, -1, 0),
                    "nx": NX,
                    "ny": NY,
                    "probe_radius": PROBE_RADIUS,
                },
            )
            for link in ("fr3_leftfinger", "fr3_rightfinger")
        ]
        camera = add_camera(sim, (0.82, -0.32, 0.50), (0.5, 0, 0.25))
        sim.build_scene()
        indices = robot.get_joint_indices(list(JOINTS_FR3))
        robot.set_joint_gains(
            [4500, 4500, 3500, 3500, 2000, 2000, 2000, 100, 100],
            [450, 450, 350, 350, 200, 200, 200, 10, 10],
            indices,
        )
        robot.set_dofs_position(FR3_INITIAL_POSE, indices)
        robot.control_joint_positions(FR3_INITIAL_POSE, indices)

        def capture(name):
            snapshots[name] = len(history) - 1
            save_camera(sim, camera, args.output / f"{name}.png")
            # Independent geometry check: measured probe depth against the free sphere.
            from scipy.spatial.transform import Rotation

            from unisis.sensors.tactile import grid_on_plane

            local = grid_on_plane(GRID_LO, GRID_HI, (0, -1, 0), NX, NY).reshape(-1, 3)
            differences = []
            for side, link in enumerate(("fr3_leftfinger", "fr3_rightfinger")):
                pos, quat = robot.get_link_pose(link)
                quat = np.asarray(quat).reshape(4)
                world = Rotation.from_quat(quat[[1, 2, 3, 0]]).apply(
                    local
                ) + np.asarray(pos).reshape(3)
                expected = np.maximum(
                    0,
                    PROBE_RADIUS
                    + RADIUS
                    - np.linalg.norm(world - positions[-1], axis=-1),
                )
                measured = np.linalg.norm(history[-1][side], axis=-1)
                differences.append(float(np.abs(expected - measured).max()))
            geometry_checks[name] = differences

        def step(phase):
            nonlocal tick
            sim.step()
            tick += 1
            if tick % 5:
                return
            values = np.stack(
                [np.asarray(sim.get_sensor_output(h)["displacement"]) for h in handles]
            )
            if values.shape != (2, NX * NY, 3) or not np.isfinite(values).all():
                raise RuntimeError("Invalid tactile array")
            history.append(values)
            positions.append(np.asarray(sphere.get_pos()).reshape(3).copy())
            openings.append(
                np.asarray(robot.get_dof_positions(indices[7:])).reshape(2).copy()
            )
            times.append(tick * DT)
            phases.append(phase)
            if (
                phase == "close"
                and "first-contact" not in snapshots
                and np.linalg.norm(values, axis=-1).max() > 1e-5
            ):
                capture("first-contact")

        def move(z):
            q = np.asarray(
                robot.inverse_kinematics(
                    [0.5, 0, z],
                    "fr3_hand",
                    target_quat=[0, 1, 0, 0],
                    init_qpos=np.asarray(robot.get_dof_positions()).reshape(-1),
                )[0]
            ).reshape(-1)
            robot.control_joint_positions(q[indices[:7]], indices[:7])

        for _ in range(100):
            step("settle")
        grasp_z = TABLE_HEIGHT + RADIUS + 0.0584 + 0.04525
        move(0.40)
        for _ in range(800):
            step("approach")
        # Approach vertically with a smooth velocity profile, avoiding a large
        # joint-target step that can swing a fingertip into the table.
        for i in range(600):
            if i % 10 == 0:
                u = (i + 1) / 600
                blend = u * u * (3 - 2 * u)
                move(0.40 + (grasp_z - 0.40) * blend)
            step("approach")
        move(grasp_z)
        for _ in range(200):
            step("approach")
        hand = np.asarray(robot.get_link_pose("fr3_hand")[0]).reshape(3)
        if np.linalg.norm(hand - [0.5, 0, grasp_z]) > 0.01:
            raise RuntimeError(f"Arm missed the grasp pose: {hand}")
        capture("open")
        print(
            "Open hand",
            robot.get_link_pose("fr3_hand"),
            "sphere",
            positions[-1],
            flush=True,
        )
        for i in range(800):
            opening = 0.04 + (0.016 - 0.04) * (i + 1) / 800
            robot.control_joint_positions([opening, opening], indices[7:])
            step("close")
        for _ in range(200):
            step("hold")
        capture("gripped")
        move(grasp_z + 0.12)
        for _ in range(600):
            step("lift")
        for _ in range(300):
            step("lift-hold")
        capture("lifted")
        values = np.asarray(history)
        depth = np.linalg.norm(values, axis=-1)
        np.savez(
            args.output / "readings.npz",
            displacement=values,
            time_s=times,
            sphere_position=positions,
            finger_position=openings,
            phase=phases,
            grid_shape=[NY, NX],
            grid_lo=GRID_LO,
            grid_hi=GRID_HI,
            probe_radius_m=PROBE_RADIUS,
            mode="contact",
        )
        counts = (depth > 1e-5).sum(axis=-1)
        held = depth[snapshots["gripped"]]
        report = {
            "backend": "genesis",
            "mode": "contact",
            "snapshots": snapshots,
            "sphere_radius_m": RADIUS,
            "table_height_m": TABLE_HEIGHT,
            "contact_threshold_m": 1e-5,
            "geometry_max_depth_error_m": geometry_checks,
            "probes_per_finger": NX * NY,
            "probe_radius_m": PROBE_RADIUS,
            "open_max_depth_m": float(depth[snapshots["open"]].max()),
            "approach_max_depth_m": float(depth[np.array(phases) == "approach"].max()),
            "gripped_active_probes": counts[snapshots["gripped"]].tolist(),
            "gripped_depth_range_m": [[float(x.min()), float(x.max())] for x in held],
            "final_sphere_position_m": positions[-1].tolist(),
            "minimum_lift_hold_height_m": float(
                np.asarray(positions)[np.array(phases) == "lift-hold", 2].min()
            ),
        }
        report["passed"] = verify_grasp(report)
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)
        if not report["passed"]:
            raise RuntimeError(
                "Physical grip/localized contact checks failed; inspect saved measurements"
            )
    finally:
        sim.close_scene()


if __name__ == "__main__":
    main()
