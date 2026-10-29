from __future__ import annotations

import argparse
from pathlib import Path

import genesis as gs
import numpy as np

from unisis.synthesis.utils.engines.grasp.geometry import (
    extract_entity_trimesh,
    to_numpy,
)
from unisis.synthesis.utils.engines.shape import (
    MediumTubeRackShapeEngine,
    PcaShapeEngine,
    ScrewRackHoleShapeEngine,
    ShapeContext,
    ShapeEngine,
    ZAlignedShapeEngine,
)


def _mesh_spec(kind: str) -> dict[str, object]:
    root = Path(__file__).resolve().parents[3] / "assets" / "mesh_resource"
    specs = {
        "tube": {
            "file": root / "lab/tube.glb",
            "pos": (0.0, 0.0, 0.6),
            "euler": None,
            "scale": 1.0,
        },
        "screw": {
            "file": root / "screw" / "screw-M8-30.obj",
            "pos": (0.0, 0.0, 0.6),
            "euler": (0.0, 0.0, 90.0),
            "scale": 0.001,
        },
        "rack": {
            "file": root / "lab/tube_rack.glb",
            "pos": (0.0, 0.0, 0.0),
            "euler": (0.0, 0.0, 0.0),
            "scale": 1.0,
        },
        "screw_rack": {
            "file": root / "screw" / "桌置螺丝架.obj",
            "pos": (0.0, 0.0, 0.0),
            "euler": (90.0, 0.0, 0.0),
            "scale": 0.001,
        },
    }
    return specs[kind]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Debug shape-engine axis extraction on the test tube mesh."
    )
    parser.add_argument(
        "--engine",
        default="screw_rack_hole",
        choices=["z_aligned", "pca", "rack_manual", "screw_rack_hole"],
        help="Shape engine used to extract the object direction.",
    )
    parser.add_argument(
        "--object",
        default="screw_rack",
        choices=["tube", "screw", "rack", "screw_rack"],
        help="Which object mesh to inspect.",
    )
    parser.add_argument(
        "--hole-index",
        type=int,
        default=0,
        help="Hole index used by screw_rack_hole engine.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without the Genesis viewer.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=2000,
        help="Number of simulation steps to run.",
    )
    args = parser.parse_args()

    gs.init(backend=gs.cpu)

    scene = gs.Scene(
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(2.0, 0.0, 1.2),
            camera_lookat=(0.0, 0.0, 0.5),
            refresh_rate=60,
        ),
        sim_options=gs.options.SimOptions(
            dt=0.002,
            gravity=(0.0, 0.0, -9.81),
        ),
        show_viewer=not args.headless,
    )

    scene.add_entity(gs.morphs.Plane())
    mesh_spec = _mesh_spec(args.object)
    mesh_entity = scene.add_entity(
        gs.morphs.Mesh(
            file=str(mesh_spec["file"]),
            pos=mesh_spec["pos"],
            euler=mesh_spec["euler"],
            scale=mesh_spec["scale"],
            fixed=True,
        )
    )
    scene.build()

    mesh = extract_entity_trimesh(mesh_entity, prefer_visual=True)
    if args.engine == "pca":
        engine = ShapeEngine([PcaShapeEngine()])
    elif args.engine == "rack_manual":
        engine = ShapeEngine([MediumTubeRackShapeEngine()])
    elif args.engine == "screw_rack_hole":
        engine = ShapeEngine([ScrewRackHoleShapeEngine(hole_index=args.hole_index)])
    else:
        engine = ShapeEngine([ZAlignedShapeEngine()])
    feature = engine.run(
        mesh,
        ShapeContext(
            object_pos=to_numpy(mesh_entity.get_pos()).reshape(-1),
            object_quat_wxyz=to_numpy(mesh_entity.get_quat()).reshape(-1),
        ),
    )[0]

    debug_transform = _frame_from_axis(feature.center_pos, feature.axis_dir)
    debug_frame = scene.draw_debug_frame(
        T=np.eye(4),
        axis_length=0.12,
        origin_size=0.006,
        axis_radius=0.003,
    )
    scene.visualizer.context.update_debug_objects(
        (debug_frame,),
        (debug_transform,),
    )
    print(f"{args.object} / {args.engine} feature:")
    print("  center_pos =", feature.center_pos)
    print("  axis_dir   =", feature.axis_dir)
    if "primary_axis_local" in feature.metadata:
        print("  primary_axis_local =", feature.metadata["primary_axis_local"])
        print("  eigenvalues        =", feature.metadata["eigenvalues"])
    if "local_axis_dir" in feature.metadata:
        print("  local_center       =", feature.metadata["local_center"])
        print("  local_axis_dir     =", feature.metadata["local_axis_dir"])

    for _ in range(args.steps):
        scene.step()


def _frame_from_axis(center_pos: np.ndarray, axis_dir: np.ndarray) -> np.ndarray:
    z_axis = axis_dir / np.linalg.norm(axis_dir)
    helper = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(np.dot(z_axis, helper)) > 0.9:
        helper = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x_axis = np.cross(helper, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = np.column_stack([x_axis, y_axis, z_axis])
    transform[:3, 3] = center_pos
    return transform


if __name__ == "__main__":
    main()
