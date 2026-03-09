"""
G1 standing/walking demo (PyBullet): same GR00T policy as g1_demo, with PyBullet backend.
- CPU, PyBullet viewer on by default. Pelvis/orientation aligned for policy obs.
- If robot lies on ground or feet point wrong way, set urdf_up_axis="y" in entity config (Y-up URDF).
Usage: python examples/unisis_example/g1_demo_pybullet.py
       python examples/unisis_example/g1_demo_pybullet.py --no-viewer
"""

import argparse
import os
import sys
import time

_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _root not in sys.path:
    sys.path.insert(0, _root)

from unisis import Unisis
from unisis.engine.config import Device, SimOptionsConfig
from unisis.utils import get_example_root, resolve_asset_path_preset

_root = get_example_root(__file__)
from examples.unisis_example.g1_policy_runner import (
    DEFAULT_ANGLES_29,
    G1PolicyRunner,
)

SIM_DT = 0.02
G1_INITIAL_Z = 0.8
ONNX_NAME = "GR00T-WholeBodyControl-Walk.onnx"
POLICY_CMD_VX = 0.5


def _onnx_path():
    return os.path.abspath(
        os.path.join(
            _root,
            "assets",
            "g1_lerobot_policies",
            "GR00T-WholeBodyControl_g1",
            ONNX_NAME,
        )
    )


def main():
    parser = argparse.ArgumentParser(description="G1 PyBullet (GR00T ONNX)")
    parser.add_argument(
        "--no-viewer",
        dest="show_viewer",
        action="store_false",
        default=True,
        help="Disable PyBullet GUI",
    )
    parser.add_argument("-c", "--cpu", action="store_true", default=True)
    args = parser.parse_args()

    onnx_path = _onnx_path()
    if not os.path.isfile(onnx_path):
        print(f"[WARNING] ONNX not found: {onnx_path}")
        return

    runner = G1PolicyRunner(onnx_path, default_height=G1_INITIAL_Z)
    env_cfg = runner.get_env_cfg()

    sim = Unisis(backend="pybullet", service=None, device=Device.CPU)
    sim.initialize()

    sim.add_entity({"type": "plane", "position": [0, 0, 0]})
    base_init_pos = list(env_cfg.get("base_init_pos", [0.0, 0.0, G1_INITIAL_Z]))
    base_init_quat = list(env_cfg.get("base_init_quat", [1.0, 0.0, 0.0, 0.0]))
    g1_urdf = resolve_asset_path_preset("g1", project_root=_root)

    # Pelvis/orientation for policy is resolved via base link (see PyBulletEntity get_link).
    # If your URDF is Y-up and robot lies on ground, add "urdf_up_axis": "y" to rotate to Z-up.
    g1_entity = sim.add_entity(
        {
            "type": "urdf",
            "file": g1_urdf,
            "position": base_init_pos,
            "rotation": base_init_quat,
            "use_fixed_base": False,
        }
    )

    sim.create_scene(
        auto_build=False,
        sim_options=SimOptionsConfig(dt=SIM_DT, gravity=(0.0, 0.0, -9.81)),
        show_viewer=args.show_viewer,
        enable_unity_sync=False,
    )
    sim.build_scene(sync_entity_pose=True)

    if g1_entity.get_joint_count() == 0:
        print("[ERROR] G1 has no joints")
        return

    motors_dof_idx, joint_names, n_motors = runner.setup_entity(g1_entity)
    if n_motors == 0:
        print("[ERROR] No actuator joints found")
        return

    missing = runner.get_missing_policy_joint_names()
    if missing:
        names_preview = missing[:5]
        if len(missing) > 5:
            names_preview = names_preview + ["..."]
        print(f"[WARNING] joint mapping incomplete, missing: {names_preview}")
        return

    if g1_entity.get_link("pelvis") is None:
        print("[WARNING] pelvis link not found (policy needs it for orientation)")

    # Initial standing pose (same as Genesis): policy default angles so robot starts stable
    default_pos = runner.get_default_dof_pos()
    g1_entity.set_dofs_position(default_pos.tolist(), motors_dof_idx)
    for _ in range(10):
        sim.step()
    g1_entity.update_from_backend()
    g1_entity.save_initial_state()

    print(f"[PyBullet] Policy loaded: {onnx_path}")
    print("[G1] Policy control started (Ctrl+C to exit)")

    step_count = 0
    try:
        while True:
            try:
                runner.run_step(
                    sim,
                    g1_entity,
                    height_cmd=G1_INITIAL_Z,
                    cmd_vx=POLICY_CMD_VX,
                )
            except Exception as e:
                print(f"[WARNING] step failed: {e}")
            sim.step()
            step_count += 1
            time.sleep(SIM_DT)
    except KeyboardInterrupt:
        print("Interrupted")
    finally:
        sim.close_scene()
        print("Done.")


if __name__ == "__main__":
    main()
