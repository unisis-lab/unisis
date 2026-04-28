import os

from unisis import Unisis
from unisis.engine.config import CameraConfig, Device, RigidOptionsConfig, SimOptionsConfig

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_MJCF = os.path.join(_ROOT, "assets", "basic", "sensor_contact", "sensor_contact_scene.xml")
SIM_DT = 1.0 / 240.0


def main() -> None:
    sim = Unisis(backend="genesis", device=Device.CPU, service=None)
    sim.initialize()
    sim.start_sync()
    sim.add_entity(
        {
            "id": "sensor_contact_env",
            "type": "mjcf",
            "file": _MJCF,
            "position": [0.0, 0.0, 0.0],
            "rotation": [1.0, 0.0, 0.0, 0.0],
        }
    )
    sim.create_scene(
        auto_build=False,
        camera=CameraConfig(
            camera_pos=(2.8, -2.2, 2.0),
            camera_lookat=(0.0, 0.0, 1.0),
            camera_fov=50,
            max_FPS=60,
        ),
        sim_options=SimOptionsConfig(dt=SIM_DT, substeps=1, gravity=(0.0, 0.0, -9.81)),
        rigid_options=RigidOptionsConfig(
            iterations=120,
            ls_iterations=120,
            noslip_iterations=4,
            constraint_timeconst=0.01,
            tolerance=1e-6,
        ),
        show_viewer=False,
        enable_unity_sync=False,
        add_default_ground=False,
    )
    sim.build_scene(sync_entity_pose=False)
    print(
        f"[sensor_contact_gnp] backend=genesis, dt={SIM_DT}, mjcf={_MJCF}. Ctrl+C to exit."
    )
    try:
        for _ in range(8):
            sim.step()
        env = sim.get_entity("sensor_contact_env")
        hinge_idx = 12  # MJCF hinge DOF index (Genesis)
        for _ in range(3):
            env.control_joint_positions([0.0], joint_indices=[hinge_idx])
            sim.step()
        print("smoke ok")
    finally:
        sim.stop_sync()
        sim.close_scene()


if __name__ == "__main__":
    main()
