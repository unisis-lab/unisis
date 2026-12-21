"""Shared FR3 scene for control, camera capture and dataset examples."""

import numpy as np

from examples.robot.franka._model import FR3_INITIAL_POSE, FR3_URDF, JOINTS_FR3
from unisis import Unisis
from unisis.engine.config import CameraConfig, Device, SimOptionsConfig, load_default


class FrankaScene:
    def __init__(self, backend, *, client=False, vis=False, capture=False, camera_rig=False):
        if camera_rig and backend != "genesis":
            raise NotImplementedError(
                "The wrist camera rig currently requires Genesis entity cameras"
            )
        self.sim = Unisis(
            backend=backend,
            device=Device.CPU,
            service=load_default()["service"] if client else None,
        )
        self.sensor_handles_by_name = {}
        self.sim.initialize()
        try:
            self.sim.start_sync()
            self.sim.add_entity({"type": "plane"})
            self.robot = self.sim.add_entity(
                {
                    "type": "urdf",
                    "file": FR3_URDF,
                    "use_fixed_base": True,
                    "links_to_keep": ["fr3_hand"],
                }
            )
            self.sim.add_entity(
                {
                    "type": "box",
                    "size": [0.05, 0.05, 0.05],
                    "position": [0.5, 0, 0.025],
                    "surface_color": [0.55, 0.35, 0.18],
                }
            )
            self.sim.create_scene(
                auto_build=False,
                show_viewer=vis,
                enable_unity_sync=client,
                sim_options=SimOptionsConfig(dt=0.002),
                camera=CameraConfig(
                    camera_pos=(1.4, -1.4, 1), camera_lookat=(0.25, 0, 0.3)
                ),
            )
            if capture:
                from examples._capture import add_camera

                self.sensor_handles_by_name["overview"] = add_camera(
                    self.sim, (0.95, -0.1, 1.04), (0.3, 0.06, 0.64)
                )
            if camera_rig:
                from examples._capture import add_camera

                self.sensor_handles_by_name["front"] = add_camera(
                    self.sim, (1.25, -1.15, 0.95), (0.3, 0, 0.25)
                )
                self.sensor_handles_by_name["side"] = add_camera(
                    self.sim, (0.8, 0.75, 0.6), (0.45, 0, 0.15)
                )
                self.sensor_handles_by_name["wrist"] = self.sim.add_entity_sensor(
                    self.robot,
                    {
                        "type": "camera",
                        "link": "fr3_hand",
                        "pos": (0.09, 0, 0.02),
                        "lookat": (0, 0, 0.18),
                        "up": (1, 0, 0),
                        "res": (1280, 960),
                        "fov": 85,
                        "output": ("rgb",),
                    },
                )
            self.sim.build_scene()
            self.indices = self.robot.get_joint_indices(list(JOINTS_FR3))
            self.robot.set_joint_gains(
                [4500, 4500, 3500, 3500, 2000, 2000, 2000, 100, 100],
                [450, 450, 350, 350, 200, 200, 200, 10, 10],
                self.indices,
            )
            self.robot.set_dofs_position(FR3_INITIAL_POSE, self.indices)
            self.robot.control_joint_positions(FR3_INITIAL_POSE, self.indices)
            self.step(200)
        except Exception:
            self.close()
            raise

    def get_ee_pose(self):
        return self.robot.get_link_pose("fr3_hand")

    def get_current_qpos(self):
        return np.asarray(self.robot.get_dof_positions(self.indices)).reshape(-1)

    def get_motion_joint_indices(self):
        return list(range(7))

    def solve_ik_to_pose(self, *, target_pos, target_quat, init_qpos):
        result = self.robot.inverse_kinematics(
            target_pos, "fr3_hand", target_quat=target_quat, init_qpos=init_qpos
        )
        q = np.asarray(result[0]).reshape(-1)
        return q[self.indices]

    def control_motion_qpos(self, qpos):
        self.robot.control_joint_positions(np.asarray(qpos)[:7], self.indices[:7])

    def open_gripper(self):
        self.robot.control_joint_positions([0.04, 0.04], self.indices[7:])

    def close_gripper(self):
        self.robot.control_joint_positions([0, 0], self.indices[7:])

    def apply_grasp_force(self):
        # Position control is supported by all three backends.
        self.close_gripper()

    def step(self, milliseconds):
        for _ in range(round(milliseconds / 2)):
            self.sim.step()

    def close(self):
        self.sim.stop_sync()
        self.sim.close_scene()
