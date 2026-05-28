import os

import genesis as gs
import numpy as np
import torch
from genesis.utils.geom import (
    axis_angle_to_quat,
    transform_quat_by_quat,
    xyz_to_quat,
)
from mpmath import euler
from scipy.spatial.transform import Rotation as R

"""
Parameters aligned with the "put the white mug on the left plate and put the yellow and white mug on the right plate" task.

# Camera: LIBERO uses arena/robosuite (MuJoCo). Camera params per env in
# LIBERO/libero/libero/envs/problems/ (e.g. libero_living_room_tabletop_manipulation.py).
# Hand camera: robosuite panda docs.

# Robot: pose is computed dynamically (bddl_base_domain.py). Initial joint state from
# LIBERO/libero/libero/envs/robots: [0, -0.161, 0, -2.44, 0, 2.23, pi/4] (+ gripper).

# Scene: BDDL defines layout; MJCF is generated. This module places table, mugs, plates
# per BDDL and adjusts room lighting in XML.

# Actions: Lerobot uses scale + shift (lerobot_eval.py rollout). LIBERO uses robosuite
# OSC_POSE for delta control. control_freq=20 Hz, sim_freq=500 Hz -> 25 substeps per step.

# Obs: LeRobot flips images; pos/quat are flipped in Y to match LIBERO convention.
"""


def get_libero_mjcf_path_for_visual(xml_path: str) -> str:
    """
    Return MJCF path for loading. For LIBERO assets, write a copy with collision geom
    group changed to 3 so collision geometry is hidden visually while keeping collision
    volume. Copy is written next to the original with _no_collision_vis in the name.
    """
    if not os.path.isfile(xml_path):
        return xml_path
    dirname = os.path.dirname(xml_path)
    basename = os.path.basename(xml_path)
    name, ext = os.path.splitext(basename)
    patched_path = os.path.join(dirname, f"{name}_no_collision_vis{ext}")
    if os.path.isfile(patched_path):
        return patched_path
    with open(xml_path, "r", encoding="utf-8") as f:
        content = f.read()
    # Change collision geom group="0" to group="3" so Genesis does not show collision as visual
    patched = content.replace('group="0"', 'group="3"')
    with open(patched_path, "w", encoding="utf-8") as f:
        f.write(patched)
    return patched_path


class ENV:
    def __init__(
        self,
        show_viewer: bool = False,
        image_resolution: tuple = (224, 224),
        dt: float = 0.002,
        LIBERO_ASSET_ROOT="",
    ):
        """
        Initialize Pi0.5 inference environment.

        Parameters
        ----------
        show_viewer : bool
            Whether to show the viewer window.
        image_resolution : tuple
            Camera resolution (width, height).
        dt : float
            Simulation timestep.
        """
        gs.init(backend=gs.gpu)

        self.image_resolution = image_resolution
        self.dt = dt
        self.device = gs.device

        self.LIBERO_ASSET_ROOT = LIBERO_ASSET_ROOT
        self.z_shift = 0.1
        self.table_z = 0.44 + self.z_shift

        # Create scene
        vis_options = gs.options.VisOptions(
            visualize_sph_boundary=True,
            visualize_mpm_boundary=True,
            rendered_envs_idx=[0],
            lights=[
                {
                    "type": "point",
                    "pos": (1.0, -1.0, 4.0),
                    "color": (0.8, 0.8, 0.8),
                    "intensity": 50.0,
                },
                {
                    "type": "point",
                    "pos": (-3.0, 3.0, 4.0),
                    "color": (0.8, 0.8, 0.8),
                    "intensity": 50.0,
                },
            ],
            ambient_light=(0.15, 0.15, 0.15),
        )
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(
                dt=self.dt,
                substeps=2,
            ),
            rigid_options=gs.options.RigidOptions(
                dt=self.dt,
                constraint_solver=gs.constraint_solver.Newton,
                enable_collision=True,
                enable_joint_limit=True,
                use_gjk_collision=True,
            ),
            vis_options=vis_options,
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(2.0, 0.0, 2.5),
                camera_lookat=(0.0, 0.0, 0.5),
                camera_fov=40,
                max_FPS=60,
            ),
            show_viewer=show_viewer,
            profiling_options=gs.options.ProfilingOptions(show_FPS=False),
        )

        # Add ground
        self.scene.add_entity(
            gs.morphs.Plane(),
        )

        # Add Franka arm
        self.franka = self.scene.add_entity(
            gs.morphs.MJCF(
                file="xml/franka_emika_panda/panda.xml",
                pos=(-0.32, 0.0, self.table_z),
            ),
        )

        self._setup_environment(
            libero_asset_root=self.LIBERO_ASSET_ROOT,
            table_z=self.table_z,
            z_shift=self.z_shift,
        )

        # 1. LIBERO camera params (MuJoCo quat order [w, x, y, z])
        libero_pos = np.array([0.6065773716836134, 0.0, 0.96 + self.z_shift])
        libero_quat = [
            0.6182166934013367,
            0.3432307541370392,
            0.3432314395904541,
            0.6182177066802979,
        ]

        # 2. To scipy rotation [x, y, z, w]
        r = R.from_quat(
            [libero_quat[1], libero_quat[2], libero_quat[3], libero_quat[0]]
        )

        # 3. Camera forward vector (MuJoCo camera looks along -Z)
        forward_vector = r.apply([0, 0, -1])
        lookat_point = libero_pos + forward_vector * 1.0

        # Top-view camera
        self.top_camera = self.scene.add_camera(
            res=image_resolution,
            pos=libero_pos,
            lookat=lookat_point,
            up=(0.0, 0.0, 1.0),
            fov=45,
            GUI=show_viewer,
        )

        # Arm-mounted camera (placeholder pos; attach after build)
        self.arm_camera = self.scene.add_camera(
            res=image_resolution,
            pos=(0.0, 0.0, 0.0),
            lookat=(0.0, 0.0, 0.0),
            fov=75,
            GUI=show_viewer,
        )

        self.main_camera = self.scene.add_camera(
            pos=(2.0, 0.0, 2.5),
            lookat=(0.0, 0.0, 0.5),
            fov=60,
        )
        self.scene.build(n_envs=1, compile_kernels=True)

        self.ee_link = self.franka.get_link("hand")

        # Relative pose for arm camera: 0.05 m forward, then rotate for view
        position = [0.05, 0.0, 0.00]
        r_y = R.from_euler("y", 180, degrees=True)
        r_z = R.from_euler("z", 90, degrees=True)
        r_combined = r_y * r_z
        offset_T = np.eye(4)
        offset_T[:3, :3] = r_combined.as_matrix()
        offset_T[:3, 3] = position
        self.arm_camera.attach(self.ee_link, offset_T)
        self.arm_camera.move_to_attach()

        # PD control (must be called after build)
        self._setup_control()

        self.arm_dof_idx = torch.arange(
            7, device=self.device
        )  # first 7 joints (no gripper)

        self.E_current_ee_pos = torch.zeros(3, device=self.device)
        self.E_current_ee_quat = torch.zeros(4, device=self.device)

    def _setup_environment(
        self,
        libero_asset_root,
        table_z,
        z_shift=0.1,
    ):
        # Plates (plate_left_region, plate_right_region)
        plate_1 = self.scene.add_entity(
            gs.morphs.MJCF(
                file=get_libero_mjcf_path_for_visual(
                    f"{libero_asset_root}/plate/plate.xml"
                ),
                pos=(0.1, -0.25, table_z),
            ),
        )
        plate_2 = self.scene.add_entity(
            gs.morphs.MJCF(
                file=get_libero_mjcf_path_for_visual(
                    f"{libero_asset_root}/plate/plate.xml"
                ),
                pos=(0.1, 0.25, table_z),
            ),
        )

        # Mugs (init regions from BDDL)
        porcelain_mug_1 = self.scene.add_entity(
            gs.morphs.MJCF(
                file=get_libero_mjcf_path_for_visual(
                    f"{libero_asset_root}/porcelain_mug/porcelain_mug.xml"
                ),
                pos=(0.1, 0.1, table_z),
                euler=(0, 0, 90),
            ),
        )
        red_coffee_mug_1 = self.scene.add_entity(
            gs.morphs.MJCF(
                file=get_libero_mjcf_path_for_visual(
                    f"{libero_asset_root}/red_coffee_mug/red_coffee_mug.xml"
                ),
                pos=(-0.1, 0.0, table_z),
            ),
        )
        white_yellow_mug_1 = self.scene.add_entity(
            gs.morphs.MJCF(
                file=get_libero_mjcf_path_for_visual(
                    f"{libero_asset_root}/white_yellow_mug/white_yellow_mug.xml"
                ),
                pos=(0.05, -0.125, table_z),
                euler=(0, 0, 90),
            ),
        )

        living_room_table = self.scene.add_entity(
            gs.morphs.MJCF(
                file=get_libero_mjcf_path_for_visual(
                    f"{libero_asset_root}/living_room/living_room_table/living_room_table.xml"
                ),
                pos=(0.0, 0.0, z_shift),
                euler=(0, 0, -90),
            ),
        )

        living_room = self.scene.add_entity(
            gs.morphs.MJCF(
                file=get_libero_mjcf_path_for_visual(
                    f"{libero_asset_root}/living_room/living_room/living_room.xml"
                ),
                pos=(-1.7, 0.0, z_shift),
            ),
        )

        wall_rear = self.scene.add_entity(
            gs.morphs.MJCF(
                file=get_libero_mjcf_path_for_visual(
                    f"{libero_asset_root}/living_room/wall/wall_rear.xml"
                ),
                pos=(-2.0, 0.0, 1.5),
            ),
        )

    def _setup_control(self):
        """Set Franka PD control gains."""
        self.franka.set_dofs_kp(
            torch.tensor(
                [4500, 4500, 3500, 3500, 2000, 2000, 2000, 100, 100], device=self.device
            ),
        )
        self.franka.set_dofs_kv(
            torch.tensor(
                [450, 450, 350, 350, 200, 200, 200, 10, 10], device=self.device
            ),
        )
        self.franka.set_dofs_force_range(
            torch.tensor(
                [-87, -87, -87, -87, -12, -12, -12, -100, -100], device=self.device
            ),
            torch.tensor([87, 87, 87, 87, 12, 12, 12, 100, 100], device=self.device),
        )

    def reset(self, dataset_state=None):
        """
        Reset environment to initial state.

        Returns
        -------
        obs : dict
            Observation dict with images and robot_state.
        """
        if dataset_state is None:
            default_qpos = torch.tensor(
                [
                    [
                        0,
                        -1.61037389e-01,
                        0.00,
                        -2.44459747e00,
                        0.00,
                        2.22675220e00,
                        np.pi / 4,
                        0.04,
                        0.04,
                    ]
                ],
                device=self.device,
                # dtype=gs.tc_float,
            )

            self.franka.set_qpos(default_qpos)
        else:
            if isinstance(dataset_state, torch.Tensor):
                dataset_state = dataset_state.cpu().numpy()
            target_pos = dataset_state[0:3]
            target_quat_xyzw = dataset_state[3:7]
            gripper_val = dataset_state[7]

            # Scipy/Libero [xyzw] -> Genesis [wxyz]
            target_quat_wxyz = np.array(
                [
                    target_quat_xyzw[3],
                    target_quat_xyzw[0],
                    target_quat_xyzw[1],
                    target_quat_xyzw[2],
                ]
            )

            target_pos = target_pos[np.newaxis, :]
            target_quat_wxyz = target_quat_wxyz[np.newaxis, :]
            target_qpos_ik = self.franka.inverse_kinematics(
                link=self.ee_link,
                pos=target_pos,
                quat=target_quat_wxyz,
                dofs_idx_local=self.arm_dof_idx,
            )
            full_qpos = torch.zeros((1, 9), device=self.device)
            full_qpos[:, :7] = target_qpos_ik[:, :7]

            # Gripper: Libero 0 = open, 1 = close -> g_pos = 0.04 * (1 - gripper_val)
            g_pos_val = 0.04 * (1.0 - float(gripper_val))
            full_qpos[:, 7:9] = g_pos_val

            self.franka.set_qpos(full_qpos)

        for _ in range(10):
            self.scene.step()

        self.E_current_ee_pos = self.ee_link.get_pos().to(device=self.device)
        self.E_current_ee_quat = self.ee_link.get_quat().to(device=self.device)

        obs = self.get_observations()
        return obs

    def step(self, action: torch.Tensor):
        """
        Run one simulation step (LIBERO dataset format).

        Parameters
        ----------
        action : torch.Tensor
            7D end-effector delta control:
            action[0:3]: position delta (delta_x, delta_y, delta_z)
            action[3:6]: orientation delta in radians (delta_roll, delta_pitch, delta_yaw)
            action[6]: gripper (optional)

        Returns
        -------
        obs : dict
            Observation with images and robot_state.
        """
        if not isinstance(action, torch.Tensor):
            action = torch.tensor(action, device=self.device, dtype=gs.tc_float)

        if action.dim() == 1:
            action = action.unsqueeze(0)

        action = action.to(device=self.device, dtype=gs.tc_float)

        current_ee_pos = self.ee_link.get_pos()
        current_ee_quat = self.ee_link.get_quat()
        current_ee_pos = current_ee_pos.to(device=self.device, dtype=gs.tc_float)
        current_ee_quat = current_ee_quat.to(device=self.device, dtype=gs.tc_float)

        delta_position = action[:, :3].to(device=self.device, dtype=gs.tc_float)
        delta_axis_angle = action[:, 3:6].to(device=self.device, dtype=gs.tc_float)
        # MuJoCo Y axis flip for LIBERO convention
        delta_axis_angle[:, 1] = -delta_axis_angle[:, 1]
        delta_position[:, 1] = -delta_position[:, 1]
        target_position = self.E_current_ee_pos + delta_position

        angle = torch.norm(delta_axis_angle, dim=1, keepdim=True)
        axis = delta_axis_angle / (angle + 1e-6)
        quat_rel = axis_angle_to_quat(angle, axis)
        target_orientation = transform_quat_by_quat(quat_rel, self.E_current_ee_quat)
        target_orientation = target_orientation / torch.norm(
            target_orientation, dim=-1, keepdim=True
        )

        target_position = target_position.view(-1, 3)
        target_orientation = target_orientation.view(-1, 4)

        self.E_current_ee_pos = target_position
        self.E_current_ee_quat = target_orientation

        target_qpos_ik = self.franka.inverse_kinematics(
            link=self.ee_link,
            pos=target_position,
            quat=target_orientation,
            dofs_idx_local=self.arm_dof_idx,
            init_qpos=self.franka.get_qpos(),
        )

        if target_qpos_ik.dim() == 1:
            target_qpos_ik = target_qpos_ik.unsqueeze(0)

        if target_qpos_ik.shape[1] >= 7:
            target_qpos_arm = target_qpos_ik[:, :7]
        else:
            target_qpos_arm = target_qpos_ik

        if action.shape[1] >= 7:
            # LeRobot/LIBERO: -1 = open, 1 = close -> map to [0, 0.04] per finger
            gripper_raw_action = action[:, 6].clamp(-1.0, 1.0)
            gripper_pos = 0.02 * (1.0 - torch.sign(gripper_raw_action))

            current_qpos = self.franka.get_qpos()
            target_qpos_full = current_qpos.clone()
            target_qpos_full[:, :7] = target_qpos_arm
            target_qpos_full[:, 7:9] = gripper_pos.unsqueeze(-1).repeat(1, 2)

            self.franka.control_dofs_position(
                position=target_qpos_full,
            )
        else:
            self.franka.control_dofs_position(
                position=target_qpos_arm,
                dofs_idx_local=self.arm_dof_idx,
            )

        for _ in range(25):
            self.scene.step()
            self.arm_camera.move_to_attach()

        obs = self.get_observations()
        return obs

    def get_observations(self):
        """
        Get current observation (arm/top camera images and robot state).

        Returns
        -------
        obs : dict
            'images': dict with 'arm', 'top' RGB (C,H,W) in [0,1]
            'robot_state': eef (pos, quat, mat), gripper (qpos, qvel), joints (pos, vel)
        """
        arm_rgb, _, _, _ = self.arm_camera.render(
            rgb=True, depth=False, segmentation=False, normal=False
        )
        top_rgb, _, _, _ = self.top_camera.render(
            rgb=True, depth=False, segmentation=False, normal=False
        )
        self.main_camera.render()

        def process_image(rgb):
            if isinstance(rgb, np.ndarray):
                rgb = torch.from_numpy(rgb.copy()).to(device=self.device)
            if rgb.ndim == 4:
                rgb = rgb[0]
            elif rgb.ndim != 3:
                raise ValueError(f"Unexpected image shape: {rgb.shape}")
            if rgb.shape[-1] == 3:
                rgb = rgb.permute(2, 0, 1)
            else:
                raise ValueError(f"Unexpected channels: {rgb.shape[-1]}")
            rgb = torch.clamp(rgb.float(), 0.0, 255.0) / 255.0
            return rgb

        images = {"arm": process_image(arm_rgb), "top": process_image(top_rgb)}

        state = {
            "eef": {},
            "gripper": {},
            "joints": {},
        }
        qpos = self.franka.get_qpos().cpu().numpy()
        qvel = self.franka.get_vel().cpu().numpy()

        # Genesis -> LIBERO: flip Y in pos and quat (w,x,y,z)->(w,x,-y,-z)
        ee_pos = self.ee_link.get_pos().cpu().numpy().copy()
        ee_pos[..., 1] = -ee_pos[..., 1]
        ee_quat_gs = self.ee_link.get_quat().cpu().numpy()[0]
        ee_quat_gs = np.array(
            [ee_quat_gs[0], ee_quat_gs[1], -ee_quat_gs[2], -ee_quat_gs[3]]
        )
        ee_quat_scipy = np.array(
            [ee_quat_gs[1], ee_quat_gs[2], ee_quat_gs[3], ee_quat_gs[0]]
        )
        ee_quat_scipy = ee_quat_scipy[np.newaxis, :]
        ee_r = R.from_quat(ee_quat_scipy)
        ee_mat = ee_r.as_matrix().astype(np.float32)
        ee_mat = ee_mat[np.newaxis, :, :]
        state["eef"] = {
            "pos": ee_pos,
            "quat": ee_quat_scipy,
            "mat": ee_mat,
        }

        gripper_qpos = qpos[:, 7:9]
        gripper_qvel = qvel[:, 7:9]
        state["gripper"] = {
            "qpos": gripper_qpos,
            "qvel": gripper_qvel,
        }

        joint_qpos = qpos[:, :7]
        joint_qvel = qvel[:, :7]
        state["joints"] = {
            "pos": joint_qpos,
            "vel": joint_qvel,
        }

        obs = {"images": images, "robot_state": state}

        return obs


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    env = ENV(
        show_viewer=True,
        LIBERO_ASSET_ROOT="/Users/shiinarikka/PycharmProjects/TestGenesis/test/Resource/libero_inference_asset",
    )

    env.reset()

    env.main_camera.start_recording()

    # 7D: [delta_x, delta_y, delta_z, delta_roll, delta_pitch, delta_yaw, gripper]
    target_action_0 = torch.tensor(
        [0.00, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], device=env.device
    )
    target_action_1 = torch.tensor(
        [0.01, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], device=env.device
    )
    target_action_2 = torch.tensor(
        [-0.01, 0.0, 0.0, 0.0, 0.0, 0.00, -1.0], device=env.device
    )
    target_action_3 = torch.tensor(
        [0.0, 0.0, 0.0, 0.0, -5, 0.0, 1.0], device=env.device
    )

    targets = [target_action_0, target_action_1, target_action_2, target_action_3]
    target_names = ["pos0: hold", "pos1: forward", "pos2: backward", "pos3: rotate"]

    try:
        for target_action, target_name in zip(targets, target_names):
            print(f"\nExecuting {target_name}...")
            num_steps = 20
            zero_action = torch.zeros(7, device=env.device)

            for step in range(num_steps):
                action = target_action
                obs = env.step(action)
                if step % 5 == 0 or step == num_steps - 1:
                    print(f"  step {step + 1}/{num_steps}")
                    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
                    fig.suptitle(
                        f"{target_name} - step {step + 1}/{num_steps}", fontsize=14
                    )
                    for idx, (cam_name, cam_image) in enumerate(obs["images"].items()):
                        img_display = cam_image.permute(1, 2, 0).cpu().numpy()
                        img_display = np.clip(img_display, 0, 1)
                        axes[idx].imshow(img_display)
                        axes[idx].set_title(f"{cam_name} camera")
                        axes[idx].axis("off")
                    plt.tight_layout()
                    plt.show(block=False)
                    plt.pause(0.1)

            for _ in range(10):
                obs = env.step(zero_action)
            print(f"Done {target_name}\n")
    except KeyboardInterrupt:
        pass

    env.main_camera.stop_recording(save_to_filename="./envtest_main.mp4", fps=50)
    print("All actions done.")
