import torch
import numpy as np
import genesis as gs
from genesis.utils.geom import (
    xyz_to_quat,
    axis_angle_to_quat,
    transform_quat_by_quat,
)
from scipy.spatial.transform import Rotation as R

"""
# Camera parameters
LIBERO uses the arena robot simulation library and MUJOCO for physics.
https://robosuite.ai/docs/modeling/arena.html
LIBERO parameters (e.g. camera) are set per env under:
LIBERO/libero/libero/envs/problems/
Here we use params from libero_coffee_table_manipulation.py.

# Robot
Robot position is computed dynamically (LIBERO/libero/libero/envs/bddl_base_domain.py 305)
based on table position.

Robot initial state (LIBERO/libero/libero/envs/robots):
np.array([0, -1.61037389e-01, 0.00, -2.44459747e00, 0.00, 2.22675220e00, np.pi / 4])

# Scene layout
Scene layout is in BDDL; the resulting layout is stored as MJCF
(LIBERO/libero/libero/envs/bddl_base_domain.py 387).

# Action handling
Action handling follows LeRobot: scale + shift
(lerobot/src/lerobot/scripts/lerobot_eval.py rollout function).
"""


class ENV:
    def __init__(
            self,
            show_viewer: bool = False,
            image_resolution: tuple = (224, 224),
            dt: float = 0.01,
    ):
        """
        Initialize Pi0.5 inference environment.

        Parameters
        ----------
        show_viewer : bool
            Whether to show the viewer window.
        image_resolution : tuple
            Camera image resolution (width, height).
        dt : float
            Simulation timestep.
        """
        # Initialize Genesis
        gs.init(backend=gs.gpu)

        self.image_resolution = image_resolution
        self.dt = dt
        self.device = gs.device

        # Create scene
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
            ),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(2.0, 0.0, 2.5),
                camera_lookat=(0.0, 0.0, 0.5),
                camera_fov=40,
                max_FPS=60,
            ),
            show_viewer=show_viewer,
        )

        # Add ground plane
        self.scene.add_entity(
            gs.morphs.Plane(),
        )

        # Add Franka arm
        self.franka = self.scene.add_entity(
            gs.morphs.MJCF(
                file="xml/franka_emika_panda/panda.xml",
                pos=(0.0, 0.0, 0.0),
            ),
        )

        self.box = self.scene.add_entity(
            gs.morphs.Box(size=(0.05, 0.05, 0.05), pos=(0.5, 0.0, 0.05)),
            gs.materials.Rigid(),
            gs.surfaces.Metal()
        )

        # self.test_ball = self.scene.add_entity(
        #     gs.morphs.Sphere(radius=0.02),
        #     # gs.materials.Rigid(
        #     #     gravity_compensation=1.0,
        #     # )
        # )

        # 1. Params from LIBERO source (MuJoCo quat order is typically [w, x, y, z])
        libero_pos = np.array([1.5, 0.0, 0.9])
        libero_quat = [0.56, 0.43, 0.43, 0.56]

        # 2. Convert to rotation (Scipy uses [x, y, z, w])
        r = R.from_quat([libero_quat[1], libero_quat[2], libero_quat[3], libero_quat[0]])

        # 3. Camera forward vector (MuJoCo camera looks along local -Z)
        forward_vector = r.apply([0, 0, -1])

        # 4. Lookat point (extend along view direction; distance does not affect angle)
        lookat_point = libero_pos + forward_vector * 1.0

        # Add two cameras
        # 1. Top-down camera
        self.top_camera = self.scene.add_camera(
            res=image_resolution,
            pos=libero_pos,
            lookat=lookat_point,
            up=(0.0, 0.0, 1.0),
            fov=45,
            GUI=show_viewer,
        )

        # 2. Arm-mounted camera (temporary pose; attached after build)
        self.arm_camera = self.scene.add_camera(
            res=image_resolution,
            pos=(0.0, 0.0, 0.0),  # Temporary; overwritten by attach
            lookat=(0.0, 0.0, 0.0),
            # up=(0.0, 0.0, 1.0),
            fov=75,
            GUI=show_viewer,
        )

        self.main_camera = self.scene.add_camera(
            pos=(2.0, 0.0, 2.5),
            lookat=(0.0, 0.0, 0.5),
            fov=40,
        )
        # Build scene
        self.scene.build(
            n_envs=1,
            compile_kernels=True
        )

        # Get end-effector link (for attaching camera)
        self.ee_link = self.franka.get_link("hand")

        # 1. Relative position (x, y, z): 0.05 m forward (link frame z forward)
        position = [0.05, 0.0, 0.05]
        # 2. Relative rotation (degrees -> radians handled by scipy)
        r_y = R.from_euler('y', 180, degrees=True)
        r_z = R.from_euler('z', 90, degrees=True)
        r_combined = r_y * r_z
        quat = r_combined.as_quat()  # (x, y, z, w)
        # 3. Build 4x4 transform
        offset_T = np.eye(4)

        offset_T[:3, :3] = r_combined.as_matrix()
        offset_T[:3, 3] = position
        # Attach camera to end-effector
        # print(offset_T)
        self.arm_camera.attach(self.ee_link, offset_T)
        self.arm_camera.move_to_attach()

        # Set PD control params (must be called after build)
        self._setup_control()

        # Joint indices: first 7 DOFs (arm, excluding gripper)
        self.arm_dof_idx = torch.arange(7, device=self.device)

        self.E_current_ee_pos = torch.zeros(3, device=self.device)
        self.E_current_ee_quat = torch.zeros(4, device=self.device)

    def _setup_control(self):
        """Set Franka PD control parameters."""
        # Control gains (official Franka params)
        self.franka.set_dofs_kp(
            torch.tensor([4500, 4500, 3500, 3500, 2000, 2000, 2000, 100, 100], device=self.device),
        )
        self.franka.set_dofs_kv(
            torch.tensor([450, 450, 350, 350, 200, 200, 200, 10, 10], device=self.device),
        )
        self.franka.set_dofs_force_range(
            torch.tensor([-87, -87, -87, -87, -12, -12, -12, -100, -100], device=self.device),
            torch.tensor([87, 87, 87, 87, 12, 12, 12, 100, 100], device=self.device),
        )

    def reset(self, dataset_state=None):
        """
        Reset environment to initial state.

        Returns
        -------
        obs : dict
            Observation dict with images and robot state.
        """
        if dataset_state is None:
            # Reset arm to default pose
            # default_qpos = torch.tensor(
            #     [[0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785, 0.04, 0.04]],
            #     device=self.device,
            #     # dtype=gs.tc_float,
            # )

            default_qpos = torch.tensor(
                [[0, -1.61037389e-01, 0.00, -2.44459747e00, 0.00, 2.22675220e00, np.pi / 4, 0.04, 0.04]],
                device=self.device,
                # dtype=gs.tc_float,
            )

            self.franka.set_qpos(default_qpos)
        else:
            if isinstance(dataset_state, torch.Tensor):
                dataset_state = dataset_state.cpu().numpy()
            # 1. Extract pose
            target_pos = dataset_state[0:3]  # x, y, z
            target_quat_xyzw = dataset_state[3:7]  # x, y, z, w
            gripper_val = dataset_state[7]  # gripper state

            # 2. Quat order: Scipy/Libero [xyzw] -> Genesis [wxyz]
            target_quat_wxyz = np.array(
                [target_quat_xyzw[3], target_quat_xyzw[0], target_quat_xyzw[1], target_quat_xyzw[2]])

            # 3. Solve IK (use current pose as seed)
            target_pos = target_pos[np.newaxis, :]
            target_quat_wxyz = target_quat_wxyz[np.newaxis, :]
            target_qpos_ik = self.franka.inverse_kinematics(
                link=self.ee_link,
                pos=target_pos,
                quat=target_quat_wxyz,
                dofs_idx_local=self.arm_dof_idx,
            )
            # 4. Force reset physics state
            full_qpos = torch.zeros((1, 9), device=self.device)
            full_qpos[:, :7] = target_qpos_ik[:, :7]

            # Gripper: Libero 0 = open, 1 = close -> g_pos = 0.04 * (1 - gripper_val)
            g_pos_val = 0.04 * (1.0 - float(gripper_val))

            full_qpos[:, 7:9] = g_pos_val

            self.franka.set_qpos(full_qpos)

        # Run a few steps for arm to settle
        for _ in range(10):
            self.scene.step()

        self.E_current_ee_pos = self.ee_link.get_pos().to(device=self.device)
        self.E_current_ee_quat = self.ee_link.get_quat().to(device=self.device)

        # Get initial observation
        obs = self.get_observations()
        return obs

    def step(self, action: torch.Tensor):
        """
        Run one simulation step (LIBERO dataset format).

        Parameters
        ----------
        action : torch.Tensor
            7-dim end-effector delta control:
            - action[0:3]: position delta (delta_x, delta_y, delta_z)
            - action[3:6]: orientation delta (delta_roll, delta_pitch, delta_yaw) in radians
            - action[6]: gripper (optional)

        Returns
        -------
        obs : dict
            Observation dict with images and robot state.
        """
        # Ensure action is torch.Tensor
        if not isinstance(action, torch.Tensor):
            action = torch.tensor(action, device=self.device, dtype=gs.tc_float)

        # Add batch dim if 1D
        if action.dim() == 1:
            action = action.unsqueeze(0)

        action = action.to(device=self.device, dtype=gs.tc_float)

        current_ee_pos = self.ee_link.get_pos()  # (1, 3)
        current_ee_quat = self.ee_link.get_quat()  # (1, 4)

        current_ee_pos = current_ee_pos.to(device=self.device, dtype=gs.tc_float)
        current_ee_quat = current_ee_quat.to(device=self.device, dtype=gs.tc_float)

        delta_position = action[:, :3].to(device=self.device, dtype=gs.tc_float)
        delta_axis_angle = action[:, 3:6].to(device=self.device, dtype=gs.tc_float)  # axis-angle (LIBERO)

        target_position = self.E_current_ee_pos + delta_position

        # Target orientation: current + delta (convert axis-angle to quat and compose)
        angle = torch.norm(delta_axis_angle, dim=1, keepdim=True)
        axis = delta_axis_angle / (angle + 1e-6)
        quat_rel = axis_angle_to_quat(angle, axis)
        target_orientation = transform_quat_by_quat(quat_rel, self.E_current_ee_quat)

        # Normalize quat to avoid numerical drift and IK failure
        target_orientation = target_orientation / torch.norm(target_orientation, dim=-1, keepdim=True)

        target_position = target_position.view(-1, 3)
        target_orientation = target_orientation.view(-1, 4)

        self.E_current_ee_pos = target_position
        self.E_current_ee_quat = target_orientation

        target_qpos_ik = self.franka.inverse_kinematics(
            link=self.ee_link,
            pos=target_position,
            quat=target_orientation,
            dofs_idx_local=self.arm_dof_idx,
            init_qpos=self.franka.get_qpos(),  # Explicit init for IK
        )

        # inverse_kinematics may return (7,), (1,7), (9,) or (1,9); normalize shape
        if target_qpos_ik.dim() == 1:
            target_qpos_ik = target_qpos_ik.unsqueeze(0)

        if target_qpos_ik.shape[1] >= 7:
            target_qpos_arm = target_qpos_ik[:, :7]
        else:
            target_qpos_arm = target_qpos_ik

        if action.shape[1] >= 7:
            # LeRobot/LIBERO: -1 = open, 1 = close
            gripper_raw_action = action[:, 6].clamp(-1.0, 1.0)
            # Map [-1, 1] -> [0, 0.04] (Franka gripper half-width)
            gripper_pos = 0.02 * (1.0 - gripper_raw_action)

            current_qpos = self.franka.get_qpos()  # (1, 9)
            target_qpos_full = current_qpos.clone()
            target_qpos_full[:, :7] = target_qpos_arm
            target_qpos_full[:, 7:9] = gripper_pos.unsqueeze(-1).repeat(1, 2)  # both fingers

            # Control all joints (including gripper)
            # print(target_qpos_full)
            # print(self.E_current_ee_pos)
            # print(self.E_current_ee_quat)

            self.franka.control_dofs_position(
                position=target_qpos_full,
            )
        else:
            # Arm only (first 7 joints)
            self.franka.control_dofs_position(
                position=target_qpos_arm,
                dofs_idx_local=self.arm_dof_idx,
            )

        # Step simulation (multiple substeps to match control rate)
        for _ in range(50):
            self.scene.step()
            self.arm_camera.move_to_attach()
            self.arm_camera.render()
            self.top_camera.render()
            self.main_camera.render()



        obs = self.get_observations()
        return obs

    def get_observations(self):
        """
        Get current observation (images from both cameras and robot state).

        Returns
        -------
        obs : dict
            Keys: 'images' (dict with 'arm', 'top' RGB), 'robot_state' (eef, gripper, joints).
        """
        arm_rgb, _, _, _ = self.arm_camera.render(rgb=True, depth=False, segmentation=False, normal=False)
        top_rgb, _, _, _ = self.top_camera.render(rgb=True, depth=False, segmentation=False, normal=False)

        # Convert image: (H, W, C) -> (C, H, W), normalize to [0, 1]
        def process_image(rgb):
            if isinstance(rgb, np.ndarray):
                rgb = torch.from_numpy(rgb.copy()).to(device=self.device)

            if rgb.ndim == 4:
                rgb = rgb[0]
            elif rgb.ndim == 3:
                pass
            else:
                raise ValueError(f"Unexpected image shape: {rgb.shape}")

            if rgb.shape[-1] == 3:
                rgb = rgb.permute(2, 0, 1)
            else:
                raise ValueError(f"Unexpected number of channels: {rgb.shape[-1]}")

            rgb = torch.clamp(rgb.float(), 0.0, 255.0) / 255.0
            return rgb

        images = {
            'arm': process_image(arm_rgb),
            'top': process_image(top_rgb)
        }

        state = {
            "eef": {},
            "gripper": {},
            "joints": {},
        }
        qpos = self.franka.get_qpos().cpu().numpy()  # (1, 9)
        qvel = self.franka.get_vel().cpu().numpy()  # (1, 9)

        ee_pos = self.ee_link.get_pos().cpu().numpy()  # (1, 3)
        ee_quat_gs = self.ee_link.get_quat().cpu().numpy()[0]  # 1D: [w, x, y, z]
        ee_quat_scipy = np.array([ee_quat_gs[1], ee_quat_gs[2], ee_quat_gs[3], ee_quat_gs[0]])  # [x,y,z,w]
        ee_quat_scipy = ee_quat_scipy[np.newaxis, :]
        ee_r = R.from_quat(ee_quat_scipy)
        ee_mat = ee_r.as_matrix().astype(np.float32)
        ee_mat = ee_mat[np.newaxis, :, :]
        state['eef'] = {
            'pos': ee_pos,
            'quat': ee_quat_scipy,
            'mat': ee_mat,
        }

        gripper_qpos = qpos[:, 7:9]  # (1, 2)
        gripper_qvel = qvel[:, 7:9]  # (1, 2)
        state['gripper'] = {
            'qpos': gripper_qpos,
            'qvel': gripper_qvel,
        }

        joint_qpos = qpos[:, :7]  # (1, 7)
        joint_qvel = qvel[:, :7]  # (1, 7)
        state['joints'] = {
            'pos': joint_qpos,
            'vel': joint_qvel,
        }

        obs = {
            'images': images,
            'robot_state': state
        }

        return obs


if __name__ == '__main__':
    import matplotlib.pyplot as plt

    env = ENV(show_viewer=True)

    # Reset environment
    # env.reset(torch.Tensor([-0.0654, -0.1804, -0.2278, 0.4896, 0.2450, 0.1095, 0.8376, -0.8248]))
    env.reset()

    # Target actions (7-dim end-effector delta control)
    # Format: [delta_x, delta_y, delta_z, delta_roll, delta_pitch, delta_yaw, gripper]
    target_action_1 = torch.tensor([0.01, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], device=env.device)  # 1cm forward, gripper open
    target_action_2 = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.05, 1.0], device=env.device)
    target_action_3 = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, -0.05, 1.0], device=env.device)

    targets = [target_action_1, target_action_2, target_action_3]
    target_names = ['Pos1: forward/up', 'Pos2: rotate right', 'Pos3: rotate left']

    for target_idx, (target_action, target_name) in enumerate(zip(targets, target_names)):
        print(f"\nExecuting {target_name}...")

        num_steps = 25
        zero_action = torch.zeros(7, device=env.device)

        for step in range(num_steps):
            alpha = (step + 1) / num_steps
            action = zero_action * (1 - alpha) + target_action * alpha

            obs = env.step(action)
            if step % 5 == 0 or step == num_steps - 1:
                print(f"  Step {step + 1}/{num_steps}")

                fig, axes = plt.subplots(1, 2, figsize=(10, 5))
                fig.suptitle(f'{target_name} - Step {step + 1}/{num_steps}', fontsize=14)

                for idx, (cam_name, cam_image) in enumerate(obs['images'].items()):
                    img_display = cam_image.permute(1, 2, 0).cpu().numpy()
                    img_display = np.clip(img_display, 0, 1)

                    axes[idx].imshow(img_display)
                    axes[idx].set_title(f'{cam_name} camera')
                    axes[idx].axis('off')

                plt.tight_layout()
                plt.show(block=False)
                plt.pause(0.1)

        print(f"Reached {target_name}, holding...")
        for _ in range(10):
            obs = env.step(zero_action)

        print(f"Done {target_name}\n")

    print("All actions completed!")
