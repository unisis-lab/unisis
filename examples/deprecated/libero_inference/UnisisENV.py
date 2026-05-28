import os

import numpy as np
import torch
from genesis.utils.geom import (
    axis_angle_to_quat,
    transform_quat_by_quat,
    xyz_to_quat,
)
from mpmath import euler
from scipy.spatial.transform import Rotation as R
from sympy.tensor.tensor import Tensor

from unisis import Unisis
from unisis.engine.config import (
    CameraConfig,
    Device,
    RigidOptionsConfig,
    SimOptionsConfig,
    load_default,
)
from unisis.utils import resolve_asset_path_preset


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


class DummyCamera:
    """Dummy camera for API compatibility with pi05ENV recording methods."""

    def start_recording(self):
        pass

    def stop_recording(self, save_to_filename=None, fps=20):
        if save_to_filename:
            print(
                f"[DummyCamera] Recording disabled for UnisisENV, not saving to {save_to_filename}"
            )


class UnisisENV:
    """
    Unisis-based environment compatible with pi05ENV API.
    Supports Unity synchronization when enable_unity_sync=True.
    """

    def __init__(
        self,
        show_viewer: bool = False,
        image_resolution: tuple = (224, 224),
        dt: float = 0.002,
        LIBERO_ASSET_ROOT="",
        enable_unity_sync: bool = True,
    ):
        """
        Initialize Unisis environment.

        Parameters
        ----------
        show_viewer : bool
            Whether to show the viewer window.
        image_resolution : tuple
            Camera resolution (width, height).
        dt : float
            Simulation timestep.
        LIBERO_ASSET_ROOT : str
            Path to LIBERO assets directory.
        enable_unity_sync : bool
            Whether to enable Unity bidirectional synchronization.
        """
        self.image_resolution = image_resolution
        self.dt = dt
        self.LIBERO_ASSET_ROOT = LIBERO_ASSET_ROOT
        self.z_shift = 0.1
        self.table_z = 0.44 + self.z_shift
        self.enable_unity_sync = enable_unity_sync

        # Load default Unisis config
        cfg = load_default()
        service = cfg["service"] if enable_unity_sync else None

        # Create Unisis instance
        self.sim = Unisis(
            backend="genesis",
            service=service,
            device=Device.GPU,  # Default to GPU; could add parameter
        )
        self.sim.initialize()
        if enable_unity_sync:
            self.sim.start_sync()

        # Add ground plane
        self.sim.add_entity({"type": "plane", "position": [0, 0, 0]})

        # Add Franka arm
        self.franka = self.sim.add_entity(
            {
                "type": "mjcf",
                "file": "xml/franka_emika_panda/panda.xml",
                "position": [-0.32, 0.0, self.table_z],
            }
        )

        # Add environment objects (table, plates, mugs, walls)
        self._setup_environment()

        # Camera configuration for scene
        # LIBERO camera params (MuJoCo quat order [w, x, y, z])
        libero_pos = np.array([0.6065773716836134, 0.0, 0.96 + self.z_shift])
        libero_quat = [
            0.6182166934013367,
            0.3432307541370392,
            0.3432314395904541,
            0.6182177066802979,
        ]
        # Convert to scipy rotation [x, y, z, w]
        r = R.from_quat(
            [libero_quat[1], libero_quat[2], libero_quat[3], libero_quat[0]]
        )
        # Camera forward vector (MuJoCo camera looks along -Z)
        forward_vector = r.apply([0, 0, -1])
        lookat_point = libero_pos + forward_vector * 1.0

        # Create scene with camera
        self.sim.create_scene(
            auto_build=False,
            camera=CameraConfig(
                camera_pos=(2.0, 0.0, 2.5),  # main viewer camera
                camera_lookat=(0.0, 0.0, 0.5),
                camera_fov=40,
                max_FPS=60,
            ),
            sim_options=SimOptionsConfig(dt=self.dt, gravity=(0.0, 0.0, -9.81)),
            rigid_options=RigidOptionsConfig(
                iterations=100,
                ls_iterations=100,
                noslip_iterations=5,
                constraint_timeconst=0.01,
                tolerance=1e-6,
            ),
            show_viewer=show_viewer,
            enable_unity_sync=enable_unity_sync,
        )

        # Add top-view camera (scene camera)
        self.top_camera_handle = self.sim.add_scene_camera(
            {
                "pos": libero_pos.tolist(),
                "lookat": lookat_point.tolist(),
                "up": (0.0, 0.0, 1.0),
                "res": image_resolution,
                "fov": 45,
                "output": ("rgb",),
            }
        )

        # Add arm-mounted camera (entity sensor)
        self.arm_camera_handle = self.sim.add_entity_sensor(
            self.franka,
            {
                "type": "camera",
                "link": "hand",
                "pos": (0.05, 0.0, 0.00),
                "lookat": (0.2, 0.0, 0.0),
                "res": image_resolution,
                "fov": 75,
                "near": 0.01,
                "output": ("rgb",),
            },
        )

        # Build scene
        self.sim.build_scene(sync_entity_pose=True)

        # Dummy cameras for API compatibility with pi05ENV recording methods
        self.main_camera = DummyCamera()
        self.top_camera = DummyCamera()
        self.arm_camera = DummyCamera()

        # Get end-effector link reference
        self.ee_link = self.franka.get_link("hand")
        if self.ee_link is None:
            raise RuntimeError("Failed to get Franka end-effector link 'hand'")

        # PD control gains (must be called after build)
        self._setup_control()

        # Arm DOF indices (first 7 joints, no gripper)
        self.arm_dof_idx = list(range(7))  # Unisis expects list of indices

        # Current end-effector pose tracking (for delta control)
        self.E_current_ee_pos = torch.zeros(3)
        self.E_current_ee_quat = torch.zeros(4)

        # Device for torch tensors (matching Genesis device)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _setup_environment(self):
        """Add LIBERO environment objects (table, plates, mugs, walls)."""
        # Plates
        plate_1 = self.sim.add_entity(
            {
                "type": "mjcf",
                "file": get_libero_mjcf_path_for_visual(
                    f"{self.LIBERO_ASSET_ROOT}/plate/plate.xml"
                ),
                "position": [0.1, -0.25, self.table_z],
            }
        )
        plate_2 = self.sim.add_entity(
            {
                "type": "mjcf",
                "file": get_libero_mjcf_path_for_visual(
                    f"{self.LIBERO_ASSET_ROOT}/plate/plate.xml"
                ),
                "position": [0.1, 0.25, self.table_z],
            }
        )

        # Mugs
        porcelain_mug_1 = self.sim.add_entity(
            {
                "type": "mjcf",
                "file": get_libero_mjcf_path_for_visual(
                    f"{self.LIBERO_ASSET_ROOT}/porcelain_mug/porcelain_mug.xml"
                ),
                "position": [0.1, 0.1, self.table_z],
                "euler": [0, 0, 90],
            }
        )
        red_coffee_mug_1 = self.sim.add_entity(
            {
                "type": "mjcf",
                "file": get_libero_mjcf_path_for_visual(
                    f"{self.LIBERO_ASSET_ROOT}/red_coffee_mug/red_coffee_mug.xml"
                ),
                "position": [-0.1, 0.0, self.table_z],
            }
        )
        white_yellow_mug_1 = self.sim.add_entity(
            {
                "type": "mjcf",
                "file": get_libero_mjcf_path_for_visual(
                    f"{self.LIBERO_ASSET_ROOT}/white_yellow_mug/white_yellow_mug.xml"
                ),
                "position": [0.05, -0.125, self.table_z],
                "euler": [0, 0, 90],
            }
        )

        # Living room table
        living_room_table = self.sim.add_entity(
            {
                "type": "mjcf",
                "file": get_libero_mjcf_path_for_visual(
                    f"{self.LIBERO_ASSET_ROOT}/living_room/living_room_table/living_room_table.xml"
                ),
                "position": [0.0, 0.0, self.z_shift],
                "euler": [0, 0, -90],
            }
        )

        # Living room
        living_room = self.sim.add_entity(
            {
                "type": "mjcf",
                "file": get_libero_mjcf_path_for_visual(
                    f"{self.LIBERO_ASSET_ROOT}/living_room/living_room/living_room.xml"
                ),
                "position": [-1.7, 0.0, self.z_shift],
            }
        )

        # Rear wall
        wall_rear = self.sim.add_entity(
            {
                "type": "mjcf",
                "file": get_libero_mjcf_path_for_visual(
                    f"{self.LIBERO_ASSET_ROOT}/living_room/wall/wall_rear.xml"
                ),
                "position": [-2.0, 0.0, 1.5],
            }
        )

    def _setup_control(self):
        """Set Franka PD control gains."""
        kp = [4500, 4500, 3500, 3500, 2000, 2000, 2000, 100, 100]
        kv = [450, 450, 350, 350, 200, 200, 200, 10, 10]
        self.franka.set_joint_gains(kp, kv)

        # Force range (optional)
        lower = [-87, -87, -87, -87, -12, -12, -12, -100, -100]
        upper = [87, 87, 87, 87, 12, 12, 12, 100, 100]
        self.franka.set_joint_force_range(lower, upper)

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
            )
            # Convert to numpy for Unisis
            default_qpos_np = default_qpos.cpu().numpy().flatten()
            self.franka.set_dofs_position(default_qpos_np)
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

            # Solve IK
            target_qpos_ik = self.franka.inverse_kinematics(
                target_pos=target_pos.tolist(),
                ee_link_name="hand",
                target_quat=target_quat_wxyz.tolist(),
                init_qpos=self.franka.get_dof_positions(),
            )
            # Handle return format (tuple or array)
            if isinstance(target_qpos_ik, tuple):
                target_qpos_ik = target_qpos_ik[0]
            target_qpos_ik = np.asarray(target_qpos_ik).flatten()

            # Build full qpos (arm + gripper)
            full_qpos = np.zeros(9)
            full_qpos[:7] = target_qpos_ik[:7]
            # Gripper: Libero 0 = open, 1 = close -> g_pos = 0.04 * (1 - gripper_val)
            g_pos_val = 0.04 * (1.0 - float(gripper_val))
            full_qpos[7:9] = g_pos_val

            self.franka.set_dofs_position(full_qpos)

        # Step simulation to settle
        for _ in range(10):
            self.sim.step()

        # Update current end-effector pose
        self._update_current_ee_pose()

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
            action = torch.tensor(action, device=self.device, dtype=torch.float32)

        if action.dim() == 1:
            action = action.unsqueeze(0)

        action = action.to(device=self.device, dtype=torch.float32)

        # Apply LIBERO Y axis flip
        delta_position = action[:, :3].clone()
        delta_axis_angle = action[:, 3:6].clone()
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

        # Convert to numpy for IK
        target_position_np = target_position.cpu().numpy()
        target_orientation_np = target_orientation.cpu().numpy()

        # Solve IK
        target_qpos_ik = self.franka.inverse_kinematics(
            target_pos=target_position_np[0].tolist(),
            ee_link_name="hand",
            target_quat=target_orientation_np[0].tolist(),
            init_qpos=self.franka.get_dof_positions().cpu().numpy().tolist(),
        )
        if isinstance(target_qpos_ik, tuple):
            target_qpos_ik = target_qpos_ik[0]
        target_qpos_ik = (
            target_qpos_ik.cpu().numpy()
            if isinstance(target_qpos_ik, torch.Tensor)
            else np.asarray(target_qpos_ik)
        ).flatten()

        if target_qpos_ik.shape[0] >= 7:
            target_qpos_arm = target_qpos_ik[:7]
        else:
            target_qpos_arm = target_qpos_ik

        # Gripper control
        if action.shape[1] >= 7:
            gripper_raw_action = action[:, 6].clamp(-1.0, 1.0)
            gripper_pos = 0.02 * (1.0 - torch.sign(gripper_raw_action))
            gripper_pos = float(gripper_pos.item())

            current_qpos_raw = self.franka.get_dof_positions()
            current_qpos = (
                current_qpos_raw.cpu().numpy()
                if isinstance(current_qpos_raw, torch.Tensor)
                else np.asarray(current_qpos_raw)
            ).flatten()
            target_qpos_full = current_qpos.copy()
            target_qpos_full[:7] = target_qpos_arm
            target_qpos_full[7:9] = gripper_pos
            self.franka.control_joint_positions(target_qpos_full, joint_indices=None)
        else:
            self.franka.control_joint_positions(
                target_qpos_arm, joint_indices=self.arm_dof_idx
            )

        # Execute 25 substeps (matching pi05ENV)
        for _ in range(25):
            self.sim.step()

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
        # Get camera images
        arm_output = self.sim.get_sensor_output(self.arm_camera_handle)
        top_output = self.sim.get_sensor_output(self.top_camera_handle)

        arm_rgb = arm_output["rgb"]  # (H, W, 3) uint8
        top_rgb = top_output["rgb"]  # (H, W, 3) uint8

        def process_image(rgb):
            # HWC -> CHW, float32, [0,1]
            rgb_tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float() / 255.0
            return rgb_tensor.to(self.device)

        images = {"arm": process_image(arm_rgb), "top": process_image(top_rgb)}

        # Get robot state (all numpy to match pi05ENV and avoid CPU/CUDA mix in obs)
        state = {
            "eef": {},
            "gripper": {},
            "joints": {},
        }

        # Get joint positions and velocities; ensure numpy and shape (1, 9) like pi05ENV
        qpos_raw = self.franka.get_dof_positions()
        qvel_raw = self.franka.get_dof_velocities()
        qpos = (
            qpos_raw.cpu().numpy()
            if isinstance(qpos_raw, torch.Tensor)
            else np.asarray(qpos_raw)
        ).reshape(1, -1)
        qvel = (
            qvel_raw.cpu().numpy()
            if isinstance(qvel_raw, torch.Tensor)
            else np.asarray(qvel_raw)
        ).reshape(1, -1)

        # Get end-effector pose from link
        if (
            self.ee_link is not None
            and hasattr(self.ee_link, "get_pos")
            and hasattr(self.ee_link, "get_quat")
        ):
            try:
                pos_raw = self.ee_link.get_pos()
                quat_raw = self.ee_link.get_quat()
                pos = (
                    pos_raw.cpu().numpy()
                    if isinstance(pos_raw, torch.Tensor)
                    else np.asarray(pos_raw)
                )
                quat = (
                    quat_raw.cpu().numpy()
                    if isinstance(quat_raw, torch.Tensor)
                    else np.asarray(quat_raw)
                )
                ee_pos = pos.flatten().copy()
                ee_quat_gs = quat.flatten().copy()
            except AttributeError:
                ee_pos = np.zeros(3)
                ee_quat_gs = np.array([1.0, 0.0, 0.0, 0.0])
        else:
            ee_pos = np.zeros(3)
            ee_quat_gs = np.array([1.0, 0.0, 0.0, 0.0])

        # Genesis -> LIBERO: flip Y in pos and quat (w,x,y,z)->(w,x,-y,-z)
        ee_pos = ee_pos.reshape(-1, 3)  # (1, 3) for indexing like pi05ENV
        ee_pos[..., 1] = -ee_pos[..., 1]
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

    def _update_current_ee_pose(self):
        """Update self.E_current_ee_pos and self.E_current_ee_quat from current end-effector pose."""
        if (
            self.ee_link is None
            or not hasattr(self.ee_link, "get_pos")
            or not hasattr(self.ee_link, "get_quat")
        ):
            self.E_current_ee_pos = torch.zeros(3, device=self.device)
            self.E_current_ee_quat = torch.zeros(4, device=self.device)
            return

        # Get position and orientation from backend link
        # Note: get_pos() and get_quat() may return torch tensors or numpy arrays
        try:
            pos = self.ee_link.get_pos()
            quat = self.ee_link.get_quat()
        except AttributeError:
            self.E_current_ee_pos = torch.zeros(3, device=self.device)
            self.E_current_ee_quat = torch.zeros(4, device=self.device)
            return

        # Convert to torch tensors if needed
        if not isinstance(pos, torch.Tensor):
            pos = torch.from_numpy(np.asarray(pos)).float()
        if not isinstance(quat, torch.Tensor):
            quat = torch.from_numpy(np.asarray(quat)).float()

        # Ensure correct shape and device
        pos = pos.flatten().to(self.device)
        quat = quat.flatten().to(self.device)

        # Apply LIBERO Y axis flip (Genesis -> LIBERO convention)
        pos[1] = -pos[1]
        quat = torch.tensor([quat[0], quat[1], -quat[2], -quat[3]], device=self.device)

        self.E_current_ee_pos = pos
        self.E_current_ee_quat = quat

    def close(self):
        """Clean up resources: stop sync, close scene."""
        if self.enable_unity_sync:
            self.sim.stop_sync()
        self.sim.close_scene()


if __name__ == "__main__":
    """
    Quick test for UnisisENV implementation.
    """
    import os
    import sys

    import torch

    # Try to create environment with dummy asset path (will fail on file loading)
    try:
        _local_asset_root = os.path.abspath(
            os.path.join(os.getcwd(), "assets", "libero_inference_asset")
        )
        LIBERO_ASSET_ROOT = (
            _local_asset_root
            if os.path.isdir(_local_asset_root)
            else "/mnt/ssd/assets/libero_inference_asset"
        )

        print(f"LIBERO_ASSET_ROOT: {LIBERO_ASSET_ROOT}")

        env = UnisisENV(
            show_viewer=False,
            image_resolution=(64, 64),  # small resolution for speed
            dt=0.002,
            LIBERO_ASSET_ROOT=LIBERO_ASSET_ROOT,
            enable_unity_sync=True,
        )
        print("✓ UnisisENV instantiation successful")

        while True:
            # Try reset
            obs = env.reset()
            print("✓ reset() successful")
            print(f"  obs keys: {list(obs.keys())}")
            print(f"  images keys: {list(obs['images'].keys())}")

            # Try step with zero action
            zero_action = torch.zeros(7)
            obs = env.step(zero_action)
            print("✓ step() successful")
            target_action_0 = torch.tensor(
                [0.00, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], device="cpu"
            )
            target_action_1 = torch.tensor(
                [0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], device="cpu"
            )
            target_action_2 = torch.tensor(
                [-0.01, 0.0, 0.0, 0.0, 0.0, 0.00, 1.0], device="cpu"
            )
            target_action_3 = torch.tensor(
                [0.0, 0.0, 0.0, 0.0, 6, 0.0, -1.0], device="cpu"
            )

            targets = [
                target_action_0,
                target_action_1,
                target_action_2,
                target_action_3,
            ]
            for target_action in targets:
                for step in range(20):
                    env.step(target_action)
                for step in range(2):
                    env.step(zero_action)

        # Try close
        # env.close()
        # print("✓ close() successful")

    except FileNotFoundError as e:
        print(f"⚠ Expected file not found (asset missing): {e}")
        print("  This is expected with dummy asset path.")
    except Exception as e:
        print(f"✗ UnisisENV test failed: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)

    print(
        "\n✅ Basic UnisisENV functionality test passed (subject to asset availability)."
    )
