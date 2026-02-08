"""
Bottle Grasping Example (with Unity Sync and Action Management)

This example is based on grasp_bottle.py and adds the following extended features:
1. Unity real-time synchronization (optional)
2. Action manager support (optional)
3. CPU mode support
4. Keep all original functionality unchanged

Usage:
1. With Unity synchronization (recommended):
   python examples/rigid/grasp_bottle_with_plugin.py -v --unity-sync --cpu
2. Without Unity synchronization (original behavior):
   python examples/rigid/grasp_bottle_with_plugin.py -v --no-unity-sync --cpu
"""

import argparse

import genesis as gs
import numpy as np

from unisis.engine.actions import Config, Manager

# Import Unity sync plugin and action manager
from unisis.engine.sync.plugin import UnitySyncPlugin

# Backward compatibility
ActionManager = Manager
ActionConfig = Config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--vis", action="store_true", default=False)
    parser.add_argument("-n", "--n_envs", type=int, default=1)
    parser.add_argument(
        "-c",
        "--cpu",
        action="store_true",
        default=False,
        help="Use CPU backend (recommended for Mac)",
    )
    parser.add_argument(
        "--unity-sync",
        action="store_true",
        default=False,
        help="Enable Unity synchronization (disabled by default)",
    )
    parser.add_argument(
        "--no-unity-sync",
        dest="unity_sync",
        action="store_false",
        help="Disable Unity synchronization",
    )
    parser.add_argument(
        "--unity-port", type=int, default=8888, help="Unity sync port (default 8888)"
    )
    args = parser.parse_args()

    ########################## init ##########################
    gs.init(backend=gs.cpu if args.cpu else gs.gpu)

    ########################## Start Unity Sync Plugin ##########################
    plugin = None
    if args.unity_sync:
        plugin = UnitySyncPlugin(host="127.0.0.1", port=args.unity_port)
        try:
            plugin.start()
        except Exception as e:
            print(f"[WARNING] Unity sync startup failed: {e}")
            print("[WARNING] Will continue running but won't sync data")
            plugin = None

    ########################## create a scene ##########################
    viewer_options = gs.options.ViewerOptions(
        camera_pos=(3, -1, 1.5),
        camera_lookat=(0.0, 0.0, 0.0),
        camera_fov=30,
        max_FPS=60,
    )

    scene = gs.Scene(
        viewer_options=viewer_options,
        rigid_options=gs.options.RigidOptions(
            dt=0.01,
        ),
        show_viewer=args.vis,
    )

    ########################## entities ##########################
    plane = scene.add_entity(
        gs.morphs.URDF(file="urdf/plane/plane.urdf", fixed=True),
    )
    bottle = scene.add_entity(
        material=gs.materials.Rigid(rho=300),
        morph=gs.morphs.URDF(
            file="urdf/3763/mobility_vhacd.urdf",
            scale=0.09,
            pos=(0.65, 0.0, 0.036),
            euler=(0, 90, 0),
        ),
        # visualize_contact=True,
    )
    franka = scene.add_entity(
        gs.morphs.MJCF(file="xml/franka_emika_panda/panda.xml"),
    )

    ########################## build ##########################
    scene.build(n_envs=args.n_envs, env_spacing=(1, 1))

    # Configure plugin after build()
    if plugin:
        # Register entities that need mesh data sent (plane, robot arm, and bottle)
        # Plane is URDF type, needs mesh data
        if hasattr(plane, "links") and len(plane.links) > 0:
            plugin.register_entity_for_mesh(plane)
        # Register robot arm
        plugin.register_entity_for_mesh(franka)
        # Register bottle if it's URDF type
        if hasattr(bottle, "links") and len(bottle.links) > 0:
            plugin.register_entity_for_mesh(bottle)
        # Wrap scene.step() to automatically sync state
        plugin.wrap_scene_step(scene, sync_interval=1)

    motors_dof = np.arange(7)
    fingers_dof = np.arange(7, 9)

    # Optional: set control gains
    if args.n_envs == 0:
        franka.set_qpos(
            np.array([1.56, -0.72, -0.02, -2.09, 0.04, 1.33, 2.4, 0.01, 0.01])
        )
    else:
        franka.set_qpos(
            np.array(
                [[1.56, -0.72, -0.02, -2.09, 0.04, 1.33, 2.4, 0.01, 0.01]] * args.n_envs
            )
        )
    franka.set_dofs_kp(
        np.array([4500, 4500, 3500, 3500, 2000, 2000, 2000, 100, 100]),
    )
    franka.set_dofs_kv(
        np.array([450, 450, 350, 350, 200, 200, 200, 10, 10]),
    )
    franka.set_dofs_force_range(
        np.array([-87, -87, -87, -87, -12, -12, -12, -100, -100]),
        np.array([87, 87, 87, 87, 12, 12, 12, 100, 100]),
    )

    end_effector = franka.get_link("hand")

    # Configure action manager (optional, for Unity control)
    action_manager = None
    callbacks = {}
    entity_map = {}

    if plugin:
        # Build entity map (for handling Unity commands)
        entity_map = {
            entity.idx: entity
            for entity in scene.entities
            if hasattr(entity, "links") and len(entity.links) > 0
        }

        # Configure action manager (define grasping action sequence)
        # Note: Action positions calculated later, create manager first
        action_manager = ActionManager()
        print(f"[INFO] Action manager created (actions will be calculated at runtime)")

    # move to pre-grasp pose
    qpos = franka.inverse_kinematics(
        link=end_effector,
        pos=(
            np.array([0.65, 0.0, 0.25])
            if args.n_envs == 0
            else np.array([[0.65, 0.0, 0.25]] * args.n_envs)
        ),
        quat=(
            np.array([0, 1, 0, 0])
            if args.n_envs == 0
            else np.array([[0, 1, 0, 0]] * args.n_envs)
        ),
    )
    qpos[..., -2:] = 0.04

    # If action manager is enabled, calculate and configure actions (after inverse_kinematics can be called)
    if plugin and action_manager:
        # Define grasping action sequence
        # Helper function: Safely copy Tensor or numpy array
        def safe_copy(tensor_or_array):
            """Safely copy Tensor or numpy array"""
            if hasattr(tensor_or_array, "clone"):
                return tensor_or_array.clone()
            elif hasattr(tensor_or_array, "copy"):
                return tensor_or_array.copy()
            else:
                import numpy as np

                return np.array(tensor_or_array)

        # Action 1: Pre-grasp pose (using current calculated qpos)
        pre_grasp_qpos = safe_copy(qpos)

        # Action 2: Reach position
        reach_qpos = franka.inverse_kinematics(
            link=end_effector,
            pos=(
                np.array([0.65, 0.0, 0.142])
                if args.n_envs == 0
                else np.array([[0.65, 0.0, 0.142]] * args.n_envs)
            ),
            quat=(
                np.array([0, 1, 0, 0])
                if args.n_envs == 0
                else np.array([[0, 1, 0, 0]] * args.n_envs)
            ),
        )

        # Action 3: Grasp (close fingers)
        grasp_qpos = safe_copy(reach_qpos)
        grasp_qpos[..., -2:] = 0.0  # Close fingers

        # Action 4: Lift
        lift_qpos = franka.inverse_kinematics(
            link=end_effector,
            pos=(
                np.array([0.65, 0.0, 0.3])
                if args.n_envs == 0
                else np.array([[0.65, 0.0, 0.3]] * args.n_envs)
            ),
            quat=(
                np.array([0, 1, 0, 0])
                if args.n_envs == 0
                else np.array([[0, 1, 0, 0]] * args.n_envs)
            ),
        )

        # Add action configurations (use only motors_dof, exclude fingers)
        if args.n_envs == 0:
            # Single environment mode
            action_manager.add_action(
                ActionConfig(
                    action_index=1,
                    target_position=pre_grasp_qpos[..., :-2],
                    name="pre_grasp",
                    duration=100,
                    control_type="position",
                )
            )
            action_manager.add_action(
                ActionConfig(
                    action_index=2,
                    target_position=reach_qpos[..., :-2],
                    name="reach",
                    duration=100,
                    control_type="position",
                )
            )
            action_manager.add_action(
                ActionConfig(
                    action_index=3,
                    target_position=grasp_qpos[..., :-2],
                    name="grasp",
                    duration=100,
                    control_type="position",
                )
            )
            action_manager.add_action(
                ActionConfig(
                    action_index=4,
                    target_position=lift_qpos[..., :-2],
                    name="lift",
                    duration=200,
                    control_type="position",
                )
            )
        else:
            # Multi-environment mode (use first environment's data)
            action_manager.add_action(
                ActionConfig(
                    action_index=1,
                    target_position=pre_grasp_qpos[0, ..., :-2],
                    name="pre_grasp",
                    duration=100,
                    control_type="position",
                )
            )
            action_manager.add_action(
                ActionConfig(
                    action_index=2,
                    target_position=reach_qpos[0, ..., :-2],
                    name="reach",
                    duration=100,
                    control_type="position",
                )
            )
            action_manager.add_action(
                ActionConfig(
                    action_index=3,
                    target_position=grasp_qpos[0, ..., :-2],
                    name="grasp",
                    duration=100,
                    control_type="position",
                )
            )
            action_manager.add_action(
                ActionConfig(
                    action_index=4,
                    target_position=lift_qpos[0, ..., :-2],
                    name="lift",
                    duration=200,
                    control_type="position",
                )
            )

        # Set auto-play sequence (cycle through grasping actions)
        action_manager.set_auto_play_sequence([1, 2, 3, 4], cycle_length=500)

        # Register action control callback
        callbacks["on_action_command"] = action_manager.get_action_command_callback()

        print(
            f"[INFO] Action manager configured, supported actions: {list(action_manager.action_set.actions.keys())}"
        )

    path = franka.plan_path(qpos)
    for waypoint in path:
        franka.control_dofs_position(waypoint)
        scene.step()
        # Process Unity commands (if enabled)
        if plugin:
            plugin.process_commands(scene, entity_map=entity_map, callbacks=callbacks)
    for i in range(30):
        scene.step()
        # Process Unity commands (if enabled)
        if plugin:
            plugin.process_commands(scene, entity_map=entity_map, callbacks=callbacks)

    # reach
    qpos = franka.inverse_kinematics(
        link=end_effector,
        pos=(
            np.array([0.65, 0.0, 0.142])
            if args.n_envs == 0
            else np.array([[0.65, 0.0, 0.142]] * args.n_envs)
        ),
        quat=(
            np.array([0, 1, 0, 0])
            if args.n_envs == 0
            else np.array([[0, 1, 0, 0]] * args.n_envs)
        ),
    )
    franka.control_dofs_position(qpos[..., :-2], motors_dof)
    for i in range(100):
        scene.step()
        # Process Unity commands (if enabled)
        if plugin:
            plugin.process_commands(scene, entity_map=entity_map, callbacks=callbacks)
            # Apply action control if action manager is enabled
            if action_manager:
                action_manager.update(i)
                # Note: Don't apply action control here, original code has fixed control logic
                # Action manager is mainly for Unity manual control

    # grasp
    franka.control_dofs_position(qpos[..., :-2], motors_dof)
    franka.control_dofs_position(
        np.array([0, 0]) if args.n_envs == 0 else np.array([[0, 0]] * args.n_envs),
        fingers_dof,
    )  # you can use position control
    for i in range(100):
        scene.step()
        # Process Unity commands (if enabled)
        if plugin:
            plugin.process_commands(scene, entity_map=entity_map, callbacks=callbacks)
            # Apply action control if action manager is enabled
            if action_manager:
                action_manager.update(i)

    # lift
    qpos = franka.inverse_kinematics(
        link=end_effector,
        pos=(
            np.array([0.65, 0.0, 0.3])
            if args.n_envs == 0
            else np.array([[0.65, 0.0, 0.3]] * args.n_envs)
        ),
        quat=(
            np.array([0, 1, 0, 0])
            if args.n_envs == 0
            else np.array([[0, 1, 0, 0]] * args.n_envs)
        ),
    )
    franka.control_dofs_position(qpos[..., :-2], motors_dof)
    franka.control_dofs_force(
        (
            np.array([-20, -20])
            if args.n_envs == 0
            else np.array([[-20, -20]] * args.n_envs)
        ),
        fingers_dof,
    )  # can also use force control
    for i in range(1000):
        scene.step()
        # Process Unity commands (if enabled)
        if plugin:
            plugin.process_commands(scene, entity_map=entity_map, callbacks=callbacks)
            # Apply action control if action manager is enabled
            if action_manager:
                action_manager.update(i)
                # Note: Don't apply action control here, original code has fixed control logic
                # Action manager is mainly for Unity manual control

    # Cleanup
    if plugin:
        plugin.stop()
    print("[INFO] Program ended")


if __name__ == "__main__":
    main()
