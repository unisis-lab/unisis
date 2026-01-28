"""
Franka Control Example with Unity Sync Plugin

This example shows how to use unity_sync_plugin to add Unity synchronization
to existing control_franka.py without modifying the original code.

Usage:
1. First run the scene in Unity (Sync script will connect automatically)
2. Then run this Python script:
   python examples/rigid/control_franka_with_plugin.py -v --unity-sync --cpu
3. Unity will receive and display the robot arm motion status in real-time
"""

import argparse

import genesis as gs
import numpy as np

from unisis.engine.entities.creator import Creator, PoolConfig

# Plugin is in the same directory, can be imported directly
from unisis.engine.sync.plugin import UnitySyncPlugin

# Backward compatibility
EntityCreator = Creator
EntityPoolConfig = PoolConfig
from unisis.engine.actions import Config, Manager

# Backward compatibility
ActionManager = Manager
ActionConfig = Config

# ==================== Global Configuration Parameters ====================
# Number of steps for initial reset phase
RESET_STEPS = 150

# Switch points for different poses in reset phase (relative to total steps)
RESET_SWITCH_RATIOS = {
    "first_pose": 0.0,  # First pose
    "second_pose": 1.0 / 3,  # Second pose
    "zero_pose": 2.0 / 3,  # Zero position
}

# Total steps for PD control demonstration
PD_CONTROL_STEPS = 250000

# Switch points for different actions in PD control (relative to total steps)
ACTION_SWITCH_RATIOS = {
    "first_pose": 0.0,  # Initial position
    "second_pose": 0.2,  # Second pose
    "zero_pose": 0.4,  # Zero position
    "mixed_control": 0.6,  # Mixed control
    "force_control": 0.8,  # Force control
}
# =====================================================


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--vis", action="store_true", default=False)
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
        default=True,
        help="Enable Unity synchronization (enabled by default)",
    )
    parser.add_argument(
        "--no-unity-sync",
        dest="unity_sync",
        action="store_false",
        help="Disable Unity synchronization",
    )
    parser.add_argument(
        "--unity-port",
        type=int,
        default=8888,
        help="Unity synchronization port (default 8888)",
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
        camera_pos=(0, -3.5, 2.5),
        camera_lookat=(0.0, 0.0, 0.5),
        camera_fov=40,
        max_FPS=60,
    )

    scene = gs.Scene(
        viewer_options=viewer_options,
        sim_options=gs.options.SimOptions(
            dt=0.01,
        ),
        show_viewer=args.vis,
    )

    ########################## entities ##########################
    plane = scene.add_entity(
        gs.morphs.Plane(),
    )
    franka = scene.add_entity(
        gs.morphs.MJCF(file="xml/franka_emika_panda/panda.xml"),
    )

    # Configure entity creator (optional feature, supports remote entity creation)
    # Note: Must be initialized before scene.build() because entities need to be added to the scene
    entity_creator = None
    if plugin:
        # Configure entity pool (5 entities, types: sphere/box/cylinder)
        pool_config = EntityPoolConfig(
            count=5,
            entity_types=["sphere", "box", "cylinder", "sphere", "box"],
            min_size=0.15,
            max_size=0.45,
        )
        entity_creator = EntityCreator(config=pool_config)
        entity_creator.initialize(scene)  # Initialize before build()

    ########################## build ##########################
    scene.build()

    # Configure plugin and entity creator after build()
    if plugin:
        entity_creator.set_transport(plugin.server.transport)
        entity_creator.set_server(
            plugin.server
        )  # Set server reference for immediate state sending
        # Register entities that need mesh data sent (after build)
        plugin.register_entity_for_mesh(franka)
        # Wrap scene.step() to automatically sync state
        plugin.wrap_scene_step(scene, sync_interval=1)

    joints_name = (
        "joint1",
        "joint2",
        "joint3",
        "joint4",
        "joint5",
        "joint6",
        "joint7",
        "finger_joint1",
        "finger_joint2",
    )
    motors_dof_idx = [franka.get_joint(name).dofs_idx_local[0] for name in joints_name]

    # Optional: set control gains
    franka.set_dofs_kp(
        np.array([4500, 4500, 3500, 3500, 2000, 2000, 2000, 100, 100]),
        motors_dof_idx,
    )
    franka.set_dofs_kv(
        np.array([450, 450, 350, 350, 200, 200, 200, 10, 10]),
        motors_dof_idx,
    )
    franka.set_dofs_force_range(
        np.array([-87, -87, -87, -87, -12, -12, -12, -100, -100]),
        np.array([87, 87, 87, 87, 12, 12, 12, 100, 100]),
        motors_dof_idx,
    )

    # Build entity map (for handling Unity commands)
    entity_map = {
        entity.idx: entity
        for entity in scene.entities
        if hasattr(entity, "links") and len(entity.links) > 0
    }

    # Add pre-created entities to entity_map (if entity creator is enabled)
    if entity_creator:
        entity_map.update(entity_creator.get_entity_map_update())

    # Configure action manager (supports Unity action commands)
    action_manager = None
    if plugin:
        action_manager = ActionManager()

        # Define action configurations (extracted from original code)
        action_manager.add_action(
            ActionConfig(
                action_index=1,
                target_position=np.array([1, 1, 0, 0, 0, 0, 0, 0.04, 0.04]),
                name="first_pose",
                duration=200,
                control_type="position",
            )
        )
        action_manager.add_action(
            ActionConfig(
                action_index=2,
                target_position=np.array([-1, 0.8, 1, -2, 1, 0.5, -0.5, 0.04, 0.04]),
                name="second_pose",
                duration=200,
                control_type="position",
            )
        )
        action_manager.add_action(
            ActionConfig(
                action_index=3,
                target_position=np.array([0, 0, 0, 0, 0, 0, 0, 0, 0]),
                name="zero_pose",
                duration=200,
                control_type="position",
            )
        )

        # Set auto-play sequence (cycle through actions 1, 2, 3)
        action_manager.set_auto_play_sequence([1, 2, 3], cycle_length=1000)

        print(
            f"[INFO] Action manager configured, supported actions: {list(action_manager.action_set.actions.keys())}"
        )

    # Prepare callback functions (for handling Unity commands)
    callbacks = {}
    if entity_creator:
        callbacks["on_create_entity"] = entity_creator.get_create_entity_callback()
        callbacks["on_entity_command"] = entity_creator.get_remove_entity_callback()
    if action_manager:
        callbacks["on_action_command"] = action_manager.get_action_command_callback()

    # Hard reset
    # Calculate switch points for different poses in reset phase
    reset_first_switch = int(RESET_STEPS * RESET_SWITCH_RATIOS["second_pose"])
    reset_second_switch = int(RESET_STEPS * RESET_SWITCH_RATIOS["zero_pose"])

    for i in range(RESET_STEPS):
        if i < reset_first_switch:
            franka.set_dofs_position(
                np.array([1, 1, 0, 0, 0, 0, 0, 0.04, 0.04]), motors_dof_idx
            )
        elif i < reset_second_switch:
            franka.set_dofs_position(
                np.array([-1, 0.8, 1, -2, 1, 0.5, -0.5, 0.04, 0.04]), motors_dof_idx
            )
        else:
            franka.set_dofs_position(
                np.array([0, 0, 0, 0, 0, 0, 0, 0, 0]), motors_dof_idx
            )

        scene.step()  # Wrapped, will automatically sync state

    # PD control
    try:
        for i in range(PD_CONTROL_STEPS):
            # Process commands from Unity (if plugin is enabled)
            if plugin:
                plugin.process_commands(
                    scene, entity_map=entity_map, callbacks=callbacks
                )

            # Use action manager to control robot (if enabled)
            if action_manager:
                # Update action manager state
                action_manager.update(i)

                # Important: Check if there are manually controlled joints, exclude them from action_manager control
                from unisis.engine.commands.handler.joint import JointHandler

                controlled_dofs = set()
                if franka.idx in JointHandler._recent_joint_controls:
                    joint_controls = JointHandler._recent_joint_controls[franka.idx]
                    # Collect all dof_idx that are being manually controlled
                    for dof_idx, (target_pos, remaining_steps) in list(
                        joint_controls.items()
                    ):
                        if remaining_steps > 0:
                            controlled_dofs.add(dof_idx)
                            # Apply joint control (before action_manager to ensure priority)
                            franka.control_dofs_position(
                                np.array([target_pos]), [dof_idx]
                            )
                            # Update remaining steps
                            joint_controls[dof_idx] = (target_pos, remaining_steps - 1)
                            # Print debug info every 100 steps (avoid log spam)
                            if remaining_steps % 100 == 0:
                                print(
                                    f"[JointHandler] Applying joint control: dof_idx={dof_idx}, target={target_pos:.3f}, remaining={remaining_steps} steps"
                                )
                        else:
                            # Remove expired control
                            del joint_controls[dof_idx]
                            print(
                                f"[JointHandler] Joint control expired for dof_idx={dof_idx}"
                            )
                    # Clean up dictionary if entity has no active joint controls
                    if not joint_controls:
                        del JointHandler._recent_joint_controls[franka.idx]

                # Apply action_manager control, but exclude manually controlled joints
                if controlled_dofs:
                    # Filter out manually controlled dofs from motors_dof_idx
                    filtered_motors_dof_idx = [
                        dof_idx
                        for dof_idx in motors_dof_idx
                        if dof_idx not in controlled_dofs
                    ]
                    if filtered_motors_dof_idx:
                        # Create filtered target_position containing only uncontrolled joints
                        current_action_index = action_manager.get_current_action()
                        if current_action_index is not None:
                            current_action = action_manager.action_set.get_action(
                                current_action_index
                            )
                            if current_action and hasattr(
                                current_action, "target_position"
                            ):
                                # Filter target_position based on indices in motors_dof_idx
                                filtered_indices = [
                                    motors_dof_idx.index(dof_idx)
                                    for dof_idx in filtered_motors_dof_idx
                                ]
                                filtered_target_position = (
                                    current_action.target_position[filtered_indices]
                                )
                                # Temporarily modify action target position
                                original_target_position = (
                                    current_action.target_position
                                )
                                current_action.target_position = (
                                    filtered_target_position
                                )
                                try:
                                    action_manager.apply_control(
                                        franka, filtered_motors_dof_idx
                                    )
                                finally:
                                    # Restore original target position
                                    current_action.target_position = (
                                        original_target_position
                                    )
                        else:
                            action_manager.apply_control(
                                franka, filtered_motors_dof_idx
                            )
                    # If all joints are manually controlled, don't call action_manager
                else:
                    # No manually controlled joints, apply action_manager control normally
                    action_manager.apply_control(franka, motors_dof_idx)
            else:
                # Original control logic (if action manager is not enabled)
                # Calculate switch points for different actions
                first_pose_step = int(
                    PD_CONTROL_STEPS * ACTION_SWITCH_RATIOS["first_pose"]
                )
                second_pose_step = int(
                    PD_CONTROL_STEPS * ACTION_SWITCH_RATIOS["second_pose"]
                )
                zero_pose_step = int(
                    PD_CONTROL_STEPS * ACTION_SWITCH_RATIOS["zero_pose"]
                )
                mixed_control_step = int(
                    PD_CONTROL_STEPS * ACTION_SWITCH_RATIOS["mixed_control"]
                )
                force_control_step = int(
                    PD_CONTROL_STEPS * ACTION_SWITCH_RATIOS["force_control"]
                )

                if i == first_pose_step:
                    franka.control_dofs_position(
                        np.array([1, 1, 0, 0, 0, 0, 0, 0.04, 0.04]),
                        motors_dof_idx,
                    )
                elif i == second_pose_step:
                    franka.control_dofs_position(
                        np.array([-1, 0.8, 1, -2, 1, 0.5, -0.5, 0.04, 0.04]),
                        motors_dof_idx,
                    )
                elif i == zero_pose_step:
                    franka.control_dofs_position(
                        np.array([0, 0, 0, 0, 0, 0, 0, 0, 0]),
                        motors_dof_idx,
                    )
                elif i == mixed_control_step:
                    # control first dof with velocity, and the rest with position
                    franka.control_dofs_position(
                        np.array([0, 0, 0, 0, 0, 0, 0, 0, 0])[1:],
                        motors_dof_idx[1:],
                    )
                    franka.control_dofs_velocity(
                        np.array([1.0, 0, 0, 0, 0, 0, 0, 0, 0])[:1],
                        motors_dof_idx[:1],
                    )
                elif i == force_control_step:
                    franka.control_dofs_force(
                        np.array([0, 0, 0, 0, 0, 0, 0, 0, 0]),
                        motors_dof_idx,
                    )
                # This is the internal control force computed based on the given control command
                # If using force control, it's the same as the given control command
                print("control force:", franka.get_dofs_control_force(motors_dof_idx))

            scene.step()  # Wrapped, will automatically sync state

            # Show progress
            if (i + 1) % 100 == 0:
                print(f"[INFO] Step {i+1}/{PD_CONTROL_STEPS}")

    except KeyboardInterrupt:
        print("\n[INFO] User interrupted")
    finally:
        if plugin:
            plugin.stop()
        print("[INFO] Program ended")


if __name__ == "__main__":
    main()
