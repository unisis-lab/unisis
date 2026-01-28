"""
Interactive IK Demo

This example demonstrates interactive inverse kinematics control where users can
drag end-effector markers in Unity to control robot motion in real-time.

Features:
- Multiple end-effector support (configurable for different robots)
- Real-time IK solving
- Unity UI toggle to enable/disable IK mode
- Visual feedback with coordinate axis markers
- Support for different robot types (humanoid, manipulators, etc.)

Usage:
1. Run this script
2. In Unity, enable the "Interactive IK" toggle in the UI
3. Drag the colored coordinate axis markers to control end-effectors
4. Robot will follow the markers using inverse kinematics

Supported Robots:
- Humanoid: Dual-arm control with left/right hands
- Manipulator: Single-arm control (Franka, UR5e, etc.)
- Custom: Configure your own end-effector mappings
"""

import argparse
import os
import sys

import genesis as gs
import numpy as np

# Add the project root to Python path to use local genesis
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, project_root)

from unisis.engine.commands.handler.interactive_ik import InteractiveIKHandler

# Plugin is in the same directory, can be imported directly
from unisis.engine.sync.plugin import UnitySyncPlugin


def main():
    parser = argparse.ArgumentParser(description="Interactive IK Demo")
    parser.add_argument(
        "--robot",
        choices=["humanoid", "franka", "ur5e"],
        default="humanoid",
        help="Robot type to use (default: humanoid)",
    )
    parser.add_argument(
        "--host", default="127.0.0.1", help="Server host (default: 127.0.0.1)"
    )
    parser.add_argument(
        "--port", type=int, default=8888, help="Server port (default: 8888)"
    )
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
    args = parser.parse_args()
    ########################## init ##########################
    gs.init(
        backend=gs.cpu if args.cpu else gs.gpu, precision="32", logging_level="info"
    )

    ########################## Start Unity Sync Plugin ##########################
    plugin = None
    if args.unity_sync:
        plugin = UnitySyncPlugin(host=args.host, port=args.port)
        try:
            plugin.start()
            print(f"[INFO] Unity sync plugin started on {args.host}:{args.port}")
        except Exception as e:
            print(f"[ERROR] Unity sync startup failed: {e}")
            print("[ERROR] Make sure Unity scene is running and connected")
            return

    ########################## create a scene ##########################
    viewer_options = gs.options.ViewerOptions(
        camera_pos=(3.0, 0.0, 1.5),
        camera_lookat=(0.0, 0.0, 0.8),
        camera_fov=40,
        max_FPS=60,
    )

    scene = gs.Scene(
        rigid_options=gs.options.RigidOptions(
            enable_collision=False,  # COPY FROM ik_franka.py
            enable_joint_limit=False,  # COPY FROM ik_franka.py
            gravity=(0, 0, -0),  # COPY FROM ik_franka.py: zero gravity
        ),
        viewer_options=viewer_options,
        show_viewer=args.vis,
    )

    ########################## entities ##########################

    # Add ground plane
    scene.add_entity(gs.morphs.Plane())

    # Configure robot based on type
    if args.robot == "humanoid":
        # Humanoid robot
        robot = scene.add_entity(
            gs.morphs.MJCF(
                file="xml/humanoid.xml",
                pos=(0.0, 0.0, 0.0),
            )
        )

        # Create end-effector markers
        ee_markers = [
            scene.add_entity(
                gs.morphs.Mesh(
                    file="meshes/axis.obj",
                    pos=(0.3, 0.3, 1.0),  # Left hand
                    scale=0.1,
                ),
                surface=gs.surfaces.Default(color=(1, 0.2, 0.2, 1)),  # Red
            ),
            scene.add_entity(
                gs.morphs.Mesh(
                    file="meshes/axis.obj",
                    pos=(0.3, -0.3, 1.0),  # Right hand
                    scale=0.1,
                ),
                surface=gs.surfaces.Default(color=(0.2, 0.2, 1, 1)),  # Blue
            ),
        ]

        # Configure end-effector settings
        end_effector_configs = [
            {
                "entity_idx": ee_markers[0].idx,
                "link_name": "hand_left",
                "motors_dof_idx": list(range(robot.n_dofs)),  # All DOFs
                "quat": np.array([0, 1, 0, 0]),  # Pointing down
            },
            {
                "entity_idx": ee_markers[1].idx,
                "link_name": "hand_right",
                "motors_dof_idx": list(range(robot.n_dofs)),  # All DOFs
                "quat": np.array([0, 1, 0, 0]),  # Pointing down
            },
        ]

    elif args.robot == "franka":
        # Franka Panda robot
        robot = scene.add_entity(
            gs.morphs.MJCF(
                file="xml/franka_emika_panda/panda.xml",
                pos=(0.0, 0.0, 0.0),
            )
        )

        # Create end-effector marker at appropriate position
        # Based on ik_franka.py demo: center = np.array([0.4, -0.2, 0.25])
        # COPY FROM ik_franka.py: no special material properties
        ee_marker = scene.add_entity(
            gs.morphs.Mesh(
                file="meshes/axis.obj",
                pos=(0.4, -0.2, 0.25),  # Proper position within workspace
                scale=0.15,  # COPY FROM ik_franka.py
            ),
            surface=gs.surfaces.Default(
                color=(1, 0.5, 0.5, 1)
            ),  # COPY FROM ik_franka.py
        )

        # Configure end-effector settings
        end_effector_configs = [
            {
                "entity_idx": ee_marker.idx,
                "link_name": "hand",
                "motors_dof_idx": list(
                    range(7)
                ),  # First 7 DOFs (arm only, exclude gripper)
                "quat": np.array([0, 1, 0, 0]),  # Pointing down
            },
        ]

    elif args.robot == "ur5e":
        # UR5e robot
        robot = scene.add_entity(
            gs.morphs.MJCF(
                file="xml/universal_robots_ur5e/ur5e.xml",
                pos=(0.0, 0.0, 0.0),
            )
        )

        # Create end-effector marker
        ee_marker = scene.add_entity(
            gs.morphs.Mesh(
                file="meshes/axis.obj",
                pos=(0.4, -0.2, 0.5),  # In front of robot
                scale=0.1,
            ),
            surface=gs.surfaces.Default(color=(1, 0.5, 0, 1)),  # Orange
        )

        # Configure end-effector settings
        end_effector_configs = [
            {
                "entity_idx": ee_marker.idx,
                "link_name": "wrist_3_link",  # UR5e end-effector link
                "motors_dof_idx": list(range(6)),  # All 6 DOFs
                "quat": np.array([0, 1, 0, 0]),  # Pointing down
            },
        ]

    ########################## build ##########################
    scene.build()

    # COPY FROM ik_franka.py: setup for automatic circular motion (only for franka)
    target_quat = np.array([0, 1, 0, 0])  # pointing downwards
    center = np.array([0.4, -0.2, 0.25])
    r = 0.1
    ee_link = robot.get_link("hand")
    ee_marker = (
        scene.entities[end_effector_configs[0]["entity_idx"]]
        if args.robot == "franka"
        else None
    )

    # Configure Unity sync plugin after build()
    if plugin:
        # Register robot entity for mesh data sending
        plugin.register_entity_for_mesh(robot)
        # Register end-effector markers for mesh data sending
        for config in end_effector_configs:
            entity_idx = config["entity_idx"]
            entity = (
                scene.entities[entity_idx] if entity_idx < len(scene.entities) else None
            )
            if entity:
                plugin.register_entity_for_mesh(entity)

        # Wrap scene.step() to automatically sync state
        plugin.wrap_scene_step(scene, sync_interval=1)

        # Create interactive IK handler
        interactive_ik_handler = InteractiveIKHandler(
            robot_entity=robot,
            end_effector_configs=end_effector_configs,
            enabled=False,  # Start disabled, will be enabled by Unity UI
            plugin=plugin,
        )

        # Register the interactive IK handler
        plugin.register_command_handler(interactive_ik_handler)

        # Create action handler with reference to interactive IK handler (for IK mode toggle)
        from unisis.engine.commands.handler import ActionHandler

        action_handler = ActionHandler(
            interactive_ik_handler=interactive_ik_handler, plugin=plugin
        )
        plugin.register_command_handler(action_handler)

        print(
            f"[INFO] Interactive IK handlers registered for {len(end_effector_configs)} end-effector(s)"
        )
    else:
        print("[WARNING] Unity sync plugin not enabled - interactive IK will not work")

    print(f"{args.robot.capitalize()} robot has {robot.n_dofs} DOFs")
    for i, config in enumerate(end_effector_configs):
        print(
            f"End-effector {i + 1}: entity_idx={config['entity_idx']}, link_name={config['link_name']}"
        )

    # NOTE: PD gains not set for IK demo - COPY FROM ik_franka.py: pure kinematic control

    # Build entity map for command processing
    entity_map = {
        entity.idx: entity
        for entity in scene.entities
        if hasattr(entity, "links") and len(entity.links) > 0
    }

    num_ees = len(end_effector_configs)
    marker_colors = ["red", "blue", "green", "orange", "purple", "yellow"]

    print("\n" + "=" * 60)
    print(f"Interactive IK Demo Started! ({args.robot.capitalize()} Robot)")
    print("=" * 60)
    print("Instructions:")
    print("1. Open Unity scene with Unisis integration")
    print("2. Enable 'Interactive IK' toggle in the UI")
    if num_ees == 1:
        print(
            f"3. Drag the {marker_colors[0]} coordinate axis marker to control the end-effector"
        )
    else:
        colors_text = "/".join(marker_colors[:num_ees])
        print(
            f"3. Drag the {colors_text} coordinate axis markers to control end-effectors"
        )
    print("4. Robot will follow the markers using inverse kinematics")
    print("5. Disable toggle to return to normal drag mode")
    if plugin:
        print(f"6. Unity sync plugin running on {args.host}:{args.port}")
    else:
        print(
            "6. WARNING: Unity sync plugin not enabled - interactive IK will not work"
        )
    print("=" * 60)

    try:
        # Main simulation loop
        step_count = 0
        while True:
            # Process commands from Unity (if plugin is enabled)
            if plugin:
                plugin.process_commands(scene, entity_map=entity_map)

            # COPY FROM ik_franka.py: automatic target position update algorithm for every frame
            # This makes the robot continuously move in a circle, just like ik_franka.py
            if args.robot == "franka":
                target_pos = (
                    center
                    + np.array(
                        [
                            np.cos(step_count / 360 * np.pi),
                            np.sin(step_count / 360 * np.pi),
                            0,
                        ]
                    )
                    * r
                )

                # Update ee_marker position - COPY FROM ik_franka.py: target_entity.set_qpos()
                ee_marker.set_qpos(np.concatenate([target_pos, target_quat]))

                # Calculate IK - COPY FROM ik_franka.py
                q, err = robot.inverse_kinematics(
                    link=ee_link,
                    pos=target_pos,
                    quat=target_quat,
                    return_error=True,
                    rot_mask=[False, False, True],  # COPY FROM ik_franka.py
                )

                # Set robot position - COPY FROM ik_franka.py: robot.set_qpos(q)
                robot.set_qpos(q)

                # COPY FROM control_franka_with_plugin.py: when Unity sync is enabled, step simulation to sync state
                if plugin:
                    scene.step()  # This will sync state to Unity via wrap_scene_step
                else:
                    # COPY FROM ik_franka.py: scene.visualizer.update() - pure kinematic, no physics
                    scene.visualizer.update()
            else:
                # For other robots, just step the simulation normally
                scene.step()

            step_count += 1
            if step_count % 100 == 0:
                print(f"[INFO] Step {step_count}")

    except KeyboardInterrupt:
        print("\n[INFO] User interrupted")
    finally:
        if plugin:
            plugin.stop()
        print("[INFO] Interactive IK demo ended")


if __name__ == "__main__":
    main()
