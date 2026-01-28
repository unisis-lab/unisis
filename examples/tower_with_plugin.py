"""
Collision Tower Example with Unity Sync Plugin

This example shows how to use unity_sync_plugin to add Unity synchronization
to tower.py for visualizing collisions and physics simulation in Unity.

Usage:
1. First run the scene in Unity (Sync script will connect automatically)
2. Then run this Python script:
   python examples/collision/tower_with_plugin.py --unity-sync --object duck
3. Unity will receive and display collision and motion status of all entities in real-time
"""

import argparse
import os
import sys

import genesis as gs

from unisis.engine.sync.plugin import UnitySyncPlugin


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--object", type=str, default="cylinder", choices=("sphere", "cylinder", "duck")
    )
    parser.add_argument("-v", "--vis", action="store_true", default=False)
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
        "--unity-port", type=int, default=8888, help="Unity sync port (default 8888)"
    )
    args = parser.parse_args()
    object_type = args.object
    horizon = 50 if "PYTEST_VERSION" in os.environ else 1000

    ########################## init ##########################
    gs.init(backend=gs.cpu, precision="32")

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
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.004,
        ),
        rigid_options=gs.options.RigidOptions(
            max_collision_pairs=200,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(20, -20, 20),
            camera_lookat=(0.0, 0.0, 5.0),
            max_FPS=60,
        ),
        show_viewer=args.vis,
    )

    ########################## entities ##########################
    scene.add_entity(gs.morphs.Plane())

    # create pyramid of boxes
    box_width, box_length, box_height = 0.25, 2.0, 0.1
    num_stacks = 50
    boxes = []  # Store references to all box entities
    for i in range(num_stacks):
        if i % 2 == 0:  # horizontal stack
            box_size = (box_width, box_length, box_height)
            box_pos_0 = (
                -0.4 * box_length,
                0,
                i * (box_height - 1e-3) + 0.5 * box_height,
            )
            box_pos_1 = (
                +0.4 * box_length,
                0,
                i * (box_height - 1e-3) + 0.5 * box_height,
            )
        else:  # vertical stack
            box_size = (box_length, box_width, box_height)
            box_pos_0 = (
                0,
                -0.4 * box_length,
                i * (box_height - 1e-3) + 0.5 * box_height,
            )
            box_pos_1 = (
                0,
                +0.4 * box_length,
                i * (box_height - 1e-3) + 0.5 * box_height,
            )
        for box_pos in (box_pos_0, box_pos_1):
            box = scene.add_entity(
                gs.morphs.Box(
                    size=box_size,
                    pos=box_pos,
                ),
            )
            boxes.append(box)

    # Drop a huge mesh
    dropped_entity = None
    if object_type == "duck":
        duck_scale = 0.8
        dropped_entity = scene.add_entity(
            morph=gs.morphs.Mesh(
                file="meshes/duck.obj",
                scale=duck_scale,
                pos=(0, -0.1, num_stacks * box_height + 10 * duck_scale),
            ),
        )
    elif object_type == "sphere":
        sphere_radius = 2.0
        dropped_entity = scene.add_entity(
            morph=gs.morphs.Sphere(
                radius=sphere_radius,
                pos=(0.0, 0.0, num_stacks * box_height + 5 * sphere_radius),
            ),
        )
    elif object_type == "cylinder":
        cylinder_radius, cylinder_height = 2.0, 1.0
        dropped_entity = scene.add_entity(
            morph=gs.morphs.Cylinder(
                radius=cylinder_radius,
                height=cylinder_height,
                pos=(0.0, 0.0, num_stacks * box_height + 5 * cylinder_height),
            ),
        )

    ########################## build ##########################
    scene.build()

    # Register entities that need mesh data sent (after build)
    # If dropped object is Mesh type (duck), register it for mesh data transmission
    if plugin:
        if dropped_entity is not None:
            try:
                # Check if it's Mesh type and has links
                if hasattr(dropped_entity, "links") and len(dropped_entity.links) > 0:
                    # Check if it's Mesh type (not primitive geometry)
                    if hasattr(dropped_entity, "_morph"):
                        morph_type = type(dropped_entity._morph).__name__
                        if morph_type == "Mesh":
                            plugin.register_entity_for_mesh(dropped_entity)
                            print(
                                f"[INFO] Registered {object_type} entity for mesh data transmission"
                            )
            except Exception as e:
                print(f"[WARNING] Failed to register entity for mesh transmission: {e}")

        # Wrap scene.step() to automatically sync state
        plugin.wrap_scene_step(scene, sync_interval=1)

    # Build entity map (for handling Unity commands)
    entity_map = {
        entity.idx: entity
        for entity in scene.entities
        if hasattr(entity, "links") and len(entity.links) > 0
    }

    print(
        f"[INFO] Scene contains {len(scene.entities)} entities (1 plane + {num_stacks * 2} boxes + 1 {object_type})"
    )
    if plugin:
        print(
            "[INFO] Unity synchronization enabled, scene status will sync to Unity in real-time"
        )
        print(
            "[INFO] You can observe real-time object dropping and collision effects in Unity"
        )

    try:
        for i in range(horizon):
            # Process commands from Unity (if plugin is enabled)
            if plugin:
                plugin.process_commands(scene, entity_map=entity_map)

            # Original simulation logic (unchanged)
            scene.step()  # Wrapped, will automatically sync state

            # Show progress
            if (i + 1) % 100 == 0:
                print(f"[INFO] Step {i + 1}/{horizon}")

    except KeyboardInterrupt:
        print("\n[INFO] User interrupted")
    finally:
        if plugin:
            plugin.stop()
        print("[INFO] Program ended")


if __name__ == "__main__":
    main()
