"""
Drone Flight Route Example with Unity Sync Plugin

This example shows how to use unity_sync_plugin to add Unity synchronization
to fly_route.py for visualizing drone flight in Unity.

Usage:
1. First run the scene in Unity (Sync script will connect automatically)
2. Then run this Python script:
   python examples/drone/fly_route_with_plugin.py --unity-sync --cpu
   Note: --cpu parameter is recommended on Mac
3. Unity will receive and display drone flight status in real-time
"""

import math
import os
import sys
from typing import TYPE_CHECKING

# Add project root directory to Python path to import examples module
_project_root = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import genesis as gs
from genesis.vis.camera import Camera

from examples.drone.quadcopter_controller import DronePIDController
from unisis.engine.entities.creator import Creator, PoolConfig
from unisis.engine.sync.plugin import UnitySyncPlugin

# Backward compatibility
EntityCreator = Creator
EntityPoolConfig = PoolConfig

if TYPE_CHECKING:
    from genesis.engine.entities.drone_entity import DroneEntity


base_rpm = 14468.429183500699
min_rpm = 0.9 * base_rpm
max_rpm = 1.5 * base_rpm


def hover(drone: "DroneEntity"):
    drone.set_propellels_rpm([base_rpm, base_rpm, base_rpm, base_rpm])


def clamp(rpm):
    return max(min_rpm, min(int(rpm), max_rpm))


def fly_to_point(
    target,
    controller: "DronePIDController",
    scene: gs.Scene,
    cam: Camera,
    plugin=None,
    entity_map=None,
    callbacks=None,
    entity_creator=None,
):
    """
    Function to fly to target point

    Args:
        target: Target position
        controller: PID controller
        scene: Genesis Scene object
        cam: Camera object
        plugin: Unity sync plugin (optional)
        entity_map: Entity mapping dictionary (optional, for pre-created entities)
        callbacks: Callback function dictionary (optional)
        entity_creator: Entity creator (optional, for getting pre-created entities)
    """
    drone = controller.drone
    step = 0
    x = target[0] - drone.get_pos()[0]
    y = target[1] - drone.get_pos()[1]
    z = target[2] - drone.get_pos()[2]

    distance = math.sqrt(x**2 + y**2 + z**2)

    while distance > 0.1 and step < 1000:
        # Process commands from Unity (if plugin is enabled)
        if plugin:
            # Dynamically build entity_map to ensure all current scene entities are included (including newly created ones)
            # This way drag commands can find the corresponding entities
            current_entity_map = {
                entity.idx: entity
                for entity in scene.entities
                if hasattr(entity, "links") and len(entity.links) > 0
            }
            # If there's an entity creator, add pre-created entities to the mapping
            if entity_creator:
                current_entity_map.update(entity_creator.get_entity_map_update())
            plugin.process_commands(
                scene, entity_map=current_entity_map, callbacks=callbacks
            )

        [M1, M2, M3, M4] = controller.update(target)
        M1 = clamp(M1)
        M2 = clamp(M2)
        M3 = clamp(M3)
        M4 = clamp(M4)
        drone.set_propellels_rpm([M1, M2, M3, M4])
        scene.step()  # Wrapped, will automatically sync state
        cam.render()
        # print("point =", drone.get_pos())
        drone_pos = drone.get_pos()
        drone_pos = drone_pos.cpu().numpy()
        x = drone_pos[0]
        y = drone_pos[1]
        z = drone_pos[2]
        cam.set_pose(lookat=(x, y, z))
        x = target[0] - x
        y = target[1] - y
        z = target[2] - z
        distance = math.sqrt(x**2 + y**2 + z**2)
        step += 1


def main():
    import argparse

    parser = argparse.ArgumentParser()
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

    ##### scene #####
    # Note: If Unity sync is enabled, it is recommended to disable built-in viewer to avoid conflicts
    scene = gs.Scene(show_viewer=False, sim_options=gs.options.SimOptions(dt=0.01))

    ##### entities #####
    plane = scene.add_entity(morph=gs.morphs.Plane())

    drone = scene.add_entity(
        morph=gs.morphs.Drone(file="urdf/drones/cf2x.urdf", pos=(0, 0, 0.2))
    )

    # Configure entity creator (optional feature, supports remote entity creation)
    # Note: Must initialize before scene.build() because entities need to be added to the scene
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

    # parameters are tuned such that the
    # drone can fly, not optimized
    pid_params = [
        [2.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [20.0, 0.0, 20.0],
        [20.0, 0.0, 20.0],
        [25.0, 0.0, 20.0],
        [10.0, 0.0, 1.0],
        [10.0, 0.0, 1.0],
        [2.0, 0.0, 0.2],
    ]

    controller = DronePIDController(
        drone=drone, dt=0.01, base_rpm=base_rpm, pid_params=pid_params
    )

    # If Unity sync is enabled, disable camera GUI to avoid conflicts
    cam = scene.add_camera(
        pos=(1, 1, 1),
        lookat=drone.morph.pos,
        GUI=not args.unity_sync,
        res=(640, 480),
        fov=30,
    )

    ##### build #####
    scene.build()

    # Configure plugin and entity creator after build()
    if plugin:
        # Configure entity creator
        if entity_creator:
            entity_creator.set_transport(plugin.server.transport)
            entity_creator.set_server(
                plugin.server
            )  # Set server reference for immediate state sending

        # Register entities that need mesh data sent (after build)
        # Drone is URDF type, plugin supports sending mesh data
        try:
            # Check if Drone has links (DroneEntity inherits from RigidEntity, should have links)
            if hasattr(drone, "links") and len(drone.links) > 0:
                plugin.register_entity_for_mesh(drone)
                print("[INFO] Drone entity registered for mesh data transmission")
        except Exception as e:
            print(
                f"[WARNING] Failed to register drone entity for mesh transmission: {e}"
            )

        # Wrap scene.step() to automatically sync state
        # Note: scene.step() is called in fly_to_point function, will automatically sync after wrapping
        plugin.wrap_scene_step(scene, sync_interval=1)

    # Only record video when Unity sync is not enabled (avoid conflicts)
    if not args.unity_sync:
        cam.start_recording()

    points = [(1, 1, 2), (-1, 2, 1), (0, 0, 0.5)]

    print("[INFO] Starting drone flight path demonstration")
    if plugin:
        print(
            "[INFO] Unity synchronization enabled, drone status will sync to Unity in real-time"
        )
        print(f"[INFO] Server listening address: 127.0.0.1:{args.unity_port}")
        print("[INFO] Please ensure:")
        print("  1. Unity scene is running (press Play button)")
        print("  2. Sync script is attached to GenesisObject")
        print("  3. Sync port is set to", args.unity_port)
        print("[INFO] Waiting for Unity connection...")
        # Wait for Unity connection (maximum 10 seconds)
        import time

        for i in range(100):
            if plugin.server.transport.is_connected():
                print("[INFO] ✓ Unity connected! Starting data synchronization")
                break
            if (i + 1) % 10 == 0:
                print(f"[INFO] Still waiting for Unity connection... ({i + 1}/100)")
            time.sleep(0.1)
        if not plugin.server.transport.is_connected():
            print("[ERROR] Unity not connected!")
            print("[ERROR] Please check:")
            print("  1. Is Unity scene running?")
            print("  2. Is Sync script configured correctly?")
            print("  3. Are there any error messages in Unity console?")
            print("[WARNING] Will continue running but won't sync data to Unity")

    # Build entity mapping (for handling Unity commands)
    entity_map = {
        entity.idx: entity
        for entity in scene.entities
        if hasattr(entity, "links") and len(entity.links) > 0
    }

    # Add pre-created entities to entity_map (if entity creator is enabled)
    if entity_creator:
        entity_map.update(entity_creator.get_entity_map_update())

    # Prepare callback functions (for handling Unity commands)
    callbacks = {}
    if entity_creator:
        callbacks["on_create_entity"] = entity_creator.get_create_entity_callback()
        callbacks["on_entity_command"] = entity_creator.get_remove_entity_callback()

    try:
        for i, point in enumerate(points):
            print(f"[INFO] Flying to target point {i + 1}/{len(points)}: {point}")
            fly_to_point(
                point,
                controller,
                scene,
                cam,
                plugin=plugin,
                entity_map=entity_map,
                callbacks=callbacks,
                entity_creator=entity_creator,
            )
            print(f"[INFO] Arrived at target point {i + 1}")

        print("[INFO] All target points flight completed")
    except KeyboardInterrupt:
        print("\n[INFO] User interrupted")
    finally:
        if not args.unity_sync:
            cam.stop_recording(save_to_filename="../../videos/fly_route.mp4")
        if plugin:
            plugin.stop()
        print("[INFO] Program ended")


if __name__ == "__main__":
    main()
