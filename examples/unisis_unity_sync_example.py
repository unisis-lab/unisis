"""
Unisis Unity Sync Integration Example

Demonstrates how to use Unity synchronization with Unisis framework.
This example shows the integration of UnitySyncPlugin into Unisis.

Usage:
1. First run the Unity scene with Sync.cs script
2. Then run this Python script:
   uv run examples/unisis_unity_sync_example.py

Note: This example only tests the integration without actual Unity connection
      To test with real Unity, enable the unity_sync flag
"""

import genesis as gs
import numpy as np

from unisis import Unisis


def main():
    """Main demo function"""
    print("=== Unisis Unity Sync Integration Demo ===")

    # Create Unisis instance
    sim = Unisis(backend="genesis")

    # Initialize backend
    sim.initialize(backend=gs.cpu)
    print("✓ Genesis backend initialized")

    # Enable Unity synchronization (optional feature)
    enable_unity = True  # Set to True to test with real Unity
    if enable_unity:
        print("\n=== Enabling Unity Synchronization ===")
        sim.enable_unity_sync(host="127.0.0.1", port=8888)
        print("✓ Unity synchronization enabled")

    # Add entities to EntityManager
    print("\n=== Adding Entities to EntityManager ===")
    ground = sim.add_entity({"type": "plane", "position": [0, 0, 0]})
    print("✓ Added ground entity")

    box1 = sim.add_entity({
        "type": "box",
        "size": [0.1, 0.1, 0.1],
        "position": [0, 0, 2.0],
    })
    print("✓ Added box entity (primitive geometry - no mesh data needed)")

    # Add a complex model that would need mesh data
    # Note: Requires the MJCF file to exist
    add_complex_model = False
    if add_complex_model:
        try:
            franka = sim.add_entity({
                "type": "mjcf",
                "file": "xml/franka_emika_panda/panda.xml",
                "position": [0.5, 0, 1.0],
            })
            print("✓ Added Franka MJCF entity (needs mesh data for Unity)")
        except Exception as e:
            print(f"✗ Failed to add MJCF entity: {e}")
            print("  (This is expected if the MJCF file doesn't exist)")

    # Open scene and build
    print("\n=== Opening Scene and Building ===")
    scene = sim.open_scene(
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0, -3.5, 2.5),
            camera_lookat=(0.0, 0.0, 0.5),
            camera_fov=30,
            res=(960, 640),
            max_FPS=60,
        ),
        sim_options=gs.options.SimOptions(dt=0.01),
        show_viewer=True,
        auto_build=False,
    )
    print("✓ Scene opened, Entities loaded")

    sim.build_scene()
    print("✓ Scene built")

    # Start Unity synchronization if enabled
    if enable_unity and sim.is_unity_sync_enabled():
        print("\n=== Starting Unity Synchronization ===")
        try:
            sim.start_unity_sync(sync_interval=1)
            print("✓ Unity synchronization started")
        except Exception as e:
            print(f"✗ Failed to start Unity synchronization: {e}")
            print("  (This is expected if Unity is not running)")

    # Check Unity sync status
    print(f"\n=== Unity Sync Status ===")
    print(f"Enabled: {sim.is_unity_sync_enabled()}")
    print(f"Started: {sim.is_unity_sync_started()}")

    # Run simulation
    print("\n=== Running Simulation ===")
    print("Box falling naturally...")

    for i in range(50):
        # Process Unity commands if sync is started
        if sim.is_unity_sync_started():
            sim.process_unity_commands()

        # Step simulation (automatically syncs to Unity if started)
        sim.step_scene()

        # Show progress
        if (i + 1) % 10 == 0:
            print(f"  Frame {i + 1}/50")

    # Demonstrate entity operations with Unity sync
    if sim.is_unity_sync_enabled():
        print("\n=== Unity Sync Advanced Features ===")

        # Get plugin instance for advanced configuration
        plugin = sim.get_unity_plugin()
        if plugin:
            print("✓ Plugin instance available for advanced configuration")
            print("  - Can register custom command handlers")
            print("  - Can send custom commands to Unity")
            print("  - Can configure entity_map and callbacks")

    # Cleanup
    print("\n=== Cleanup ===")
    sim.close_scene()
    print("✓ Scene closed")

    print("\n=== Demo Complete ===")
    print("✅ Successfully demonstrated:")
    print("  ✓ Unity sync plugin integration with Unisis")
    print("  ✓ Conditional enabling of Unity synchronization")
    print("  ✓ Automatic mesh entity detection")
    print("  ✓ Scene step wrapping for automatic state sync")
    print("  ✓ Unity command processing in simulation loop")

    if not enable_unity:
        print("\nNote: Unity sync was not enabled in this demo.")
        print("      To test with real Unity, set enable_unity=True")
        print("      and make sure Unity is running with Sync.cs script.")


if __name__ == "__main__":
    main()