"""
Unisis usage example
Demonstrates entity addition functionality: box falling, adding new box after pause
"""

import genesis as gs

from unisis import Unisis


def main():
    """Main demo function"""
    print("=== Unisis Entity Addition Demo ===")

    # 2. Create Unisis instance
    sim = Unisis(backend="genesis")

    # 3. Initialize backend
    sim.initialize(backend=gs.cpu)
    print("✓ Genesis backend initialized")

    # 4. Add entities to EntityManager (does not directly affect Scene)
    print("\n=== Adding Entities to EntityManager ===")
    ground = sim.add_entity({"type": "plane", "position": [0, 0, 0]})
    print("✓ Added ground entity")

    box1 = sim.add_entity(
        {
            "type": "box",
            "size": [0.1, 0.1, 0.1],
            "position": [0, 0, 2.0],  # 2 meters above ground
        }
    )
    print("✓ Added first box entity")

    # 5. Open Scene and build (load Entities from EntityManager into Scene)
    print("\n=== Opening Scene and Building ===")
    sim.open_scene(
        # auto_build=False,  # Manual build control
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0, -3.5, 2.5),
            camera_lookat=(0.0, 0.0, 0.5),
            camera_fov=30,
            res=(960, 640),
            max_FPS=60,
        ),
        sim_options=gs.options.SimOptions(
            dt=0.01,
        ),
        show_viewer=True,
        renderer=gs.renderers.Rasterizer(),
        auto_build=False,
    )
    print("✓ Scene opened, Entities loaded")

    sim.build_scene(compile_kernels=True)
    print("✓ Scene built")

    # 6. Run simulation (first box falling)
    print("\n=== Phase 1: First Box Falling ===")
    print("First box falling naturally...")
    for i in range(50):
        sim.step_scene()
        try:
            # Get position and velocity through Entity object (need to get from backend_entity)
            backend_entity = sim.get_scene_manager().get_backend_entity(box1.id)
            if backend_entity:
                pos = backend_entity.get_pos().cpu().numpy().flatten()
                vel = backend_entity.get_vel().cpu().numpy().flatten()
                print(
                    f"  Frame {i + 1}: box1 position = [{pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}], "
                    f"velocity = [{vel[0]:.3f}, {vel[1]:.3f}, {vel[2]:.3f}]"
                )
            else:
                print(f"  Frame {i + 1}: First box is falling...")
        except Exception as e:
            print(f"  Frame {i + 1}: Failed to get state: {e}")

    # 7. Close Scene, add new Entity, reopen Scene
    print("\n=== Closing Scene and Adding Second Box ===")
    sim.close_scene(sync_state=True)  # Sync state back to Entity (optional)
    print("✓ Scene closed")

    # Add second box to EntityManager (does not directly affect Scene)
    box2 = sim.add_entity(
        {
            "type": "box",
            "size": [0.1, 0.1, 0.1],
            "position": [
                0.5,
                0,
                1.0,
            ],  # To the right of first box, 1 meter above ground
        }
    )
    print("✓ Added second box to EntityManager (position: [0.5, 0, 1.0])")

    for entity in sim._entity_manager.get_all_entities():
        print(entity)
    # Reopen Scene (containing all Entities)
    print("\n=== Reopening Scene (with two boxes) ===")
    sim.open_scene(
        auto_build=False,
    )
    sim.build_scene()
    print("✓ Scene reopened and built, containing two boxes")

    # 8. Run simulation (both boxes falling simultaneously)
    print("\n=== Phase 2: Both Boxes Falling ===")
    print("Both boxes falling simultaneously...")
    for i in range(100):
        sim.step_scene()
        try:
            backend_entity1 = sim.get_scene_manager().get_backend_entity(box1.id)
            backend_entity2 = sim.get_scene_manager().get_backend_entity(box2.id)
            if backend_entity1 and backend_entity2:
                pos1 = backend_entity1.get_pos().cpu().numpy().flatten()
                vel1 = backend_entity1.get_vel().cpu().numpy().flatten()
                pos2 = backend_entity2.get_pos().cpu().numpy().flatten()
                vel2 = backend_entity2.get_vel().cpu().numpy().flatten()
                print(
                    f"  Frame {i + 1}: box1 position = [{pos1[0]:.3f}, {pos1[1]:.3f}, {pos1[2]:.3f}], "
                    f"velocity = [{vel1[0]:.3f}, {vel1[1]:.3f}, {vel1[2]:.3f}], "
                    f"box2 position = [{pos2[0]:.3f}, {pos2[1]:.3f}, {pos2[2]:.3f}], "
                    f"box2 velocity = [{vel2[0]:.3f}, {vel2[1]:.3f}, {vel2[2]:.3f}]"
                )
            else:
                print(f"  Frame {i + 1}: Both boxes are falling...")
        except Exception as e:
            print(f"  Frame {i + 1}: Failed to get state: {e}")

    # 9. Display final state
    print("\n=== Final State ===")
    try:
        # Sync state back to Entity
        sim.sync_entities_from_scene()
        print(f"Box1 final position (Entity): {box1.position}")
        print(f"Box2 final position (Entity): {box2.position}")

        backend_entity1 = sim.get_scene_manager().get_backend_entity(box1.id)
        backend_entity2 = sim.get_scene_manager().get_backend_entity(box2.id)
        if backend_entity1 and backend_entity2:
            final_pos1 = backend_entity1.get_pos().cpu().numpy().flatten()
            final_pos2 = backend_entity2.get_pos().cpu().numpy().flatten()
            print(
                f"Box1 final position (Scene): [{final_pos1[0]:.3f}, {final_pos1[1]:.3f}, {final_pos1[2]:.3f}]"
            )
            print(
                f"Box2 final position (Scene): [{final_pos2[0]:.3f}, {final_pos2[1]:.3f}, {final_pos2[2]:.3f}]"
            )
    except Exception as e:
        print(f"Cannot get final position: {e}")

    # 12. Cleanup
    print("\n=== Cleanup Resources ===")
    sim.close_scene()
    print("✓ Scene closed")

    print("\n=== Demo Complete ===")
    print("✅ Successfully demonstrated:")
    print("  ✓ Complete separation of Entity and Scene management")
    print("  ✓ Adding Entities to EntityManager (does not directly affect Scene)")
    print("  ✓ Loading Entities when opening Scene")
    print("  ✓ Adding new Entity after closing Scene")
    print("  ✓ Reopening Scene contains all Entities")
    print("  ✓ State synchronization (from Scene back to Entity)")


if __name__ == "__main__":
    main()
