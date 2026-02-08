"""
Unisis 使用示例：实体添加与场景开关（仅 Unisis API，不直接使用 genesis）
"""

from unisis import Unisis
from unisis.engine.config import CameraConfig, Device, SimOptionsConfig


def main():
    """Main demo function"""
    print("=== Unisis Entity Addition Demo ===")

    sim = Unisis(backend="genesis", device=Device.CPU)
    sim.initialize()
    print("✓ Genesis backend initialized")

    print("\n=== Adding Entities to EntityManager ===")
    ground = sim.add_entity({"type": "plane", "position": [0, 0, 0]})
    print("✓ Added ground entity")

    box1 = sim.add_entity(
        {
            "type": "box",
            "size": [0.1, 0.1, 0.1],
            "position": [0, 0, 2.0],
        }
    )
    print("✓ Added first box entity")

    print("\n=== Opening Scene and Building ===")
    sim.create_scene(
        auto_build=False,
        camera=CameraConfig(
            camera_pos=(0, -3.5, 2.5),
            camera_lookat=(0.0, 0.0, 0.5),
            camera_fov=30,
            res=(960, 640),
            max_FPS=60,
        ),
        sim_options=SimOptionsConfig(dt=0.01),
        show_viewer=True,
    )
    print("✓ Scene opened, Entities loaded")

    sim.build_scene(compile_kernels=True)
    print("✓ Scene built")

    print("\n=== Phase 1: First Box Falling ===")
    for i in range(50):
        sim.step_scene()
        try:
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

    print("\n=== Closing Scene and Adding Second Box ===")
    sim.close_scene(sync_state=True)
    print("✓ Scene closed")

    box2 = sim.add_entity(
        {
            "type": "box",
            "size": [0.1, 0.1, 0.1],
            "position": [0.5, 0, 1.0],
        }
    )
    print("✓ Added second box to EntityManager (position: [0.5, 0, 1.0])")

    for entity in sim.get_entity_manager().get_all_entities():
        print(entity)

    print("\n=== Reopening Scene (with two boxes) ===")
    sim.create_scene(auto_build=False)
    sim.build_scene()
    print("✓ Scene reopened and built, containing two boxes")

    print("\n=== Phase 2: Both Boxes Falling ===")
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

    print("\n=== Final State ===")
    try:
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
