import argparse

import genesis as gs
import numpy as np

from unisis import Unisis
from unisis.scene.entities import GenesisEntity

GenesisEntity.USE_SET_POS_FUNCTION = True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--vis", action="store_true", default=True)
    args = parser.parse_args()

    ########################## init ##########################
    sim = Unisis(backend="genesis")
    sim.initialize(backend=gs.gpu, precision="32")
    ########################## entities ##########################
    sim.add_entity(
        {
            "type": "plane",
        }
    )
    franka_entity = sim.add_entity(
        {
            "type": "mjcf",
            "file": "xml/franka_emika_panda/panda.xml",
        }
    )

    ########################## create a scene ##########################
    sim.create_scene(
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(3, -1, 1.5),
            camera_lookat=(0.0, 0.0, 0.5),
            camera_fov=30,
            res=(960, 640),
            max_FPS=60,
        ),
        sim_options=gs.options.SimOptions(
            dt=0.01,
        ),
        rigid_options=gs.options.RigidOptions(
            box_box_detection=True,
        ),
        show_viewer=args.vis,
    )

    # Get backend entity for robot control
    franka = sim.get_scene_manager().get_backend_entity(franka_entity.id)

    ########################## build ##########################

    motors_dof = np.arange(7)
    fingers_dof = np.arange(7, 9)
    qpos = np.array(
        [-1.0124, 1.5559, 1.3662, -1.6878, -1.5799, 1.7757, 1.4602, 0.04, 0.04]
    )
    franka.set_qpos(qpos)
    sim.step_scene()

    end_effector = franka.get_link("hand")
    qpos = franka.inverse_kinematics(
        link=end_effector,
        pos=np.array([0.65, 0.0, 0.135]),
        quat=np.array([0, 1, 0, 0]),
    )

    franka.control_dofs_position(qpos[:-2], motors_dof)

    # hold
    for i in range(100):
        print("hold", i)
        sim.step_scene()

    sim.close_scene(sync_state=True)

    sim.add_entity(
        {
            "type": "box",
            "size": [0.04, 0.04, 0.04],
            "position": [0.65, 0.0, 0.02],
        }
    )
    sim.create_scene(auto_build=True)
    franka = sim.get_scene_manager().get_backend_entity(franka_entity.id)
    end_effector = franka.get_link("hand")

    # hold
    for i in range(100):
        print("hold", i)
        sim.step_scene()

    # grasp
    finder_pos = -0.0
    for i in range(100):
        print("grasp", i)
        franka.control_dofs_position(qpos[:-2], motors_dof)
        franka.control_dofs_position(np.array([finder_pos, finder_pos]), fingers_dof)
        sim.step_scene()

    # lift
    qpos = franka.inverse_kinematics(
        link=end_effector,
        pos=np.array([0.65, 0.0, 0.3]),
        quat=np.array([0, 1, 0, 0]),
    )
    for i in range(200):
        print("lift", i)
        franka.control_dofs_position(qpos[:-2], motors_dof)
        franka.control_dofs_position(np.array([finder_pos, finder_pos]), fingers_dof)
        sim.step_scene()

    sim.close_scene()


if __name__ == "__main__":
    main()
