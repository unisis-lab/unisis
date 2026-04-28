"""
Example: generate grasp candidates from mesh geometry and execute one on Franka.

Run with a Genesis-enabled environment, for example:
    uv run python examples/synthesis/API/grasp_engine.py
"""

import genesis as gs
import genesis.utils.geom as gu
import numpy as np
from genesis.vis.keybindings import Key, KeyAction, Keybind

from unisis.synthesis.utils.grasp import (
    GraspContext,
    GraspEngine,
    OBBGraspEngine,
    SurfaceSamplingGraspEngine,
)
from unisis.synthesis.utils.grasp.geometry import (
    extract_entity_trimesh,
    quat_to_rotmat_wxyz,
    to_numpy,
    transform_point,
    transform_quat,
)


def execute_plan_to_pose(
    scene,
    robot,
    end_effector_link,
    target_pos,
    target_quat,
    open_width=0.04,
    num_waypoints=120,
):
    qpos_goal = robot.inverse_kinematics(
        link=end_effector_link,
        pos=target_pos,
        quat=target_quat,
    )
    qpos_goal[-2:] = open_width
    path = robot.plan_path(
        qpos_goal=qpos_goal,
        num_waypoints=num_waypoints,
    )
    for waypoint in path:
        robot.control_dofs_position(waypoint)
        scene.step()
    return qpos_goal


def execute_cartesian_push_to_pose(
    scene,
    robot,
    end_effector_link,
    target_pos,
    target_quat,
    open_width=0.04,
    step_size=0.004,
    settle_steps=6,
):
    current_pos = to_numpy(end_effector_link.get_pos()).reshape(-1)
    current_qpos = to_numpy(robot.get_qpos()).copy()
    target_pos = np.asarray(target_pos, dtype=np.float64)
    target_quat = np.asarray(target_quat, dtype=np.float64)

    travel_dist = np.linalg.norm(target_pos - current_pos)
    num_steps = max(2, int(np.ceil(travel_dist / step_size)))
    qpos_goal = current_qpos.copy()

    for alpha in np.linspace(0.0, 1.0, num_steps + 1)[1:]:
        waypoint_pos = current_pos + alpha * (target_pos - current_pos)
        qpos_goal = robot.inverse_kinematics(
            link=end_effector_link,
            pos=waypoint_pos,
            quat=target_quat,
            init_qpos=qpos_goal,
            max_samples=6,
            max_solver_iters=24,
            damping=0.02,
            max_step_size=0.15,
        )
        qpos_goal[-2:] = open_width
        robot.control_dofs_position(qpos_goal)
        for _ in range(settle_steps):
            scene.step()

    return qpos_goal


def candidate_to_finger_joint(candidate_width):
    return float(np.clip(0.5 * candidate_width + 0.006, 0.005, 0.04))


def grasp_center_to_hand_pose(
    grasp_center_pos,
    grasp_quat,
    hand_to_grasp_center_local,
):
    hand_rotmat = quat_to_rotmat_wxyz(grasp_quat)
    hand_pos = np.asarray(
        grasp_center_pos, dtype=np.float64
    ) - hand_rotmat @ np.asarray(hand_to_grasp_center_local, dtype=np.float64)
    return hand_pos, np.asarray(grasp_quat, dtype=np.float64)


def build_local_grasp_context():
    return GraspContext(
        budget=24,
        object_pos=np.zeros(3, dtype=np.float64),
        object_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        pregrasp_offset=0.08,
        obb_surface_offset=0.012,
        surface_sample_count=200,
        surface_candidate_count=64,
        surface_fixed_width=0.055,
        random_seed=0,
    )


def sync_candidates_to_world(local_candidates, target_object):
    if not local_candidates:
        return []
    if local_candidates[0].metadata.get("coordinate_frame") == "world":
        return list(local_candidates)

    object_pos = to_numpy(target_object.get_pos()).reshape(-1)
    object_quat = to_numpy(target_object.get_quat()).reshape(-1)
    object_rot = quat_to_rotmat_wxyz(object_quat)

    world_candidates = []
    for local_candidate in local_candidates:
        world_candidates.append(
            type(local_candidate)(
                pos=transform_point(object_pos, object_quat, local_candidate.pos),
                rot=transform_quat(object_quat, local_candidate.rot),
                width=local_candidate.width,
                score=local_candidate.score,
                source=local_candidate.source,
                label=local_candidate.label,
                pregrasp_pos=transform_point(
                    object_pos,
                    object_quat,
                    local_candidate.pregrasp_pos,
                ),
                approach_axis=object_rot @ local_candidate.approach_axis,
                closing_axis=object_rot @ local_candidate.closing_axis,
                metadata=dict(local_candidate.metadata),
            )
        )
    return world_candidates


def main():
    gs.init(backend=gs.cpu)

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=0.01),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(3.0, -1.0, 1.5),
            camera_lookat=(0.0, 0.0, 0.5),
            camera_fov=30,
            max_FPS=60,
            enable_default_keybinds=False,
        ),
        show_viewer=True,
        profiling_options=gs.options.ProfilingOptions(show_FPS=False),
    )

    scene.add_entity(gs.morphs.Plane())
    scene.add_entity(
        gs.morphs.Box(
            size=(0.5, 0.8, 0.5),
            pos=(0.5, 0.0, 0.01),
            fixed=True,
        )
    )
    target_object = scene.add_entity(
        gs.morphs.Box(
            size=(0.04, 0.04, 0.10),
            pos=(0.35, 0.0, 0.56),
        ),
        material=gs.materials.Rigid(gravity_compensation=0.0),
    )
    franka = scene.add_entity(
        gs.morphs.MJCF(file="xml/franka_emika_panda/panda.xml"),
    )

    scene.build()

    motors_dof = np.arange(7)
    fingers_dof = np.arange(7, 9)
    franka.set_dofs_kp(
        np.array([4500, 4500, 3500, 3500, 2000, 2000, 2000, 500, 500]),
    )
    franka.set_dofs_kv(
        np.array([450, 450, 350, 350, 200, 200, 200, 10, 10]),
    )
    franka.set_dofs_force_range(
        np.array([-87, -87, -87, -87, -12, -12, -12, -100, -100]),
        np.array([87, 87, 87, 87, 12, 12, 12, 100, 100]),
    )

    end_effector = franka.get_link("hand")
    franka_init_qpos = to_numpy(franka.get_qpos()).copy()
    hand_to_grasp_center_local = np.array([0.0, 0.0, 0.103], dtype=np.float64)
    target_init_pos = np.array([0.35, 0.0, 0.56], dtype=np.float64)
    target_init_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    object_mesh_local = extract_entity_trimesh(target_object, prefer_visual=True)
    grasp_engine = GraspEngine(
        [
            OBBGraspEngine(),
            SurfaceSamplingGraspEngine(),
        ]
    )

    object_move_step = 0.005
    object_rot_step = 0.05
    robot_move_step = 0.003
    robot_rot_step = 0.03
    target_min_z = 0.03
    gripper_open_width = 0.04
    gripper_closed_width = 0.0

    local_candidates = []
    world_candidates = []
    active_grasp_idx = 0
    active_candidate = None
    active_candidate_width = gripper_open_width
    grasp_pos = None
    grasp_quat = None
    pregrasp_pos = None
    hand_grasp_pos = None
    hand_grasp_quat = None
    hand_pregrasp_pos = None
    hand_pregrasp_quat = None
    robot_target_pos = None
    robot_target_quat = None
    cached_qpos_goal = None
    gripper_target_width = gripper_open_width
    ik_dirty = True
    control_mode = "object"
    is_running = True

    grasp_frame = scene.draw_debug_frame(
        T=np.eye(4),
        axis_length=0.10,
        origin_size=0.008,
        axis_radius=0.004,
    )
    pregrasp_frame = scene.draw_debug_frame(
        T=np.eye(4),
        axis_length=0.08,
        origin_size=0.006,
        axis_radius=0.003,
    )
    robot_target_frame = scene.draw_debug_frame(
        T=np.eye(4),
        axis_length=0.08,
        origin_size=0.006,
        axis_radius=0.003,
    )

    def print_active_candidate():
        nonlocal active_candidate
        print("Active grasp candidate:")
        print("  idx =", active_grasp_idx)
        print("  label =", active_candidate.label)
        print("  source =", active_candidate.source)
        print("  score =", active_candidate.score)
        print("  width_total =", active_candidate.width)
        print("  grasp_center_pos =", active_candidate.pos)
        print("  pregrasp_center_pos =", active_candidate.pregrasp_pos)

    def update_robot_target_frame():
        scene.visualizer.context.update_debug_objects(
            (robot_target_frame,),
            (gu.trans_quat_to_T(robot_target_pos, robot_target_quat),),
        )

    def set_robot_target(pos, quat, print_pose=False):
        nonlocal robot_target_pos, robot_target_quat, ik_dirty
        robot_target_pos = np.asarray(pos, dtype=np.float64).copy()
        robot_target_quat = np.asarray(quat, dtype=np.float64).copy()
        ik_dirty = True
        update_robot_target_frame()
        if print_pose:
            print("Robot target:")
            print("  pos =", robot_target_pos)
            print("  quat =", robot_target_quat)

    def sync_grasp_targets_from_current_pose(print_pose=False):
        nonlocal world_candidates, active_candidate, active_candidate_width
        nonlocal grasp_pos, grasp_quat, pregrasp_pos
        nonlocal hand_grasp_pos, hand_grasp_quat, hand_pregrasp_pos, hand_pregrasp_quat
        nonlocal active_grasp_idx

        if not local_candidates:
            raise RuntimeError("No local grasp candidates generated.")

        world_candidates = sync_candidates_to_world(local_candidates, target_object)
        active_grasp_idx %= len(world_candidates)
        active_candidate = world_candidates[active_grasp_idx]
        grasp_pos = active_candidate.pos
        grasp_quat = active_candidate.rot
        pregrasp_pos = active_candidate.pregrasp_pos
        hand_grasp_pos, hand_grasp_quat = grasp_center_to_hand_pose(
            grasp_pos,
            grasp_quat,
            hand_to_grasp_center_local,
        )
        hand_pregrasp_pos, hand_pregrasp_quat = grasp_center_to_hand_pose(
            pregrasp_pos,
            grasp_quat,
            hand_to_grasp_center_local,
        )
        active_candidate_width = candidate_to_finger_joint(active_candidate.width)

        scene.visualizer.context.update_debug_objects(
            (grasp_frame, pregrasp_frame),
            (
                gu.trans_quat_to_T(grasp_pos, grasp_quat),
                gu.trans_quat_to_T(pregrasp_pos, grasp_quat),
            ),
        )
        if print_pose:
            print_active_candidate()

    def refresh_grasp_targets(print_pose=False):
        nonlocal local_candidates
        local_candidates = grasp_engine.run(
            object_mesh_local,
            build_local_grasp_context(),
        )
        if not local_candidates:
            raise RuntimeError("No grasp candidates generated.")
        sync_grasp_targets_from_current_pose(print_pose=print_pose)

    def reset_object():
        target_object.set_pos(target_init_pos)
        target_object.set_quat(target_init_quat)
        refresh_grasp_targets(print_pose=True)

    def reset_robot(print_pose=False):
        nonlocal cached_qpos_goal, ik_dirty, gripper_target_width
        franka.set_qpos(franka_init_qpos)
        cached_qpos_goal = franka_init_qpos.copy()
        gripper_target_width = float(franka_init_qpos[-1])
        current_pos = to_numpy(end_effector.get_pos()).reshape(-1)
        current_quat = to_numpy(end_effector.get_quat()).reshape(-1)
        set_robot_target(current_pos, current_quat, print_pose=print_pose)
        ik_dirty = False

    def reset_scene():
        reset_object()
        reset_robot(print_pose=True)

    def cycle_grasp_candidate():
        nonlocal active_grasp_idx
        active_grasp_idx = (active_grasp_idx + 1) % max(len(world_candidates), 1)
        sync_grasp_targets_from_current_pose(print_pose=True)

    def toggle_control_mode():
        nonlocal control_mode
        control_mode = "robot" if control_mode == "object" else "object"
        print("Current control mode:", control_mode)

    def move_object(delta_xyz):
        next_pos = to_numpy(target_object.get_pos()).reshape(-1) + np.asarray(
            delta_xyz, dtype=np.float64
        )
        next_pos[2] = max(next_pos[2], target_min_z)
        target_object.set_pos(next_pos)
        sync_grasp_targets_from_current_pose(print_pose=False)

    def rotate_object(delta_yaw):
        current_quat = to_numpy(target_object.get_quat()).reshape(-1)
        delta_quat = gu.xyz_to_quat(np.array([0.0, 0.0, delta_yaw], dtype=np.float64))
        next_quat = gu.transform_quat_by_quat(current_quat, delta_quat)
        target_object.set_quat(next_quat)
        sync_grasp_targets_from_current_pose(print_pose=False)

    def move_robot_target(delta_xyz):
        nonlocal ik_dirty
        robot_target_pos[:] += np.asarray(delta_xyz, dtype=np.float64)
        robot_target_pos[2] = max(robot_target_pos[2], 0.02)
        ik_dirty = True
        update_robot_target_frame()

    def rotate_robot_target(delta_yaw):
        nonlocal ik_dirty
        delta_quat = gu.xyz_to_quat(np.array([0.0, 0.0, delta_yaw], dtype=np.float64))
        robot_target_quat[:] = gu.transform_quat_by_quat(robot_target_quat, delta_quat)
        ik_dirty = True
        update_robot_target_frame()

    def move_selected(delta_xyz):
        if control_mode == "object":
            move_object(delta_xyz)
        else:
            scale = robot_move_step / object_move_step
            move_robot_target(np.asarray(delta_xyz, dtype=np.float64) * scale)

    def rotate_selected(delta_yaw):
        if control_mode == "object":
            rotate_object(delta_yaw)
        else:
            scale = robot_rot_step / object_rot_step
            rotate_robot_target(delta_yaw * scale)

    def open_gripper():
        nonlocal gripper_target_width, cached_qpos_goal
        gripper_target_width = max(gripper_open_width, active_candidate_width)
        if cached_qpos_goal is not None:
            cached_qpos_goal[-2:] = gripper_target_width
        franka.control_dofs_position(
            np.array([gripper_target_width, gripper_target_width]),
            fingers_dof,
        )
        print("Gripper target: open", gripper_target_width)

    def open_gripper_for_candidate():
        nonlocal gripper_target_width, cached_qpos_goal
        gripper_target_width = active_candidate_width
        if cached_qpos_goal is not None:
            cached_qpos_goal[-2:] = gripper_target_width
        franka.control_dofs_position(
            np.array([gripper_target_width, gripper_target_width]),
            fingers_dof,
        )
        print("Gripper target: candidate", gripper_target_width)

    def close_gripper():
        nonlocal gripper_target_width, cached_qpos_goal
        gripper_target_width = gripper_closed_width
        if cached_qpos_goal is not None:
            cached_qpos_goal[-2:] = gripper_target_width
        franka.control_dofs_position(
            np.array([gripper_target_width, gripper_target_width]),
            fingers_dof,
        )
        print("Gripper target: close")

    def move_robot_to_pregrasp():
        nonlocal cached_qpos_goal, ik_dirty
        open_gripper_for_candidate()
        set_robot_target(hand_pregrasp_pos, grasp_quat, print_pose=True)
        cached_qpos_goal = execute_plan_to_pose(
            scene=scene,
            robot=franka,
            end_effector_link=end_effector,
            target_pos=hand_pregrasp_pos,
            target_quat=grasp_quat,
            open_width=gripper_target_width,
        )
        ik_dirty = False

    def move_robot_to_grasp():
        nonlocal cached_qpos_goal, ik_dirty
        open_gripper_for_candidate()
        set_robot_target(hand_grasp_pos, grasp_quat, print_pose=True)
        cached_qpos_goal = execute_cartesian_push_to_pose(
            scene=scene,
            robot=franka,
            end_effector_link=end_effector,
            target_pos=hand_grasp_pos,
            target_quat=grasp_quat,
            open_width=gripper_target_width,
        )
        ik_dirty = False

    def stop():
        nonlocal is_running
        is_running = False

    reset_scene()

    scene.viewer.register_keybinds(
        Keybind(
            "move_forward",
            Key.UP,
            KeyAction.HOLD,
            callback=move_selected,
            args=((-object_move_step, 0.0, 0.0),),
        ),
        Keybind(
            "move_back",
            Key.DOWN,
            KeyAction.HOLD,
            callback=move_selected,
            args=((object_move_step, 0.0, 0.0),),
        ),
        Keybind(
            "move_left",
            Key.LEFT,
            KeyAction.HOLD,
            callback=move_selected,
            args=((0.0, -object_move_step, 0.0),),
        ),
        Keybind(
            "move_right",
            Key.RIGHT,
            KeyAction.HOLD,
            callback=move_selected,
            args=((0.0, object_move_step, 0.0),),
        ),
        Keybind(
            "move_up",
            Key.N,
            KeyAction.HOLD,
            callback=move_selected,
            args=((0.0, 0.0, object_move_step),),
        ),
        Keybind(
            "move_down",
            Key.M,
            KeyAction.HOLD,
            callback=move_selected,
            args=((0.0, 0.0, -object_move_step),),
        ),
        Keybind(
            "yaw_ccw",
            Key.J,
            KeyAction.HOLD,
            callback=rotate_selected,
            args=(object_rot_step,),
        ),
        Keybind(
            "yaw_cw",
            Key.K,
            KeyAction.HOLD,
            callback=rotate_selected,
            args=(-object_rot_step,),
        ),
        Keybind(
            "cycle_grasp_candidate",
            Key.T,
            KeyAction.PRESS,
            callback=cycle_grasp_candidate,
        ),
        Keybind(
            "toggle_control_mode",
            Key.Y,
            KeyAction.PRESS,
            callback=toggle_control_mode,
        ),
        Keybind(
            "robot_to_pregrasp",
            Key.P,
            KeyAction.PRESS,
            callback=move_robot_to_pregrasp,
        ),
        Keybind(
            "robot_to_grasp",
            Key.G,
            KeyAction.PRESS,
            callback=move_robot_to_grasp,
        ),
        Keybind(
            "open_gripper",
            Key.O,
            KeyAction.PRESS,
            callback=open_gripper,
        ),
        Keybind(
            "close_gripper",
            Key.C,
            KeyAction.PRESS,
            callback=close_gripper,
        ),
        Keybind(
            "reset_scene",
            Key.R,
            KeyAction.PRESS,
            callback=reset_scene,
        ),
        Keybind(
            "quit",
            Key.ESCAPE,
            KeyAction.PRESS,
            callback=stop,
        ),
    )

    print("Keyboard controls:")
    print("  Y: toggle control mode object / robot")
    print("  Arrow keys: move in plane")
    print("  N / M: move up / down")
    print("  J / K: rotate around Z")
    print("  T: cycle grasp candidates")
    print("  P: move robot to current pregrasp")
    print("  G: move robot to current grasp")
    print("  O / C: open / close gripper")
    print("  R: reset object and robot")
    print("  ESC: quit")

    while is_running:
        sync_grasp_targets_from_current_pose(print_pose=False)
        if ik_dirty or cached_qpos_goal is None:
            cached_qpos_goal = franka.inverse_kinematics(
                link=end_effector,
                pos=robot_target_pos,
                quat=robot_target_quat,
            )
            cached_qpos_goal[-2:] = gripper_target_width
            ik_dirty = False

        franka.control_dofs_position(cached_qpos_goal[:-2], motors_dof)
        scene.step()

    print("Exiting grasp demo.")


if __name__ == "__main__":
    main()
