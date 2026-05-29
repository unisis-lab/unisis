from __future__ import annotations

"""Test the contact API by inserting a screw into a screw rack scene."""

import argparse
from dataclasses import dataclass

from unisis.engine.config import CameraConfig, RigidOptionsConfig, SimOptionsConfig
from unisis.synthesis.utils import (
    BaseEnvConfig,
    GenesisFrankaAdapter,
    UnisisBaseEnv,
    close_gripper,
    grasp_object,
    move_relative_pose,
    move_to_contact,
    open_gripper,
)


@dataclass(slots=True)
class ScrewSceneSimConfig:
    # Genesis SimOptions defaults
    # 全局仿真步长（秒）。越小通常越稳定，但速度越慢。
    dt: float = 0.001
    # 每次 scene.step() 内部拆分的物理子步数。接触密集时增大通常更稳。
    substeps: int | None = 4
    # 可微仿真使用的本地 substep 缓存窗口。普通刚体仿真一般保持 None。
    substeps_local: int | None = None
    # 全局重力向量。
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    # 内置地面的高度。
    floor_height: float | None = 0.0
    # 是否启用可微仿真。普通刚体操作任务一般保持 False。
    requires_grad: bool | None = False

    # Genesis RigidOptions defaults
    # 仅刚体求解器使用的 dt 覆盖值。None 表示继承 SimOptions.dt。
    rigid_dt: float | None = None
    # 仅刚体求解器使用的重力覆盖值。None 表示继承 SimOptions.gravity。
    rigid_gravity: tuple[float, float, float] | None = None
    # 刚体积分器。approximate_implicitfast 是 Genesis 默认值，通常也是不错的起点。
    integrator: str | None = "approximate_implicitfast"
    # Genesis 为刚体实体缓存的 IK target 数量上限。
    IK_max_targets: int | None = 6
    # 约束求解器类型。像这种接触/装配任务里，Newton 通常是较稳的默认选项。
    constraint_solver: str | None = "Newton"
    # 主约束求解迭代次数。接触或关节约束收敛不够时可适当增大。
    iterations: int = 50
    # 约束求解内部 line search 的迭代次数。
    ls_iterations: int = 50
    # line search 的接受容差。
    ls_tolerance: float | None = 1e-2
    # 主求解后的额外防滑迭代。抓取任务常有帮助，但会更慢。
    noslip_iterations: int = 0
    # 防滑后处理的收敛容差。
    noslip_tolerance: float | None = 1e-6
    # 越小约束越“硬”，通常能减小穿透，但也可能更难稳定。
    constraint_timeconst: float = 0.002
    # 主约束求解器的收敛容差。
    tolerance: float = 1e-6
    # 刚体碰撞检测总开关。
    enable_collision: bool | None = True
    # 是否启用模型里的关节限位约束。
    enable_joint_limit: bool | None = True
    # 是否启用每个刚体实体内部的自碰撞。
    enable_self_collision: bool | None = True
    # 默认姿态/中立姿态下已经存在的碰撞是否也保留。
    enable_neutral_collision: bool | None = False
    # 相邻父子 link 是否允许碰撞。
    enable_adjacent_collision: bool | None = False
    # 是否禁用所有刚体约束。一般只在调试时使用。
    disable_constraint: bool | None = False
    # 广相碰撞对数量上限。拥挤场景里可增大，避免漏掉部分碰撞对。
    max_collision_pairs: int | None = 150
    # Genesis 内部广相缓冲倍率。
    multiplier_collision_broad_phase: int | None = 8
    # 面向批处理/异构场景的 link 信息批化开关。单场景脚本通常保持 False。
    batch_links_info: bool | None = False
    # 面向批处理/异构场景的 joint 信息批化开关。
    batch_joints_info: bool | None = False
    # 面向批处理/异构场景的 dof 信息批化开关。
    batch_dofs_info: bool | None = False
    # 是否利用约束系统的稀疏结构来求解。
    sparse_solve: bool | None = False
    # 是否把互不相干的接触岛拆开分别求解，以提升性能。
    use_contact_island: bool | None = False
    # 碰撞检测是否使用 GJK 替代 MPR。通常更稳，但会更慢。
    use_gjk_collision: bool | None = None
    # 是否启用 box-box 的专用碰撞检测路径。
    box_box_detection: bool | None = False
    # 是否允许静止/稳定下来的物体进入休眠以节省计算。
    use_hibernation: bool | None = False
    # 触发休眠的速度阈值。
    hibernation_thresh_vel: float | None = 1e-3
    # 触发休眠的加速度阈值。
    hibernation_thresh_acc: float | None = 1e-2
    # 运行时动态约束的容量上限，比如吸附类约束。
    max_dynamic_constraints: int | None = 8
    # 每对物体保留多个接触点，通常能提升面接触稳定性。
    enable_multi_contact: bool | None = True
    # 某些 MuJoCo 风格行为的兼容开关，通常保持 False。
    enable_mujoco_compatibility: bool | None = False
    # line search 实现选择。None 表示让 Genesis 自动选。
    prefer_parallel_linesearch: bool | None = None
    # 广相遍历策略，比如 "SAP" 或 "ALL_VS_ALL"。None 表示让 Genesis 自动选。
    broadphase_traversal: str | None = None


SIM_CONFIG = ScrewSceneSimConfig()


class ScrewSceneEnv(UnisisBaseEnv):
    def setup_robots(self) -> None:
        self.add_robot(
            {
                "id": "franka",
                "type": "mjcf",
                "file": "xml/franka_emika_panda/panda.xml",
                "position": [0.0, 0.0, 0.0],
            },
            adapter_cls=GenesisFrankaAdapter,
            adapter_kwargs={
                "default_qpos": [
                    0.0,
                    -0.161,
                    0.0,
                    -2.444,
                    0.0,
                    2.227,
                    0.785,
                    0.04,
                    0.04,
                ]
            },
        )

    def setup_entities(self) -> None:
        self.add_entity(
            {
                "id": "table",
                "type": "box",
                "size": [0.5, 0.8, 0.2],
                "position": [0.5, 0.0, 0.11],
                "surface_color": [0.35, 0.55, 0.85],
            }
        )
        self.add_entity(
            {
                "id": "screw",
                "type": "mesh",
                "file": "assets/mesh_resource/screw/screw-M8-30.obj",
                "position": [0.45, -0.1, 0.25],
                "euler": [0, 0, 90],
                "scale": 0.001,
                "surface_color": [0.72, 0.74, 0.78],
                "decimate": False,
                "convexify": False,
            }
        )
        self.add_entity(
            {
                "id": "rack",
                "type": "mesh",
                "file": "assets/mesh_resource/screw/桌置螺丝架.obj",
                "position": [0.55, 0.3, 0.25],
                "euler": [90, 0, 0],
                "scale": 0.001,
                "surface_color": [0.12, 0.12, 0.15],
                "decimate": False,
                "convexify": False,
            }
        )

    def create_scene(self, auto_build: bool = True) -> None:
        if not self._initialized:
            self.initialize()
        if self.config.auto_add_ground:
            self.add_ground()

        self.setup_robots()
        self.setup_entities()

        self.sim.create_scene(
            auto_build=False,
            camera=CameraConfig(
                camera_pos=self.config.camera_pos,
                camera_lookat=self.config.camera_lookat,
                camera_fov=self.config.camera_fov,
                max_FPS=self.config.max_fps,
            ),
            sim_options=SimOptionsConfig(
                dt=SIM_CONFIG.dt,
                gravity=SIM_CONFIG.gravity,
                substeps=SIM_CONFIG.substeps,
                substeps_local=SIM_CONFIG.substeps_local,
                floor_height=SIM_CONFIG.floor_height,
                requires_grad=SIM_CONFIG.requires_grad,
            ),
            rigid_options=RigidOptionsConfig(
                iterations=SIM_CONFIG.iterations,
                ls_iterations=SIM_CONFIG.ls_iterations,
                noslip_iterations=SIM_CONFIG.noslip_iterations,
                constraint_timeconst=SIM_CONFIG.constraint_timeconst,
                tolerance=SIM_CONFIG.tolerance,
                dt=SIM_CONFIG.rigid_dt,
                gravity=SIM_CONFIG.rigid_gravity,
                integrator=SIM_CONFIG.integrator,
                IK_max_targets=SIM_CONFIG.IK_max_targets,
                constraint_solver=SIM_CONFIG.constraint_solver,
                enable_collision=SIM_CONFIG.enable_collision,
                enable_joint_limit=SIM_CONFIG.enable_joint_limit,
                enable_self_collision=SIM_CONFIG.enable_self_collision,
                enable_neutral_collision=SIM_CONFIG.enable_neutral_collision,
                enable_adjacent_collision=SIM_CONFIG.enable_adjacent_collision,
                disable_constraint=SIM_CONFIG.disable_constraint,
                max_collision_pairs=SIM_CONFIG.max_collision_pairs,
                multiplier_collision_broad_phase=SIM_CONFIG.multiplier_collision_broad_phase,
                batch_links_info=SIM_CONFIG.batch_links_info,
                batch_joints_info=SIM_CONFIG.batch_joints_info,
                batch_dofs_info=SIM_CONFIG.batch_dofs_info,
                ls_tolerance=SIM_CONFIG.ls_tolerance,
                noslip_tolerance=SIM_CONFIG.noslip_tolerance,
                sparse_solve=SIM_CONFIG.sparse_solve,
                use_contact_island=SIM_CONFIG.use_contact_island,
                use_gjk_collision=SIM_CONFIG.use_gjk_collision,
                box_box_detection=SIM_CONFIG.box_box_detection,
                use_hibernation=SIM_CONFIG.use_hibernation,
                hibernation_thresh_vel=SIM_CONFIG.hibernation_thresh_vel,
                hibernation_thresh_acc=SIM_CONFIG.hibernation_thresh_acc,
                max_dynamic_constraints=SIM_CONFIG.max_dynamic_constraints,
                enable_multi_contact=SIM_CONFIG.enable_multi_contact,
                enable_mujoco_compatibility=SIM_CONFIG.enable_mujoco_compatibility,
                prefer_parallel_linesearch=SIM_CONFIG.prefer_parallel_linesearch,
                broadphase_traversal=SIM_CONFIG.broadphase_traversal,
            ),
            show_viewer=self.config.show_viewer,
            enable_unity_sync=self.config.enable_unity_sync,
        )
        self._recording_camera_handle = self._try_add_recording_camera()
        self._scene_created = True
        self._step_dt_seconds = float(SIM_CONFIG.dt)

        if auto_build:
            self.build_scene()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test screw-to-rack contact using the synthesis contact API."
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without the Genesis viewer.",
    )
    args = parser.parse_args()

    env = ScrewSceneEnv(
        BaseEnvConfig(
            backend="genesis",
            show_viewer=not args.headless,
            auto_add_ground=True,
            dt=SIM_CONFIG.dt,
        )
    )
    try:
        env.create_scene(auto_build=True)
        # env.start_recording()
        env.step(200)
        grasp_object(
            env,
            "screw",
            grasp_kwargs={
                "grasp_engine": {
                    "world_center_up": {
                        "init": {},
                        "context": {"world_top_inset": 0.0},
                    },
                },
            },
        )
        close_gripper(env)
        move_relative_pose(
            env,
            grasped_object_name="screw",
            position=(0, 0, 0.1),
        )
        move_to_contact(
            env,
            grasped_object_name="screw",
            target_object_name="rack",
            contact_mode="axis_to_hole",
            target_shape_engine={"screw_rack_hole": {"hole_index": 2}},
            max_approach_distance=0.08,
            contact_kwargs={"contact_end": "down"},
            # debug_set_object_contact_pose=True,
        )
        open_gripper(env)
        move_relative_pose(
            env,
            grasped_object_name="screw",
            position=(0, 0, 0.1),
        )
        # env.stop_recording("output/screw_to_rack_contact.mp4")
        env.step(1000)
    finally:
        env.close()


if __name__ == "__main__":
    main()
