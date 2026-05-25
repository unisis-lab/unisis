from __future__ import annotations

import unittest

import numpy as np

from unisis.scene.entities.base_entity import BaseEntity
from unisis.synthesis.utils.adapter import (
    GenesisFrankaAdapter,
    GenesisR5aAdapter,
    GenesisRizon4Adapter,
    NewtonFrankaAdapter,
)
from unisis.synthesis.utils.api.scene_queries import (
    get_joint_limit,
    get_joint_state,
    get_link_pose,
    get_object_orientation,
    get_object_pose,
    get_object_position,
    has_collision,
    is_in_contact,
)


class DummyEntity(BaseEntity):
    def _sync_position_to_backend(self, position):
        pass

    def _sync_rotation_to_backend(self, rotation):
        pass

    def _sync_velocity_to_backend(self, velocity):
        pass

    def _sync_links_to_backend(self):
        pass

    def _sync_joints_to_backend(self):
        pass

    def update_from_backend(self) -> None:
        pass

    def _get_links_impl(self):
        return self._config.get("links", [])

    def _get_joints_impl(self):
        return self._config.get("joints", [])


class FakeContactBackend:
    def __init__(self, contacts=None, collision=False):
        self._contacts = contacts
        self._collision = collision

    def get_contacts(self, with_entity=None, exclude_self_contact=False):
        return self._contacts

    def detect_collision(self):
        return self._collision


class FakeEnv:
    def __init__(self, entities):
        self._entities = entities

    def require_entity(self, name):
        return self._entities[name]


class FakeRobotEntity:
    def __init__(self):
        self.qpos = np.array([0, 0, 0, 0, 0, 0, 0, 0.04, 0.04], dtype=np.float64)
        self.last_joint_position_cmd = None
        self.last_joint_force_cmd = None
        self.last_set_qpos = None
        self.last_gains = None
        self.last_force_range = None

    def get_joint_indices(self, joint_names=None):
        if joint_names is None:
            return list(range(9))
        mapping = {
            "joint1": 0,
            "joint2": 1,
            "joint3": 2,
            "joint4": 3,
            "joint5": 4,
            "joint6": 5,
            "joint7": 6,
            "finger_joint1": 7,
            "finger_joint2": 8,
            "fr3_joint1": 0,
            "fr3_joint2": 1,
            "fr3_joint3": 2,
            "fr3_joint4": 3,
            "fr3_joint5": 4,
            "fr3_joint6": 5,
            "fr3_joint7": 6,
            "fr3_finger_joint1": 7,
            "fr3_finger_joint2": 8,
        }
        return [mapping[name] for name in joint_names]

    def set_joint_gains(self, kp, kv, joint_indices_or_names=None):
        self.last_gains = (np.asarray(kp), np.asarray(kv), joint_indices_or_names)

    def set_joint_force_range(self, lower, upper, joint_indices=None):
        self.last_force_range = (
            np.asarray(lower),
            np.asarray(upper),
            joint_indices,
        )

    def set_dofs_position(self, position, joint_indices=None):
        self.last_set_qpos = (np.asarray(position), joint_indices)

    def control_joint_positions(self, q, joint_indices=None):
        q = np.asarray(q, dtype=np.float64).reshape(-1)
        self.last_joint_position_cmd = (q, joint_indices)
        if joint_indices is None:
            self.qpos[: len(q)] = q
        else:
            for i, idx in enumerate(joint_indices):
                self.qpos[idx] = q[i]

    def control_joint_forces(self, f, joint_indices=None):
        self.last_joint_force_cmd = (np.asarray(f, dtype=np.float64), joint_indices)

    def get_dof_positions(self, joint_indices=None):
        if joint_indices is None:
            return self.qpos.copy()
        return self.qpos[np.asarray(joint_indices, dtype=np.int64)]

    def get_link(self, link_name):
        return {"name": link_name}

    def get_link_pose(self, link_name):
        return np.array([0.4, 0.0, 0.3]), np.array([1.0, 0.0, 0.0, 0.0])

    def inverse_kinematics(self, target_pos, ee_link_name, target_quat=None, **kwargs):
        x, y, z = np.asarray(target_pos, dtype=np.float64).reshape(-1)[:3]
        seed = np.asarray(kwargs.get("init_qpos", self.qpos), dtype=np.float64).copy()
        seed[:7] = np.array([x, y, z, x + y, y + z, x + z, x - y], dtype=np.float64)
        return (seed,)


class FakeGenesisLink:
    def __init__(self, name):
        self.name = name

    def get_pos(self):
        return np.array([0.4, 0.0, 0.3], dtype=np.float64)

    def get_quat(self):
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


class FakeGenesisJoint:
    def __init__(self, index):
        self.dofs_idx_local = [index]


class FakeGenesisRobot:
    def __init__(self, joint_names):
        self.joint_names = tuple(joint_names)
        self.qpos = np.zeros(len(self.joint_names), dtype=np.float64)
        self.joints = {
            name: FakeGenesisJoint(index) for index, name in enumerate(self.joint_names)
        }
        self.links = {
            "hand": FakeGenesisLink("hand"),
            "link6": FakeGenesisLink("link6"),
            "flange": FakeGenesisLink("flange"),
            "grav_tcp": FakeGenesisLink("grav_tcp"),
        }
        self.last_kp = None
        self.last_kv = None
        self.last_force_range = None
        self.last_set_qpos = None
        self.last_position_cmd = None
        self.last_force_cmd = None
        self.last_position_velocity_cmd = None
        self.last_plan_goal = None

    @property
    def backend_entity(self):
        return self

    def get_joint(self, name):
        return self.joints.get(name)

    def get_link(self, name):
        return self.links.get(name)

    def get_qpos(self):
        return self.qpos.copy()

    def set_dofs_kp(self, kp, dofs_idx_local):
        self.last_kp = (np.asarray(kp), list(dofs_idx_local))

    def set_dofs_kv(self, kv, dofs_idx_local):
        self.last_kv = (np.asarray(kv), list(dofs_idx_local))

    def set_dofs_force_range(self, lower, upper, dofs_idx_local):
        self.last_force_range = (
            np.asarray(lower),
            np.asarray(upper),
            list(dofs_idx_local),
        )

    def set_dofs_position(self, qpos, indices):
        self.last_set_qpos = (np.asarray(qpos), list(indices))
        self._write_qpos(qpos, indices)

    def control_joint_positions(self, qpos, indices):
        self.last_position_cmd = (np.asarray(qpos), list(indices))
        self._write_qpos(qpos, indices)

    def control_dofs_position(self, qpos, indices):
        self.last_position_cmd = (np.asarray(qpos), list(indices))
        self._write_qpos(qpos, indices)

    def control_dofs_force(self, force, indices):
        self.last_force_cmd = (np.asarray(force), list(indices))

    def control_dofs_position_velocity(self, qpos, qvel, indices):
        self.last_position_velocity_cmd = (
            np.asarray(qpos),
            np.asarray(qvel),
            list(indices),
        )
        self._write_qpos(qpos, indices)

    def inverse_kinematics(self, *, link, pos, quat, max_solver_iters, **kwargs):
        self.last_ik_kwargs = dict(kwargs)
        qpos = np.asarray(kwargs.get("init_qpos", self.qpos), dtype=np.float64).copy()
        target = np.asarray(pos, dtype=np.float64).reshape(-1)
        qpos[: min(3, qpos.shape[0])] = target[: min(3, qpos.shape[0])]
        return qpos

    def plan_path(self, *, qpos_goal, num_waypoints, **kwargs):
        self.last_plan_goal = np.asarray(qpos_goal, dtype=np.float64).copy()
        _ = (num_waypoints, kwargs)
        midpoint = (self.qpos + self.last_plan_goal) * 0.5
        return [midpoint], np.array([True])

    def _write_qpos(self, qpos, indices):
        qpos = np.asarray(qpos, dtype=np.float64).reshape(-1)
        for value_index, joint_index in enumerate(indices):
            self.qpos[joint_index] = qpos[value_index]


class SynthesisUnifiedInterfaceTests(unittest.TestCase):
    def test_scene_queries_use_entity_contracts(self) -> None:
        contacts = {"geom_a": np.array([1]), "valid_mask": np.array([True])}
        cube = DummyEntity(
            "cube",
            "box",
            position=[1.0, 2.0, 3.0],
            rotation=[1.0, 0.0, 0.0, 0.0],
            config={
                "links": [
                    {
                        "index_local": 0,
                        "name": "hand",
                        "position": [0.1, 0.2, 0.3],
                        "rotation": [1.0, 0.0, 0.0, 0.0],
                    }
                ],
                "joints": [
                    {
                        "name": "hinge",
                        "position": 0.25,
                        "velocity": 0.5,
                        "limits": [-1.0, 1.0],
                    }
                ],
            },
            backend_entity=FakeContactBackend(contacts=contacts, collision=True),
        )
        table = DummyEntity(
            "table",
            "box",
            position=[0.0, 0.0, 0.0],
            rotation=[1.0, 0.0, 0.0, 0.0],
            backend_entity=FakeContactBackend(),
        )
        env = FakeEnv({"cube": cube, "table": table})

        pos, quat = get_object_pose(env, "cube")
        self.assertEqual(list(np.asarray(pos)), [1.0, 2.0, 3.0])
        self.assertEqual(list(np.asarray(quat)), [1.0, 0.0, 0.0, 0.0])
        self.assertEqual(
            list(np.asarray(get_object_position(env, "cube"))), [1.0, 2.0, 3.0]
        )
        self.assertEqual(
            list(np.asarray(get_object_orientation(env, "cube"))), [1.0, 0.0, 0.0, 0.0]
        )
        link_pos, _ = get_link_pose(env, "cube", "hand")
        self.assertEqual(list(link_pos), [0.1, 0.2, 0.3])
        joint_state = get_joint_state(env, "cube", "hinge")
        self.assertEqual(joint_state["angle"], 0.25)
        self.assertEqual(joint_state["velocity"], 0.5)
        self.assertEqual(get_joint_limit(env, "cube", "hinge"), (-1.0, 1.0))
        self.assertTrue(has_collision(env, "cube"))
        self.assertTrue(is_in_contact(env, "cube", "table"))

    def test_base_entity_box_trimesh_from_config(self) -> None:
        entity = DummyEntity(
            "box",
            "box",
            position=[0.0, 0.0, 0.5],
            rotation=[1.0, 0.0, 0.0, 0.0],
            config={"size": [1.0, 2.0, 3.0]},
        )
        mesh = entity.get_trimesh()
        extents = np.round(np.asarray(mesh.extents, dtype=np.float64), 6)
        self.assertTrue(np.allclose(extents, [1.0, 2.0, 3.0]))
        self.assertTrue(np.allclose(mesh.centroid, [0.0, 0.0, 0.0]))

    def test_franka_adapter_contract_without_backend_planner(self) -> None:
        robot = FakeRobotEntity()
        with self.assertWarns(DeprecationWarning):
            adapter = NewtonFrankaAdapter(robot)

        adapter.configure_robot()
        self.assertIsNotNone(robot.last_gains)
        self.assertIsNotNone(robot.last_force_range)

        adapter.open_gripper(0.03)
        self.assertEqual(robot.last_joint_position_cmd[1], [7, 8])
        adapter.close_gripper()
        self.assertEqual(robot.last_joint_position_cmd[0].tolist(), [0.0, 0.0])
        adapter.apply_grasp_force([-2.0, -2.0])
        self.assertEqual(robot.last_joint_force_cmd[1], [7, 8])
        adapter.open_gripper(0.035)
        self.assertEqual(robot.last_joint_force_cmd[0].tolist(), [0.0, 0.0])
        self.assertTrue(np.allclose(robot.last_joint_position_cmd[0], [0.035, 0.035]))

        path = adapter.plan_to_pose(
            target_pos=[0.5, 0.1, 0.35],
            target_quat=[1.0, 0.0, 0.0, 0.0],
            open_width=0.02,
            num_waypoints=10,
        )
        self.assertGreater(len(path), 0)
        self.assertEqual(path[-1].shape[0], 9)

        push_path = adapter.cartesian_push_to_pose(
            target_pos=[0.45, 0.0, 0.32],
            target_quat=[1.0, 0.0, 0.0, 0.0],
            open_width=0.02,
        )
        self.assertGreater(len(push_path), 0)

    def test_genesis_franka_adapter_keeps_existing_defaults(self) -> None:
        robot = FakeGenesisRobot(GenesisFrankaAdapter.DEFAULT_JOINT_NAMES)
        adapter = GenesisFrankaAdapter(robot)

        adapter.configure_robot()
        self.assertEqual(robot.last_kp[1], list(range(9)))
        self.assertEqual(robot.last_force_range[2], list(range(9)))
        self.assertTrue(
            np.allclose(
                adapter.get_default_qpos(),
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.04, 0.04],
            )
        )

        adapter.open_gripper(0.03)
        self.assertEqual(robot.last_force_cmd[1], [7, 8])
        self.assertEqual(robot.last_position_cmd[1], [7, 8])
        self.assertTrue(np.allclose(robot.last_position_cmd[0], [0.03, 0.03]))

        path = adapter.plan_to_pose(
            target_pos=[0.5, 0.1, 0.35],
            target_quat=[1.0, 0.0, 0.0, 0.0],
            open_width=0.02,
        )
        self.assertEqual(path[-1].shape[0], 9)
        self.assertTrue(np.allclose(path[-1][-2:], [0.03, 0.03]))

    def test_genesis_r5a_adapter_uses_arm_and_finger_joints(self) -> None:
        robot = FakeGenesisRobot(GenesisR5aAdapter.DEFAULT_JOINT_NAMES)
        adapter = GenesisR5aAdapter(robot)

        self.assertEqual(adapter.get_ee_link_name(), "link6")
        self.assertEqual(adapter.get_motion_joint_indices(), [0, 1, 2, 3, 4, 5])
        self.assertTrue(
            np.allclose(
                adapter.get_hand_to_grasp_center_local(),
                [0.14, 0.0, 0.0],
            )
        )

        adapter.open_gripper(0.025)
        self.assertEqual(robot.last_position_cmd[1], [6, 7])
        self.assertTrue(np.allclose(robot.last_position_cmd[0], [0.025, 0.025]))

        adapter.control_motion_qpos(np.arange(8, dtype=np.float64))
        self.assertEqual(robot.last_position_cmd[1], [0, 1, 2, 3, 4, 5])
        self.assertTrue(np.allclose(robot.last_position_cmd[0], [0, 1, 2, 3, 4, 5]))

        path = adapter.cartesian_push_to_pose(
            target_pos=[0.45, 0.0, 0.32],
            target_quat=[1.0, 0.0, 0.0, 0.0],
            open_width=0.018,
        )
        self.assertGreater(len(path), 0)
        self.assertTrue(np.allclose(path[-1][6:8], [0.025, 0.025]))

    def test_genesis_rizon4_adapter_uses_gn01_gripper(self) -> None:
        robot = FakeGenesisRobot(GenesisRizon4Adapter.DEFAULT_JOINT_NAMES)
        adapter = GenesisRizon4Adapter(robot)

        self.assertEqual(adapter.get_ee_link_name(), "link7")
        self.assertEqual(adapter.get_motion_joint_indices(), list(range(7)))
        self.assertTrue(
            np.allclose(
                adapter.get_hand_to_grasp_center_local(),
                [0.0, 0.0, 0.239],
            )
        )
        self.assertTrue(
            np.allclose(
                adapter.get_default_qpos(),
                [
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.7854,
                    0.7854,
                    -0.7854,
                    0.7854,
                    0.7854,
                    -0.7854,
                ],
            )
        )

        adapter.open_gripper(0.08)
        self.assertEqual(robot.last_position_cmd[1], [7, 8, 9, 10, 11, 12])
        self.assertTrue(
            np.allclose(
                robot.last_position_cmd[0],
                [0.7854, 0.7854, -0.7854, 0.7854, 0.7854, -0.7854],
            )
        )
        adapter.close_gripper()
        self.assertEqual(robot.last_position_cmd[1], [7, 8, 9, 10, 11, 12])
        self.assertTrue(
            np.allclose(
                robot.last_position_cmd[0],
                [-0.155, -0.155, 0.155, -0.155, -0.155, 0.155],
            )
        )

        path = adapter.plan_to_pose(
            target_pos=[0.45, 0.0, 0.32],
            target_quat=[1.0, 0.0, 0.0, 0.0],
            open_width=0.02,
        )
        self.assertEqual(robot.last_ik_kwargs["dofs_idx_local"], list(range(7)))
        self.assertGreater(len(path), 0)
        self.assertEqual(path[-1].shape[0], 13)
        self.assertTrue(
            np.allclose(
                path[-1][-6:],
                [-0.155, -0.155, 0.155, -0.155, -0.155, 0.155],
            )
        )

        actual_genesis_joint_order = (
            "joint1",
            "joint2",
            "joint3",
            "joint4",
            "joint5",
            "joint6",
            "joint7",
            "left_outer_knuckle_joint",
            "left_inner_knuckle_joint",
            "right_outer_knuckle_joint",
            "right_inner_knuckle_joint",
            "finger_width_joint",
            "left_inner_finger_joint",
            "right_inner_finger_joint",
        )
        actual_robot = FakeGenesisRobot(actual_genesis_joint_order)
        actual_adapter = GenesisRizon4Adapter(actual_robot)
        self.assertEqual(actual_adapter.get_motion_joint_indices(), list(range(7)))

        actual_adapter.open_gripper(0.08)
        self.assertEqual(actual_robot.last_position_cmd[1], [7, 8, 12, 9, 10, 13])
        self.assertTrue(
            np.allclose(
                actual_robot.last_position_cmd[0],
                [0.7854, 0.7854, -0.7854, 0.7854, 0.7854, -0.7854],
            )
        )

        actual_path = actual_adapter.plan_to_pose(
            target_pos=[0.45, 0.0, 0.32],
            target_quat=[1.0, 0.0, 0.0, 0.0],
            open_width=0.02,
        )
        self.assertTrue(
            np.allclose(
                actual_path[-1][actual_adapter._require_fingers_dof()],
                [0.7854, 0.7854, -0.7854, 0.7854, 0.7854, -0.7854],
            )
        )


if __name__ == "__main__":
    unittest.main()
