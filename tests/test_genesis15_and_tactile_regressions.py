"""Regression tests for Genesis 1.5.0 fixes and cross-backend tactile_fallback."""

from __future__ import annotations

import gc
import importlib.util
import sys
import tempfile
import types
import unittest
import warnings
import weakref
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

HAS_GENESIS = bool(importlib.util.find_spec("genesis"))
HAS_MUJOCO = bool(importlib.util.find_spec("mujoco"))
HAS_NEWTON = bool(importlib.util.find_spec("newton"))
HAS_TRIMESH = bool(importlib.util.find_spec("trimesh"))

ASYM_MJCF_XML = """<mujoco>
  <compiler angle="degree"/>
  <option gravity="0 0 0"/>
  <worldbody>
    <body name="asset_root">
      <freejoint/>
      <geom type="box" size=".02 .01 .03" pos="-.02 .01 .04" mass=".2"/>
      <body name="object" pos=".03 -.02 .07" euler="20 -15 35">
        <geom type="box" size=".025 .04 .015" pos=".018 .013 .012"
              euler="30 10 20" mass=".8"/>
      </body>
    </body>
  </worldbody>
</mujoco>"""

FIXED_ARM_MJCF_XML = """<mujoco>
  <compiler angle="degree"/>
  <option gravity="0 0 0"/>
  <worldbody>
    <body name="base" pos="0 0 0">
      <geom type="box" size=".05 .05 .05" mass="1.0"/>
      <body name="link1" pos="0 0 .1">
        <joint name="j0" type="hinge" axis="0 0 1" range="-180 180"/>
        <geom type="box" size=".02 .02 .05" pos="0 0 .05" mass=".5"/>
        <body name="link2" pos="0 0 .1">
          <joint name="j1" type="hinge" axis="0 1 0" range="-180 180"/>
          <geom type="box" size=".02 .02 .05" pos="0 0 .05" mass=".5"/>
          <body name="link3" pos="0 0 .1">
            <joint name="j2" type="hinge" axis="1 0 0" range="-180 180"/>
            <geom type="box" size=".02 .02 .05" pos="0 0 .05" mass=".5"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>"""


def _assert_quat_close(
    testcase: unittest.TestCase, actual: np.ndarray, expected: np.ndarray, atol: float = 1e-4
) -> None:
    a = np.asarray(actual, dtype=np.float64).reshape(4)
    b = np.asarray(expected, dtype=np.float64).reshape(4)
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    if float(np.dot(a, b)) < 0.0:
        b = -b
    np.testing.assert_allclose(a, b, atol=atol)


def _make_asymmetric_trimesh():
    import trimesh

    b1 = trimesh.creation.box(extents=[0.10, 0.04, 0.02])
    b1.apply_translation([0.07, 0.03, 0.04])
    b2 = trimesh.creation.box(extents=[0.02, 0.08, 0.06])
    b2.apply_translation([0.10, -0.02, 0.06])
    return trimesh.util.concatenate([b1, b2])


def _expected_asym_mjcf_bounds() -> tuple[np.ndarray, np.ndarray]:
    import trimesh

    from unisis.synthesis.engines.grasp.geometry import (
        euler_deg_to_quat_wxyz,
        make_transform,
    )

    g0 = trimesh.creation.box(extents=[0.04, 0.02, 0.06])
    g0.apply_translation([-0.02, 0.01, 0.04])

    t_body = make_transform([0.03, -0.02, 0.07], euler_deg_to_quat_wxyz([20, -15, 35]))
    t_geom = make_transform([0.018, 0.013, 0.012], euler_deg_to_quat_wxyz([30, 10, 20]))
    g1 = trimesh.creation.box(extents=[0.05, 0.08, 0.03])
    g1.apply_transform(t_body @ t_geom)

    merged = trimesh.util.concatenate([g0, g1])
    return merged.bounds[0], merged.bounds[1]


_REALSENSE_SHADOW_HAND_MOD = None


def _load_realsense_shadow_hand_module():
    global _REALSENSE_SHADOW_HAND_MOD
    if _REALSENSE_SHADOW_HAND_MOD is None:
        mod_path = (
            Path(__file__).resolve().parents[1]
            / "examples"
            / "teleop"
            / "realsense"
            / "realsense_shadow_hand_pcb_cylinder.py"
        )
        spec = importlib.util.spec_from_file_location(
            "_test_realsense_shadow_hand_pcb_cylinder", mod_path
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        prev_sys_path = list(sys.path)
        try:
            spec.loader.exec_module(module)
        finally:
            sys.path[:] = prev_sys_path
        _REALSENSE_SHADOW_HAND_MOD = module
    return _REALSENSE_SHADOW_HAND_MOD


@unittest.skipUnless(HAS_GENESIS and HAS_TRIMESH, "requires Genesis and trimesh")
class Genesis15LiveRegressionTests(unittest.TestCase):
    def _make_sim(self):
        from unisis import Unisis
        from unisis.engine.config import Device

        sim = Unisis(backend="genesis", device=Device.CPU, service=None)
        sim.initialize()
        self.addCleanup(sim.close_scene)
        return sim

    def _build_zero_g(self, sim, *, sync_entity_pose: bool = False):
        from unisis.engine.config import SimOptionsConfig

        sim.create_scene(
            auto_build=False,
            show_viewer=False,
            enable_unity_sync=False,
            sim_options=SimOptionsConfig(dt=0.01, gravity=(0.0, 0.0, 0.0)),
        )
        sim.build_scene(sync_entity_pose=sync_entity_pose)

    def test_asymmetric_mesh_and_mjcf_collectors_trimesh_and_pose_sync(self):
        import genesis as gs
        from genesis.utils import geom as gu

        from unisis.engine.data.collectors.state_genesis import GenesisStateCollector
        from unisis.engine.entities.type import TypeRecognizer
        from unisis.synthesis.engines.grasp.geometry import (
            euler_deg_to_quat_wxyz,
            extract_entity_trimesh,
        )

        orig_mesh = _make_asymmetric_trimesh()
        expected_mjcf_min, expected_mjcf_max = _expected_asym_mjcf_bounds()

        with tempfile.TemporaryDirectory() as tmp:
            obj_path = Path(tmp) / "asym.obj"
            orig_mesh.export(str(obj_path))
            xml_path = Path(tmp) / "asym.xml"
            xml_path.write_text(ASYM_MJCF_XML, encoding="utf-8")

            sim = self._make_sim()
            mesh_ent = sim.add_entity(
                {
                    "id": "asym_mesh",
                    "type": "mesh",
                    "file": str(obj_path),
                    "position": [0.3, -0.2, 0.5],
                    "euler": [15.0, 25.0, -35.0],
                }
            )
            mjcf_ent = sim.add_entity(
                {
                    "id": "asym_mjcf",
                    "type": "mjcf",
                    "file": str(xml_path),
                    "position": [-0.4, 0.1, 0.6],
                    "euler": [10.0, -20.0, 40.0],
                    "align": True,
                }
            )
            self._build_zero_g(sim, sync_entity_pose=False)

            scene = sim.get_scene()
            mesh_be = mesh_ent._backend_entity
            mjcf_be = mjcf_ent._backend_entity
            mesh_vg = mesh_be.links[0].vgeoms[0]

            # Sanity check: our mesh genuinely has a non-trivial COM offset (> 5 cm).
            self.assertGreater(float(np.linalg.norm(mesh_vg.init_pos)), 0.05)

            # 1. GenesisStateCollector visual pose for free Mesh matches vg.get_pos/get_quat
            collector = GenesisStateCollector(TypeRecognizer())
            state = collector.collect_state(scene)
            by_idx = {e["idx"]: e for e in state["entities"]}
            mesh_state = by_idx[mesh_be.idx]
            vg_pos = mesh_vg.get_pos().detach().cpu().numpy()
            vg_quat = mesh_vg.get_quat().detach().cpu().numpy()
            np.testing.assert_allclose(mesh_state["position"], vg_pos, atol=1e-5)
            _assert_quat_close(self, mesh_state["rotation"], vg_quat, atol=1e-5)

            # 2. _link_world_pose_tensors composed with vis_geom.init_pos/init_quat == vg.get_pos/get_quat
            for be in (mesh_be, mjcf_be):
                for link in be.links:
                    lp, lq = collector._link_world_pose_tensors(link)
                    lp_arr = np.asarray(lp, dtype=np.float64)
                    lq_arr = np.asarray(lq, dtype=np.float64)
                    for vg in link.vgeoms:
                        comp_p, comp_q = gu.transform_pos_quat_by_trans_quat(
                            np.asarray(vg.init_pos, dtype=np.float64),
                            np.asarray(vg.init_quat, dtype=np.float64),
                            lp_arr,
                            lq_arr,
                        )
                        np.testing.assert_allclose(
                            comp_p, vg.get_pos().detach().cpu().numpy(), atol=1e-5
                        )
                        _assert_quat_close(
                            self, comp_q, vg.get_quat().detach().cpu().numpy(), atol=1e-5
                        )

            # 3. BaseEntity.get_trimesh() and raw extract_entity_trimesh() return authored bounds
            #    (visual + collision) without mutating backend geom.trimesh or emitting deprecation warnings.
            vg_bounds_before = mesh_vg.trimesh.bounds.copy()
            with (
                warnings.catch_warnings(record=True) as caught,
                patch.object(gs.logger, "warning", wraps=gs.logger.warning) as warn_spy,
            ):
                warnings.simplefilter("always")
                t_mesh_wrapped = mesh_ent.get_trimesh(prefer_visual=True)
                t_mesh_raw = extract_entity_trimesh(mesh_be, prefer_visual=True)
                t_mjcf_wrapped = mjcf_ent.get_trimesh(prefer_visual=True)
                t_mjcf_raw = extract_entity_trimesh(mjcf_be, prefer_visual=True)
                t_mjcf_coll_wrapped = mjcf_ent.get_trimesh(prefer_visual=False)
                t_mjcf_coll_raw = extract_entity_trimesh(mjcf_be, prefer_visual=False)

            np.testing.assert_allclose(mesh_vg.trimesh.bounds, vg_bounds_before, atol=0.0)
            dep_warnings = [
                w for w in caught
                if issubclass(w.category, DeprecationWarning) and "get_trimesh" in str(w.message)
            ]
            self.assertEqual(dep_warnings, [])
            for call in warn_spy.call_args_list:
                self.assertNotIn("get_trimesh", str(call))

            np.testing.assert_allclose(t_mesh_wrapped.bounds[0], orig_mesh.bounds[0], atol=1e-4)
            np.testing.assert_allclose(t_mesh_wrapped.bounds[1], orig_mesh.bounds[1], atol=1e-4)
            np.testing.assert_allclose(t_mesh_raw.bounds[0], orig_mesh.bounds[0], atol=1e-4)
            np.testing.assert_allclose(t_mesh_raw.bounds[1], orig_mesh.bounds[1], atol=1e-4)

            np.testing.assert_allclose(t_mjcf_wrapped.bounds[0], expected_mjcf_min, atol=1e-4)
            np.testing.assert_allclose(t_mjcf_wrapped.bounds[1], expected_mjcf_max, atol=1e-4)
            np.testing.assert_allclose(t_mjcf_raw.bounds[0], expected_mjcf_min, atol=1e-4)
            np.testing.assert_allclose(t_mjcf_raw.bounds[1], expected_mjcf_max, atol=1e-4)
            np.testing.assert_allclose(t_mjcf_coll_wrapped.bounds[0], expected_mjcf_min, atol=1e-4)
            np.testing.assert_allclose(t_mjcf_coll_wrapped.bounds[1], expected_mjcf_max, atol=1e-4)
            np.testing.assert_allclose(t_mjcf_coll_raw.bounds[0], expected_mjcf_min, atol=1e-4)
            np.testing.assert_allclose(t_mjcf_coll_raw.bounds[1], expected_mjcf_max, atol=1e-4)

            # 4. GenesisEntity.set_position + set_rotation preserves authored get_pos() (no COM drift)
            target_pos = [0.42, -0.31, 0.73]
            target_quat = euler_deg_to_quat_wxyz([85.0, -40.0, 115.0]).tolist()
            for ent in (mesh_ent, mjcf_ent):
                ent.set_position(target_pos)
                ent.set_rotation(target_quat)
                np.testing.assert_allclose(ent.get_pos(), target_pos, atol=1e-5)
                _assert_quat_close(self, ent.get_quat(), target_quat, atol=1e-5)

            # 5. get_links() returns live poses matching get_link_pose() (including fixed-child fix
            #    and numpy integer link indices).
            links_live = {entry["name"]: entry for entry in mjcf_ent.get_links()}
            for name in ("asset_root", "object"):
                expected_p, expected_q = mjcf_ent.get_link_pose(name)
                np.testing.assert_allclose(
                    links_live[name]["position"],
                    expected_p.detach().cpu().numpy(),
                    atol=1e-5,
                )
                _assert_quat_close(
                    self,
                    links_live[name]["rotation"],
                    expected_q.detach().cpu().numpy(),
                    atol=1e-5,
                )
            p_int, q_int = mjcf_ent.get_link_pose(np.int64(1))
            p_str, q_str = mjcf_ent.get_link_pose("object")
            np.testing.assert_allclose(
                p_int.detach().cpu().numpy(), p_str.detach().cpu().numpy(), atol=1e-6
            )
            _assert_quat_close(
                self, q_int.detach().cpu().numpy(), q_str.detach().cpu().numpy(), atol=1e-6
            )

            # 6. reset_scene() (normal and position-randomized) must NOT clobber free-joint X
            #    or flip free-joint ctrl_mode[0] from FORCE to POSITION, and standalone
            #    save_initial_state() must capture live root pose consistently.
            solver = scene.sim.rigid_solver
            d0 = int(mjcf_be.dof_start)
            ctrl_before = solver.dyn_state.dofs.ctrl_mode.to_numpy()[d0 : d0 + 6, 0].copy()
            mjcf_ent._config["position_random"] = {
                "x": [0.72, 0.72],
                "y": [0.24, 0.24],
                "z": [0.55, 0.55],
            }
            mjcf_ent._config["randomize_on_reset"] = True
            sim.reset_scene()
            np.testing.assert_allclose(mjcf_ent.get_pos(), [0.72, 0.24, 0.55], atol=1e-5)
            ctrl_after = solver.dyn_state.dofs.ctrl_mode.to_numpy()[d0 : d0 + 6, 0]
            np.testing.assert_array_equal(ctrl_after, ctrl_before)

            from unisis.scene.entities.genesis_entity import GenesisEntity

            fresh_wrapper = GenesisEntity("mjcf_fresh", "mjcf", backend_entity=mjcf_be)
            fresh_wrapper.save_initial_state()
            np.testing.assert_allclose(
                fresh_wrapper._initial_position, [0.72, 0.24, 0.55], atol=1e-5
            )

    def test_fixed_base_robot_velocity_sync_live_joints_and_1d_control(self):
        with tempfile.TemporaryDirectory() as tmp:
            arm_xml = Path(tmp) / "arm.xml"
            arm_xml.write_text(FIXED_ARM_MJCF_XML, encoding="utf-8")

            sim = self._make_sim()
            robot = sim.add_entity(
                {"id": "arm", "type": "mjcf", "file": str(arm_xml), "fixed": True}
            )
            self._build_zero_g(sim, sync_entity_pose=False)

            be = robot._backend_entity
            expected_vel = np.array([0.5, -0.4, 0.3], dtype=np.float64)
            be.set_dofs_velocity(expected_vel)

            # Must NOT overwrite revolute joint velocities on a fixed-base robot.
            robot.set_velocity([0.0, 0.0, 0.0])
            actual_vel = be.get_dofs_velocity().detach().cpu().numpy()
            np.testing.assert_allclose(actual_vel, expected_vel, atol=1e-5)

            # 1D control_joint_positions and control_joint_forces succeed directly.
            robot.control_joint_positions([0.1, -0.2, 0.3])
            robot.control_joint_forces([0.5, -0.5, 0.2])

            # update_from_backend() is lightweight (does not eagerly loop links/joints).
            with (
                patch.object(robot, "_update_links_from_backend") as upd_links,
                patch.object(robot, "_update_joints_from_backend") as upd_joints,
            ):
                robot.update_from_backend()
                upd_links.assert_not_called()
                upd_joints.assert_not_called()

            # get_joints() reads live values (not stale cache) in one batched call.
            new_q = np.array([0.25, -0.15, 0.40], dtype=np.float64)
            be.set_dofs_position(new_q)
            joints_live = {j["name"]: j for j in robot.get_joints()}
            for name, expected in zip(("j0", "j1", "j2"), new_q):
                self.assertAlmostEqual(joints_live[name]["position"], float(expected), places=5)

            # save_initial_state() + restore_initial_state() + sync_to_backend() still restores joints.
            robot.save_initial_state()
            be.set_dofs_position(np.array([-0.5, 0.6, -0.7], dtype=np.float64))
            robot.restore_initial_state()
            robot.sync_to_backend()
            restored_q = be.get_dofs_position().detach().cpu().numpy()
            np.testing.assert_allclose(restored_q, new_q, atol=1e-5)

    def test_clear_residual_state_force_handler_and_spring_drag_live(self):
        import genesis as gs

        from unisis.engine.commands.handler.force import ForceHandler
        from unisis.engine.interaction.spring_drag import (
            apply_spring_drag_force,
            begin_spring_drag_session,
        )

        with tempfile.TemporaryDirectory() as tmp:
            xml_path = Path(tmp) / "asym.xml"
            xml_path.write_text(ASYM_MJCF_XML, encoding="utf-8")

            sim = self._make_sim()
            ent = sim.add_entity(
                {
                    "id": "body",
                    "type": "mjcf",
                    "file": str(xml_path),
                    "position": [0.0, 0.0, 0.5],
                    "align": True,
                }
            )
            self._build_zero_g(sim, sync_entity_pose=False)

            scene = sim.get_scene()
            be = ent._backend_entity
            link = be.links[0]
            solver = scene.sim.rigid_solver

            # 1. clear_scene_residual_state zeros forces applied via apply_links_external_wrench.
            solver.apply_links_external_wrench(
                force=np.array([[30.0, -15.0, 10.0]], dtype=np.float64),
                torque=np.array([[1.0, 2.0, -1.0]], dtype=np.float64),
                links_idx=[link.idx],
                envs_idx=None,
                ref=gs.link_ref_frame.link_COM,
                local=False,
            )
            self.assertGreater(
                float(np.abs(solver.dyn_state.links.cfrc_input_vel.to_numpy()).max()), 1.0
            )
            sim._backend.clear_scene_residual_state(scene)
            np.testing.assert_allclose(
                solver.dyn_state.links.cfrc_input_vel.to_numpy(), 0.0, atol=1e-8
            )
            np.testing.assert_allclose(
                solver.dyn_state.links.cfrc_input_ang.to_numpy(), 0.0, atol=1e-8
            )
            scene.step()
            np.testing.assert_allclose(
                link.get_vel().detach().cpu().numpy(), [0.0, 0.0, 0.0], atol=1e-6
            )

            # 2. ForceHandler succeeds on live Genesis 1.5.0 rigid body and accelerates it in +X.
            # (Step scene directly since Unisis.step clears external forces before running Unity commands.)
            handler = ForceHandler()
            ok = handler.handle(
                {"entity_idx": be.idx, "force": [1.0, 0.0, 0.0], "magnitude": 25.0},
                {"scene": scene, "entity_map": {be.idx: be}},
            )
            self.assertTrue(ok)
            scene.step()
            vel_after_force = link.get_vel().detach().cpu().numpy()
            self.assertGreater(float(vel_after_force[0]), 0.05)

            # Reset velocity & residual force before testing spring drag.
            sim._backend.clear_scene_residual_state(scene)
            be.zero_all_dofs_velocity()

            # 3. spring_drag begin + apply succeeds on live Genesis 1.5.0 body without torque doubling.
            link_pos_int = link.get_pos(relative=False).detach().cpu().numpy()
            link_quat_int = link.get_quat(relative=False).detach().cpu().numpy()
            com_local = solver.get_links_COM(link.idx, None).detach().cpu().numpy()[..., 0, :]
            from genesis.utils import geom as gu

            com_world = gu.transform_by_trans_quat(com_local, link_pos_int, link_quat_int)
            hit_world = com_world + np.array([0.04, 0.03, -0.02], dtype=np.float64)
            session = begin_spring_drag_session(
                be,
                scene,
                link_idx_local=0,
                hit_point_genesis=hit_world,
                surface_normal_genesis=np.array([0.0, 0.0, 1.0], dtype=np.float64),
                spring_const=400.0,
            )
            self.assertIsNotNone(session)
            control_pt = hit_world + np.array([0.05, -0.02, 0.03], dtype=np.float64)
            applied = apply_spring_drag_force(link, session, control_pt, dt=0.01)
            self.assertTrue(applied)

            cfrc_vel = solver.dyn_state.links.cfrc_input_vel.to_numpy()[link.idx, 0]
            cfrc_ang = solver.dyn_state.links.cfrc_input_ang.to_numpy()[link.idx, 0]
            self.assertTrue(np.isfinite(cfrc_vel).all() and np.isfinite(cfrc_ang).all())
            self.assertGreater(float(np.linalg.norm(cfrc_vel)), 0.1)

            # Verify no double-counting: Genesis negates external force into cfrc_input_vel/ang
            # (atomic_sub), so -cfrc_input_vel is the applied linear force. Applying that same
            # linear force at hit_world with torque=None must produce the exact same cfrc_input_ang.
            applied_force = -cfrc_vel.copy()
            applied_ang = cfrc_ang.copy()
            solver.clear_external_force()
            link.apply_external_wrench(
                force=applied_force,
                torque=None,
                pos=hit_world,
                local=False,
            )
            ref_ang = solver.dyn_state.links.cfrc_input_ang.to_numpy()[link.idx, 0]
            np.testing.assert_allclose(applied_ang, ref_ang, atol=1e-4)

            # Step physics with spring drag active and confirm the grabbed point moves toward control point.
            scene.step()
            vel_after_drag = link.get_vel(relative=False).detach().cpu().numpy()
            ang_after_drag = link.get_ang().detach().cpu().numpy()
            self.assertTrue(
                np.isfinite(vel_after_drag).all() and np.isfinite(ang_after_drag).all()
            )
            vel_at_hit = vel_after_drag + np.cross(
                ang_after_drag, hit_world - link_pos_int
            )
            self.assertGreater(float(np.dot(vel_at_hit, control_pt - hit_world)), 0.0)

    def test_spring_drag_batched_rotated_inertia_and_env_isolation(self):
        from unisis.engine.interaction.spring_drag import (
            apply_spring_drag_force,
            begin_spring_drag_session,
        )

        rot_xml = """<mujoco>
          <compiler angle="degree"/>
          <option gravity="0 0 0"/>
          <worldbody>
            <body name="root" pos="0 0 0.5">
              <freejoint/>
              <inertial pos="0.05 -0.03 0.02" quat="0.8 0.3 -0.4 0.331662"
                        mass="1.5" diaginertia="0.02 0.03 0.04"/>
              <geom type="box" size=".05 .05 .05" mass="0"/>
            </body>
          </worldbody>
        </mujoco>"""

        with tempfile.TemporaryDirectory() as tmp:
            xml_path = Path(tmp) / "rot_inertia.xml"
            xml_path.write_text(rot_xml, encoding="utf-8")

            sim = self._make_sim()
            ent = sim.add_entity(
                {"id": "rot_body", "type": "mjcf", "file": str(xml_path), "align": False}
            )
            from unisis.engine.config import RigidOptionsConfig, SimOptionsConfig

            sim.create_scene(
                auto_build=False,
                show_viewer=False,
                enable_unity_sync=False,
                sim_options=SimOptionsConfig(dt=0.01, gravity=(0.0, 0.0, 0.0)),
                rigid_options=RigidOptionsConfig(batch_links_info=True),
            )
            # Pre-build get_pos()/get_joints() must not trigger Genesis assert_built errors.
            pre_joints = ent.get_joints()
            self.assertEqual(len(pre_joints), 1)
            np.testing.assert_allclose(ent.get_pos(), [0.0, 0.0, 0.0], atol=1e-6)

            sim.build_scene(sync_entity_pose=False, n_envs=2, env_spacing=(2.0, 2.0))
            scene = sim.get_scene()
            be = ent._backend_entity
            link = be.links[0]
            solver = scene.sim.rigid_solver

            self.assertTrue(solver.is_links_info_batched)
            env_off = np.asarray(scene.envs_offset[1], dtype=np.float64)
            hit_env_local = np.array([0.04, 0.02, 0.53], dtype=np.float64)
            hit_world = hit_env_local + env_off
            ctrl_world = hit_world + np.array([0.05, -0.03, 0.02], dtype=np.float64)

            session = begin_spring_drag_session(
                be,
                scene,
                link_idx_local=0,
                hit_point_genesis=hit_world,
                surface_normal_genesis=np.array([0.0, 0.0, 1.0], dtype=np.float64),
                spring_const=300.0,
                envs_idx=1,
            )
            self.assertIsNotNone(session)
            self.assertTrue(
                apply_spring_drag_force(link, session, ctrl_world, dt=0.01, envs_idx=1)
            )

            # Env 0 must remain untouched; env 1 torque must match pure force at hit_env_local.
            cfrc_vel_e0 = solver.dyn_state.links.cfrc_input_vel.to_numpy()[link.idx, 0]
            cfrc_vel_e1 = solver.dyn_state.links.cfrc_input_vel.to_numpy()[link.idx, 1].copy()
            cfrc_ang_e1 = solver.dyn_state.links.cfrc_input_ang.to_numpy()[link.idx, 1].copy()
            np.testing.assert_allclose(cfrc_vel_e0, 0.0, atol=1e-8)
            self.assertGreater(float(np.linalg.norm(cfrc_vel_e1)), 0.1)

            solver.clear_external_force()
            link.apply_external_wrench(
                force=-cfrc_vel_e1,
                torque=None,
                envs_idx=1,
                pos=hit_env_local,
                local=False,
            )
            ref_ang_e1 = solver.dyn_state.links.cfrc_input_ang.to_numpy()[link.idx, 1]
            np.testing.assert_allclose(cfrc_ang_e1, ref_ang_e1, atol=1e-4)

    def test_realsense_example_pre_step_world_force_survives_unisis_step(self):
        mod = _load_realsense_shadow_hand_module()
        sim = self._make_sim()
        box = sim.add_entity(
            {
                "id": "forced_box",
                "type": "box",
                "size": [0.1, 0.1, 0.1],
                "position": [0.0, 0.0, 0.5],
                "density": 1000.0,
            }
        )
        self._build_zero_g(sim, sync_entity_pose=False)
        link = box._backend_entity.links[0]
        mass = float(link.get_mass())

        # Queue two forces before Unisis.step(); caller mutation afterwards must not affect queue.
        f1 = np.array([20.0, 0.0, 0.0], dtype=np.float64)
        mod._apply_entity_world_force(sim, box, f1)
        f1[:] = 0.0
        mod._apply_entity_world_force(sim, box, np.array([10.0, 0.0, 0.0]))
        mod._apply_entity_world_force(sim, box, np.array([np.nan, 0.0, 0.0]))

        flush_cbs = [
            cb for cb in sim._before_step_callbacks if cb is mod._flush_pending_wrenches
        ]
        self.assertEqual(len(flush_cbs), 1)
        self.assertEqual(len(sim._pending_example_wrenches), 2)

        # Unisis.step() calls clear_scene_residual_state() before _before_step_callbacks,
        # so queued wrenches must still accelerate the body by (F_total / mass) * dt.
        sim.step()
        self.assertEqual(sim._pending_example_wrenches, [])
        vel_1 = link.get_vel().detach().cpu().numpy()
        expected_vx = (30.0 / mass) * 0.01
        np.testing.assert_allclose(vel_1, [expected_vx, 0.0, 0.0], rtol=5e-2, atol=1e-3)

        # Stepping again without queuing a force must not re-apply the previous force.
        sim.step()
        vel_2 = link.get_vel().detach().cpu().numpy()
        np.testing.assert_allclose(vel_2, vel_1, atol=1e-4)

        # Resetting after queuing a force must discard the pending wrench before the next step.
        mod._apply_entity_world_force(sim, box, np.array([0.0, 40.0, 0.0]))
        self.assertEqual(len(sim._pending_example_wrenches), 1)
        sim.reset_scene()
        self.assertEqual(sim._pending_example_wrenches, [])
        sim.step()
        vel_after_reset = link.get_vel().detach().cpu().numpy()
        np.testing.assert_allclose(vel_after_reset, [0.0, 0.0, 0.0], atol=1e-5)

        # Clearing step/reset callback lists must re-register cleanly on next queued force.
        sim._before_step_callbacks.clear()
        sim._reset_callbacks.clear()
        mod._apply_entity_world_force(sim, box, np.array([0.0, 0.0, 15.0]))
        self.assertIn(mod._flush_pending_wrenches, sim._before_step_callbacks)
        self.assertEqual(len(sim._reset_callbacks), 1)
        sim.step()
        vel_after_rereg = link.get_vel().detach().cpu().numpy()
        np.testing.assert_allclose(
            vel_after_rereg, [0.0, 0.0, (15.0 / mass) * 0.01], rtol=5e-2, atol=1e-3
        )

        # Closing and recreating the scene must drop unstepped wrenches from scene 1,
        # not pin the closed scene in memory, and still flush fresh wrenches on scene 2.
        mod._apply_entity_world_force(sim, box, np.array([50.0, 0.0, 0.0]))
        scene1_ref = weakref.ref(sim.get_scene())
        del link
        sim.close_scene()
        gc.collect()
        self.assertIsNone(scene1_ref())

        pad_l = sim.add_entity(
            {
                "id": "pad_left",
                "type": "box",
                "size": list(mod.GRIPPER_PAD_SIZE),
                "position": [-0.14, 0.0, 0.5],
                "density": 2000.0,
            }
        )
        pad_r = sim.add_entity(
            {
                "id": "pad_right",
                "type": "box",
                "size": list(mod.GRIPPER_PAD_SIZE),
                "position": [0.14, 0.0, 0.5],
                "density": 2000.0,
            }
        )
        self._build_zero_g(sim, sync_entity_pose=False)
        box_link2 = box._backend_entity.links[0]
        sim.step()
        np.testing.assert_allclose(
            box_link2.get_vel().detach().cpu().numpy(), [0.0, 0.0, 0.0], atol=1e-5
        )

        # Dual-pad inward squeeze queues opposing world forces that survive Unisis.step().
        squeezed = mod.apply_inward_squeeze_forces(
            sim, {"left": pad_l, "right": pad_r}, box, force_n=50.0
        )
        self.assertTrue(squeezed)
        sim.step()
        vel_l = pad_l._backend_entity.links[0].get_vel().detach().cpu().numpy()
        vel_r = pad_r._backend_entity.links[0].get_vel().detach().cpu().numpy()
        self.assertGreater(float(vel_l[0]), 0.1)
        self.assertLess(float(vel_r[0]), -0.1)


class GenesisUnitRegressionTests(unittest.TestCase):
    """Unit regression tests for Genesis entity, state collector, and force helpers."""

    def test_sync_velocity_mock_without_joints_still_sets_dofs_012(self):
        from unisis.scene.entities.genesis_entity import GenesisEntity

        be = MagicMock(spec=["set_dofs_velocity", "n_dofs"])
        be.n_dofs = 6
        fake_gs = types.SimpleNamespace(
            engine=types.SimpleNamespace(entities=types.SimpleNamespace(RigidEntity=object))
        )
        with patch.dict(
            "sys.modules",
            {
                "genesis": fake_gs,
                "genesis.engine": fake_gs.engine,
                "genesis.engine.entities": fake_gs.engine.entities,
            },
        ):
            ent = GenesisEntity("free_mock", "box", backend_entity=be)
        ent.set_velocity([1.0, 2.0, 3.0])
        be.set_dofs_velocity.assert_called_once_with(
            [1.0, 2.0, 3.0], dofs_idx_local=[0, 1, 2]
        )

        # Numpy-array dofs_idx_local on a 6-DOF free joint must not raise array-truthiness ValueError.
        be_arr = MagicMock(spec=["set_dofs_velocity", "n_dofs", "joints"])
        be_arr.n_dofs = 6
        be_arr.joints = [
            types.SimpleNamespace(n_dofs=6, dofs_idx_local=np.array([0, 1, 2, 3, 4, 5]))
        ]
        with patch.dict(
            "sys.modules",
            {
                "genesis": fake_gs,
                "genesis.engine": fake_gs.engine,
                "genesis.engine.entities": fake_gs.engine.entities,
            },
        ):
            ent_arr = GenesisEntity("free_arr", "box", backend_entity=be_arr)
        ent_arr.set_velocity([0.5, -0.5, 1.0])
        be_arr.set_dofs_velocity.assert_called_once()
        np.testing.assert_allclose(
            be_arr.set_dofs_velocity.call_args.args[0], [0.5, -0.5, 1.0, 0.0, 0.0, 0.0]
        )
        self.assertEqual(
            be_arr.set_dofs_velocity.call_args.kwargs["dofs_idx_local"], [0, 1, 2, 3, 4, 5]
        )

    def test_state_collector_pose_to_list_shapes(self):
        from unisis.engine.data.collectors.state_genesis import GenesisStateCollector

        self.assertEqual(
            GenesisStateCollector._pose_to_list(np.zeros((2, 1, 3)), 3),
            [0.0, 0.0, 0.0],
        )
        self.assertIsNone(GenesisStateCollector._pose_to_list(np.array(1.0), 3))

    def test_clear_scene_residual_state_calls_clear_external_force(self):
        from unisis.engine.genesis_engine import GenesisEngine

        eng = GenesisEngine()
        solver = MagicMock(spec=["clear_external_force"])
        scene = types.SimpleNamespace(
            sim=types.SimpleNamespace(rigid_solver=solver), entities=[]
        )
        eng.clear_scene_residual_state(scene)
        solver.clear_external_force.assert_called_once()

    def test_realsense_example_world_force_queue_and_stale_scene(self):
        mod = _load_realsense_shadow_hand_module()

        class _FakeSim:
            def __init__(self, scene):
                self._scene = scene
                self.before_cbs = []
                self.reset_cbs = []

            def get_scene(self):
                return self._scene

            def register_step_callback(self, when, cb):
                assert when == "before"
                self.before_cbs.append(cb)

            def register_reset_callback(self, cb):
                self.reset_cbs.append(cb)

        fake_ref = object()
        fake_gs = types.SimpleNamespace(
            link_ref_frame=types.SimpleNamespace(link_COM=fake_ref)
        )
        solver_a = MagicMock(spec=["apply_links_external_wrench"])
        scene_a = types.SimpleNamespace(
            sim=types.SimpleNamespace(rigid_solver=solver_a)
        )
        fake_sim = _FakeSim(scene_a)
        ent = types.SimpleNamespace(
            _backend_entity=types.SimpleNamespace(links=[types.SimpleNamespace(idx=5)])
        )
        bad_ent = types.SimpleNamespace(
            _backend_entity=types.SimpleNamespace(links=[types.SimpleNamespace(idx=-1)])
        )

        # Invalid link index and non-finite forces are ignored.
        mod._apply_entity_world_force(fake_sim, bad_ent, np.array([1.0, 2.0, 3.0]))
        mod._apply_entity_world_force(fake_sim, ent, np.array([np.inf, 0.0, 0.0]))
        self.assertEqual(fake_sim.before_cbs, [])

        # Two queued forces register once and flush via apply_links_external_wrench.
        with patch.dict("sys.modules", {"genesis": fake_gs}):
            mod._apply_entity_world_force(fake_sim, ent, np.array([10.0, 0.0, 0.0]))
            mod._apply_entity_world_force(fake_sim, ent, np.array([5.0, -2.0, 0.0]))
            self.assertEqual(len(fake_sim.before_cbs), 1)
            fake_sim.before_cbs[0](fake_sim, 0)
            self.assertEqual(solver_a.apply_links_external_wrench.call_count, 2)
            first_kw = solver_a.apply_links_external_wrench.call_args_list[0].kwargs
            second_kw = solver_a.apply_links_external_wrench.call_args_list[1].kwargs
            np.testing.assert_allclose(first_kw["force"], [[10.0, 0.0, 0.0]], atol=1e-6)
            np.testing.assert_allclose(second_kw["force"], [[5.0, -2.0, 0.0]], atol=1e-6)
            for kwargs in (first_kw, second_kw):
                self.assertEqual(kwargs["links_idx"], [5])
                self.assertIs(kwargs["ref"], fake_ref)
                self.assertFalse(kwargs["local"])

            # Stale wrench queued on scene_a is dropped if the scene changes before flush.
            solver_b = MagicMock(spec=["apply_links_external_wrench"])
            scene_b = types.SimpleNamespace(
                sim=types.SimpleNamespace(rigid_solver=solver_b)
            )
            mod._apply_entity_world_force(fake_sim, ent, np.array([0.0, 0.0, 9.0]))
            fake_sim._scene = scene_b
            fake_sim.before_cbs[0](fake_sim, 1)
            solver_b.apply_links_external_wrench.assert_not_called()
            self.assertEqual(fake_sim._pending_example_wrenches, [])
            self.assertIsNone(fake_sim._pending_example_wrenches_scene)

            # Unbuilt scene skips applying wrenches and drains queue.
            solver_unbuilt = MagicMock(spec=["apply_links_external_wrench"])
            scene_unbuilt = types.SimpleNamespace(
                is_built=False,
                sim=types.SimpleNamespace(rigid_solver=solver_unbuilt),
            )
            fake_sim._scene = scene_unbuilt
            mod._apply_entity_world_force(fake_sim, ent, np.array([0.0, 5.0, 0.0]))
            fake_sim.before_cbs[0](fake_sim, 2)
            solver_unbuilt.apply_links_external_wrench.assert_not_called()
            self.assertEqual(fake_sim._pending_example_wrenches, [])

        # Reset callback clears pending wrenches and does not form a reference cycle on sim.
        fake_sim._scene = scene_a
        mod._apply_entity_world_force(fake_sim, ent, np.array([1.0, 0.0, 0.0]))
        self.assertEqual(len(fake_sim.reset_cbs), 1)
        fake_sim.reset_cbs[0]()
        self.assertEqual(fake_sim._pending_example_wrenches, [])
        self.assertIsNone(fake_sim._pending_example_wrenches_scene)

        fake_sim_ref = weakref.ref(fake_sim)
        del fake_sim
        self.assertIsNone(fake_sim_ref())


class CrossBackendTactileFallbackTests(unittest.TestCase):
    @staticmethod
    def _tactile_scene_doc() -> dict:
        return {
            "schema": "unisis.validation/v1",
            "entities": [
                {"id": "ground", "type": "plane"},
                {
                    "id": "probe_box",
                    "type": "box",
                    "size": [0.1, 0.1, 0.1],
                    "position": [0.0, 0.0, 0.2],
                },
            ],
            "sensors": [
                {
                    "entity_id": "probe_box",
                    "alias": "pad",
                    "config": {
                        "type": "tactile",
                        "link": "probe_box",
                        "layout": "grid_on_plane",
                        "grid_nx": 2,
                        "grid_ny": 2,
                        "grid_dx": 0.01,
                        "grid_dy": 0.01,
                    },
                }
            ],
            "create_scene": {"show_viewer": False, "enable_unity_sync": False},
        }

    def _assert_materialize_warns_and_steps(self, backend: str) -> None:
        from unisis import Unisis
        from unisis.engine.config import Device
        from unisis.validation.scene import materialize_scene
        from unisis.validation.spec import SceneSpec

        sim = Unisis(backend=backend, device=Device.CPU, service=None)
        sim.initialize()
        self.addCleanup(sim.close_scene)

        spec = SceneSpec(raw=self._tactile_scene_doc())
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            entities, aliases = materialize_scene(
                sim,
                spec,
                show_viewer=False,
                enable_unity_sync=False,
                tactile_fallback=True,
            )

        self.assertIn("probe_box", entities)
        self.assertEqual(aliases, {})
        tactile_warns = [
            w for w in caught
            if issubclass(w.category, UserWarning) and "tactile" in str(w.message).lower()
        ]
        self.assertTrue(tactile_warns, f"Expected tactile UserWarning on {backend}, got {caught}")
        for w in tactile_warns:
            self.assertNotIn("Genesis build has no ElastomerDisplacement", str(w.message))
        sim.step()

    @unittest.skipUnless(HAS_MUJOCO, "requires MuJoCo")
    def test_materialize_scene_tactile_fallback_mujoco(self):
        self._assert_materialize_warns_and_steps("mujoco")

    @unittest.skipUnless(HAS_MUJOCO, "requires MuJoCo")
    def test_materialize_scene_tactile_fallback_false_still_raises_mujoco(self):
        from unisis import Unisis
        from unisis.engine.config import Device
        from unisis.validation.scene import materialize_scene
        from unisis.validation.spec import SceneSpec

        sim = Unisis(backend="mujoco", device=Device.CPU, service=None)
        sim.initialize()
        self.addCleanup(sim.close_scene)
        with self.assertRaises(RuntimeError):
            materialize_scene(
                sim,
                SceneSpec(raw=self._tactile_scene_doc()),
                show_viewer=False,
                enable_unity_sync=False,
                tactile_fallback=False,
            )

    @unittest.skipUnless(HAS_MUJOCO, "requires MuJoCo")
    def test_base_env_load_scene_yaml_tactile_fallback_mujoco(self):
        import yaml

        from unisis.engine.config import Device
        from unisis.synthesis.env.base_env import BaseEnvConfig, UnisisBaseEnv

        with tempfile.TemporaryDirectory() as tmp:
            yaml_path = Path(tmp) / "tactile_scene.yaml"
            yaml_path.write_text(yaml.safe_dump(self._tactile_scene_doc()), encoding="utf-8")

            env = UnisisBaseEnv(
                BaseEnvConfig(
                    backend="mujoco",
                    device=Device.CPU,
                    show_viewer=False,
                    enable_unity_sync=False,
                    tactile_fallback=True,
                )
            )
            self.addCleanup(env.sim.close_scene)

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                entities, handles = env.load_scene_from_yaml(yaml_path)

            self.assertIn("probe_box", entities)
            self.assertEqual(handles, {})
            tactile_warns = [
                w for w in caught
                if issubclass(w.category, UserWarning) and "tactile" in str(w.message).lower()
            ]
            self.assertTrue(tactile_warns, f"Expected tactile UserWarning, got {caught}")
            for w in tactile_warns:
                self.assertNotIn("Genesis build has no ElastomerDisplacement", str(w.message))
            env.sim.step()

    @unittest.skipUnless(HAS_NEWTON, "requires Newton")
    def test_materialize_scene_tactile_fallback_newton(self):
        self._assert_materialize_warns_and_steps("newton")


class Genesis17CompatibilityRegressionTests(unittest.TestCase):
    """Regression tests for Genesis 1.7.0 sensors, motion planner, and checkpoint APIs."""

    @staticmethod
    def _make_zero_g_genesis_sim(testcase: unittest.TestCase):
        from unisis import Unisis
        from unisis.engine.config import Device

        sim = Unisis(backend="genesis", device=Device.CPU, service=None)
        sim.initialize()
        testcase.addCleanup(sim.close_scene)
        return sim

    @unittest.skipUnless(HAS_GENESIS, "requires Genesis")
    def test_live_genesis17_sensors_and_shadow_without_deprecation_warnings(self):
        import genesis as gs

        from unisis.engine.config import SimOptionsConfig

        sim = self._make_zero_g_genesis_sim(self)
        probe_ent = sim.add_entity(
            {
                "id": "probe_body",
                "type": "box",
                "size": [0.1, 0.1, 0.1],
                "position": [0.0, 0.0, 0.2],
                "fixed": True,
            }
        )
        sim.add_entity(
            {
                "id": "target_box",
                "type": "box",
                "size": [0.08, 0.08, 0.08],
                "position": [0.0, 0.0, 0.35],
            }
        )
        sim.create_scene(
            auto_build=False,
            show_viewer=False,
            enable_unity_sync=False,
            sim_options=SimOptionsConfig(dt=0.01, gravity=(0.0, 0.0, 0.0)),
        )
        link_name = probe_ent.get_links()[0]["name"]

        with (
            warnings.catch_warnings(record=True) as caught,
            patch.object(gs.logger, "warning", wraps=gs.logger.warning) as warn_spy,
        ):
            warnings.simplefilter("always")
            cam_sensor = sim.add_entity_sensor(
                probe_ent,
                {
                    "type": "camera",
                    "link": link_name,
                    "res": (64, 64),
                    "pos": (0.0, -0.3, 0.1),
                    "lookat": (0.0, 0.0, 0.2),
                    "shadow": False,
                },
            )
            contact_sensor = sim.add_entity_sensor(
                probe_ent,
                {
                    "type": "tactile",
                    "mode": "contact",
                    "link": link_name,
                    "layout": "grid_on_plane",
                    "nx": 2,
                    "ny": 2,
                },
            )
            elastomer_sensor = sim.add_entity_sensor(
                probe_ent,
                {
                    "type": "tactile",
                    "mode": "elastomer",
                    "link": link_name,
                    "layout": "grid_on_plane",
                    "nx": 2,
                    "ny": 2,
                    "n_sample_points": 64,
                },
            )
            sim.build_scene(sync_entity_pose=False)
            sim.step()
            cam_out = sim.get_sensor_output(cam_sensor)
            contact_out = sim.get_sensor_output(contact_sensor)
            elastomer_out = sim.get_sensor_output(elastomer_sensor)

        self.assertIsNotNone(cam_out["rgb"])
        self.assertEqual(tuple(cam_out["rgb"].shape), (64, 64, 3))
        self.assertEqual(contact_out["n_probes"], 4)
        self.assertEqual(tuple(contact_out["displacement"].shape), (4, 3))
        self.assertTrue(np.isfinite(contact_out["displacement"]).all())
        self.assertEqual(elastomer_out["n_probes"], 4)
        self.assertEqual(tuple(elastomer_out["displacement"].shape), (4, 3))
        self.assertTrue(np.isfinite(elastomer_out["displacement"]).all())

        forbidden = ("entity_idx", "link_idx_local", "Raw link indices")
        for w in caught:
            msg = str(w.message)
            for token in forbidden:
                self.assertNotIn(token, msg, f"Unexpected deprecation warning: {msg}")
        for call in warn_spy.call_args_list:
            msg = str(call)
            for token in forbidden:
                self.assertNotIn(token, msg, f"Unexpected Genesis warning: {msg}")

    def test_attached_proxy_and_adapter_plan_path_17(self):
        from unisis.synthesis.adapters.genesis_adapter import (
            GenesisAdapter,
            _PlanningAttachedEntityProxy,
        )

        # Multi-link MJCF prop: root has no geoms, single child link owns collision geoms.
        empty_root = types.SimpleNamespace(idx=10, geoms=[])
        geom_child = types.SimpleNamespace(idx=11, geoms=[object()])
        mjcf_prop = types.SimpleNamespace(
            links=[empty_root, geom_child], base_link_idx=0, geom_start=2, geom_end=3
        )
        proxy = _PlanningAttachedEntityProxy(mjcf_prop)
        self.assertEqual(proxy.links, [geom_child])

        # Root already owns geoms -> keep root.
        solid_root = types.SimpleNamespace(idx=20, geoms=[object()])
        other_child = types.SimpleNamespace(idx=21, geoms=[])
        solid_prop = types.SimpleNamespace(
            links=[solid_root, other_child], base_link_idx=0, geom_start=4, geom_end=5
        )
        self.assertEqual(_PlanningAttachedEntityProxy(solid_prop).links, [solid_root])

        # Genesis 1.7 PlannerPath API (no max_nodes / smooth_path / return_valid_mask).
        calls_17 = []

        class _Robot17:
            def get_qpos(self):
                return np.zeros(3, dtype=np.float64)

            def get_link(self, name):
                return types.SimpleNamespace(
                    name=name,
                    get_pos=lambda: np.zeros(3),
                    get_quat=lambda: np.array([1.0, 0.0, 0.0, 0.0]),
                )

            def inverse_kinematics(self, **kwargs):
                del kwargs
                return np.array([0.1, 0.2, 0.3], dtype=np.float64)

            def plan_path(
                self,
                qpos_goal=None,
                qpos_start=None,
                num_waypoints=None,
                max_retry=4,
                safety_margin=0.0,
                ignore_collision=False,
                envs_idx=None,
                *,
                ee_link_name=None,
                with_entity=None,
            ):
                calls_17.append(
                    {
                        "qpos_goal": qpos_goal,
                        "num_waypoints": num_waypoints,
                        "max_retry": max_retry,
                        "ee_link_name": ee_link_name,
                        "with_entity": with_entity,
                    }
                )
                return types.SimpleNamespace(
                    qpos=np.array([[0.0, 0.0, 0.0], [0.1, 0.2, 0.3]]),
                    is_valid=np.array(True),
                )

        robot17 = _Robot17()
        adapter17 = GenesisAdapter(
            types.SimpleNamespace(backend_entity=robot17),
            ee_link_name="ee",
            joint_names=("j0", "j1", "j2"),
        )
        waypoints = adapter17.plan_to_pose(
            target_pos=[0.1, 0.0, 0.2],
            target_quat=[1.0, 0.0, 0.0, 0.0],
            open_width=0.04,
            num_waypoints=8,
        )
        self.assertEqual(len(calls_17), 1)
        self.assertEqual(calls_17[0]["num_waypoints"], 8)
        self.assertEqual(len(waypoints), 2)
        np.testing.assert_allclose(waypoints[-1], [0.1, 0.2, 0.3])

        # When Genesis 1.7 plan_path raises, fall back directly to IK without a duplicate retry.
        fail_calls = []

        class _FailingRobot17(_Robot17):
            def plan_path(
                self,
                qpos_goal=None,
                num_waypoints=None,
                max_retry=4,
                *,
                ee_link_name=None,
                with_entity=None,
            ):
                fail_calls.append(qpos_goal)
                raise RuntimeError("planner failed")

        adapter_fail = GenesisAdapter(
            types.SimpleNamespace(backend_entity=_FailingRobot17()),
            ee_link_name="ee",
            joint_names=("j0", "j1", "j2"),
        )
        fallback_waypoints = adapter_fail.plan_to_pose(
            target_pos=[0.05, 0.0, 0.0],
            target_quat=[1.0, 0.0, 0.0, 0.0],
            open_width=0.04,
            num_waypoints=4,
        )
        self.assertEqual(len(fail_calls), 1)
        self.assertGreaterEqual(len(fallback_waypoints), 1)

    @unittest.skipUnless(HAS_GENESIS, "requires Genesis")
    def test_live_genesis17_plan_path_and_checkpoint_roundtrip(self):
        from unisis.engine.config import SimOptionsConfig
        from unisis.synthesis.adapters.genesis_adapter import GenesisAdapter

        with tempfile.TemporaryDirectory() as tmp:
            # 1. Live Genesis 1.7 plan_to_pose on fixed-base arm
            arm_xml = Path(tmp) / "arm.xml"
            arm_xml.write_text(FIXED_ARM_MJCF_XML, encoding="utf-8")

            sim = self._make_zero_g_genesis_sim(self)
            arm = sim.add_entity(
                {"id": "arm", "type": "mjcf", "file": str(arm_xml), "fixed": True}
            )
            sim.create_scene(
                auto_build=False,
                show_viewer=False,
                enable_unity_sync=False,
                sim_options=SimOptionsConfig(dt=0.01, gravity=(0.0, 0.0, 0.0)),
            )
            sim.build_scene(sync_entity_pose=False)
            adapter = GenesisAdapter(
                arm,
                ee_link_name="link3",
                joint_names=("j0", "j1", "j2"),
                joint_kp=(100.0, 100.0, 100.0),
                joint_kv=(10.0, 10.0, 10.0),
                force_lower=(-50.0, -50.0, -50.0),
                force_upper=(50.0, 50.0, 50.0),
                default_qpos=(0.0, 0.0, 0.0),
            )
            ee_pos, ee_quat = adapter.get_ee_pose()
            waypoints = adapter.plan_to_pose(
                target_pos=ee_pos + np.array([0.02, 0.02, -0.02]),
                target_quat=ee_quat,
                open_width=0.04,
                num_waypoints=10,
            )
            self.assertGreaterEqual(len(waypoints), 2)
            for wp in waypoints:
                self.assertEqual(wp.shape, (3,))
                self.assertTrue(np.isfinite(wp).all())

            # 2. Live Genesis 1.7 save_checkpoint + in-place load_checkpoint round-trip
            sim.close_scene()
            sim2 = self._make_zero_g_genesis_sim(self)
            box = sim2.add_entity(
                {
                    "id": "falling_box",
                    "type": "box",
                    "size": [0.1, 0.1, 0.1],
                    "position": [0.0, 0.0, 1.0],
                }
            )
            sim2.create_scene(
                auto_build=False,
                show_viewer=False,
                enable_unity_sync=False,
                sim_options=SimOptionsConfig(dt=0.01, gravity=(0.0, 0.0, -9.81)),
            )
            sim2.build_scene(sync_entity_pose=False)
            scene2 = sim2.get_scene()
            for _ in range(5):
                sim2.step()
            pos_at_5 = np.asarray(box.get_pos(), dtype=np.float64).copy()
            ckpt_path = Path(tmp) / "step5.gstraj"
            sim2._backend.save_checkpoint(scene2, ckpt_path)
            for _ in range(15):
                sim2.step()
            pos_at_20 = np.asarray(box.get_pos(), dtype=np.float64).copy()
            self.assertLess(float(pos_at_20[2]), float(pos_at_5[2]) - 0.05)
            restored_step = sim2._backend.load_checkpoint(scene2, ckpt_path)
            self.assertEqual(restored_step, 5)
            np.testing.assert_allclose(box.get_pos(), pos_at_5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
