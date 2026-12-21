"""No hardware I/O: verify arming and failure cleanup with a simulated motor bus."""

import unittest
from unittest.mock import Mock, patch

import numpy as np

from unisis.teleop.devices.so101_remote.local_feetech import So101LocalFeetechDriver
from unisis.teleop.devices.so101_remote.protocol import SO101_JOINT_NAMES
from unisis.teleop.devices.so101_remote.sim2real_client import (
    So101JointLimits,
    So101Sim2RealDriver,
    actual_arm_to_sim_q,
)


class LocalFollowerTests(unittest.TestCase):
    def setUp(self):
        self.bus = Mock(is_connected=True, is_calibrated=True)
        self.bus.sync_read.return_value = {name: 0.0 for name in SO101_JOINT_NAMES}
        self.driver = So101LocalFeetechDriver(
            port="mock-only", robot_id="test", closed_rad=0, open_rad=1,
        )
        for patcher in (
            patch("unisis.teleop.devices.so101_remote.local_feetech._load_motor_calibration", return_value={}),
            patch("lerobot.motors.feetech.FeetechMotorsBus", return_value=self.bus),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_calibration_failure_cannot_enable_torque(self):
        self.bus.is_calibrated = False
        self.bus.write_calibration.side_effect = OSError("calibration write failed")
        self.assertIsNone(self.driver.enable())
        self.bus.enable_torque.assert_not_called()
        self.bus.disconnect.assert_called_once_with(disable_torque=True)
        self.assertIn("calibration write failed", self.driver.last_error)
        self.assertFalse(self.driver.enabled)

    def test_calibration_must_verify_after_writing(self):
        self.bus.is_calibrated = False
        self.assertIsNone(self.driver.enable())
        self.bus.write_calibration.assert_called_once()
        self.bus.enable_torque.assert_not_called()
        self.assertIn("verification", self.driver.last_error)

    def test_valid_calibration_and_position_read_precede_torque(self):
        self.bus.is_calibrated = False
        self.bus.write_calibration.side_effect = lambda _: setattr(self.bus, "is_calibrated", True)
        self.assertIsNotNone(self.driver.enable())
        methods = [call[0] for call in self.bus.method_calls]
        self.assertLess(methods.index("disable_torque"), methods.index("write_calibration"))
        self.assertLess(methods.index("sync_read"), methods.index("enable_torque"))
        self.assertTrue(self.driver.enabled)
        self.driver.stop(disable=True)
        self.bus.disconnect.assert_called_once_with(disable_torque=True)

    def test_partial_connection_read_and_torque_failures_release_bus(self):
        for method in ("connect", "sync_read", "enable_torque"):
            with self.subTest(method=method):
                self.bus.reset_mock(side_effect=True)
                self.bus.sync_read.return_value = {name: 0.0 for name in SO101_JOINT_NAMES}
                getattr(self.bus, method).side_effect = OSError("injected startup failure")
                self.assertIsNone(self.driver.enable())
                self.bus.disconnect.assert_called_once_with(disable_torque=True)
                self.assertIsNone(self.driver._bus)
                self.assertFalse(self.driver.enabled)

    def test_failed_disconnect_retains_handle_for_explicit_retry(self):
        self.bus.enable_torque.side_effect = OSError("partial torque activation")
        self.bus.disconnect.side_effect = OSError("USB failure")
        self.assertIsNone(self.driver.enable())
        self.assertIs(self.driver._bus, self.bus)
        self.assertIn("partial torque activation", self.driver.last_error)
        self.assertIn("USB failure", self.driver.last_error)
        self.bus.disconnect.side_effect = None
        self.driver.stop(disable=True)
        self.assertIsNone(self.driver._bus)

    def test_invalid_initial_state_cannot_enable_torque(self):
        self.bus.sync_read.return_value[SO101_JOINT_NAMES[0]] = float("nan")
        self.assertIsNone(self.driver.enable())
        self.bus.enable_torque.assert_not_called()
        self.bus.disconnect.assert_called_once_with(disable_torque=True)

    def test_target_failure_latches_disarmed_and_never_reconnects(self):
        self.assertIsNotNone(self.driver.enable())
        self.bus.sync_write.side_effect = OSError("send failed")
        self.assertFalse(self.driver.maybe_send(np.zeros(5), 0, now_mono=10, force=True))
        self.assertFalse(self.driver.maybe_send(np.zeros(5), 0, now_mono=11, force=True))
        self.assertFalse(self.driver.enabled)
        self.assertEqual(self.bus.connect.call_count, 1)
        self.assertEqual(self.bus.sync_write.call_count, 1)
        self.driver.stop(disable=True)
        self.assertFalse(self.driver.maybe_send(np.zeros(5), 0, now_mono=12, force=True))
        self.assertEqual(self.bus.connect.call_count, 1)


class RemoteFollowerTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock(session=None)
        self.client.state.return_value = {}
        def enable():
            self.client.session = "explicit-session"
            return {}
        self.client.enable.side_effect = enable
        self.driver = So101Sim2RealDriver(self.client, closed_rad=0, open_rad=1)

    def send(self):
        return self.driver.maybe_send(np.zeros(5), 0, now_mono=10, force=True)

    def test_targets_require_explicit_enable(self):
        self.assertFalse(self.send())
        self.client.enable.assert_not_called()
        self.driver.enable()
        self.assertTrue(self.send())
        self.driver.stop()
        self.assertFalse(self.send())
        self.client.enable.assert_called_once()

    def test_rejected_or_failed_send_never_rearms(self):
        for error in (RuntimeError("not enabled; POST /enable"), OSError("network lost")):
            with self.subTest(error=str(error)):
                self.driver.enable()
                self.client.enable.reset_mock()
                self.client.send.reset_mock()
                self.client.send.side_effect = error
                self.assertFalse(self.send())
                self.assertFalse(self.send())
                self.assertFalse(self.driver.enabled)
                self.client.enable.assert_not_called()
                self.client.send.assert_called_once()
                self.driver.stop(disable=True)
                self.client.stop.assert_called_with(disable=True)
                self.client.send.side_effect = None


class TargetValidationTests(unittest.TestCase):
    def limits(self, unit):
        bound = 1 if unit == "rad" else np.rad2deg(1)
        joints = {name: [-bound, bound] for name in SO101_JOINT_NAMES}
        joints["gripper"] = [0, 100]
        return So101JointLimits.from_state({"unit": unit, "limits": {"follower": joints}})

    def test_degree_and_radian_limits_produce_the_same_targets(self):
        payload = {"follower": {"shoulder_pan": 0.5, "shoulder_lift": 2, "gripper": 50}}
        degree = self.limits("deg").clamp_target_arms(payload)
        radians = self.limits("rad").clamp_target_arms(payload)
        self.assertEqual(degree, radians)
        self.assertAlmostEqual(radians["follower"]["shoulder_pan"], 0.5)
        self.assertLess(radians["follower"]["shoulder_lift"], 1)
        actual = {"follower": dict(zip(SO101_JOINT_NAMES, [0.5] * 5 + [50]))}
        arm, grip = actual_arm_to_sim_q(actual, closed_rad=0, open_rad=1, unit="rad")
        np.testing.assert_array_equal(arm, [0.5] * 5)
        self.assertEqual(grip, 0.5)

    def test_bad_targets_never_reach_either_hardware_transport(self):
        bad_targets = [
            ([float("inf"), 0, 0, 0, 0], 0),
            ([float("nan"), 0, 0, 0, 0], 0),
            ([0] * 5, float("inf")),
            ([0] * 6, 0),
            ([0] * 4, 0),
        ]
        for limits in (None, self.limits("deg")):
            for arm, grip in bad_targets:
                for local in (False, True):
                    with self.subTest(local=local, arm=arm, grip=grip, limited=limits is not None):
                        if local:
                            driver = So101LocalFeetechDriver(port="mock", robot_id="test", closed_rad=0, open_rad=1)
                            driver._bus = Mock()
                            send = driver._bus.sync_write
                        else:
                            driver = So101Sim2RealDriver(Mock(session="explicit"), closed_rad=0, open_rad=1)
                            send = driver.client.send
                        driver._enabled = True
                        driver.limits = limits
                        with self.assertLogs(level="ERROR"):
                            self.assertFalse(driver.maybe_send(arm, grip, now_mono=10, force=True))
                        send.assert_not_called()

    def test_policy_actions_require_exact_dimensions_and_finite_values(self):
        import torch

        from unisis.policies.lerobot_async.features import action_tensor_to_so101_dict
        for value in ([0] * 5, [0] * 7, [float("nan")] * 6, [float("inf")] * 6):
            for action in (value, torch.tensor(value)):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    action_tensor_to_so101_dict(action)
        self.assertEqual(len(action_tensor_to_so101_dict(torch.zeros(6))), 6)


if __name__ == "__main__":
    unittest.main()
