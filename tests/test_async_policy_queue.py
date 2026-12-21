"""Action consumers and chunk aggregation share one stable, synchronized queue."""

import threading
import unittest
from unittest.mock import patch

import numpy as np

from unisis.policies.lerobot_async.client import (
    AsyncPolicyClient,
    AsyncPolicyClientConfig,
)
from unisis.policies.lerobot_async.runtime import legacy_runtime_available

if legacy_runtime_available():
    from lerobot.async_inference.helpers import TimedAction


@unittest.skipUnless(legacy_runtime_available(), "Run in profiles/lerobot-async (LeRobot 0.6.1 gRPC)")
class AsyncPolicyQueueTests(unittest.TestCase):
    def setUp(self):
        self.client = AsyncPolicyClient(AsyncPolicyClientConfig(
            server_address="localhost:1", pretrained_name_or_path="unused",
        ))
        # Exercise queue concurrency without opening a policy-server session.
        self.client._shutdown.clear()
        self.addCleanup(self.client.stop)

    def action(self, step, value):
        return TimedAction(timestamp=0, timestep=step, action=np.full(6, value))

    def waiting_consumer(self):
        waiting = threading.Event()
        result = []
        original_wait = self.client._action_ready.wait

        def wait(timeout=None):
            waiting.set()
            return original_wait(timeout)

        patched = patch.object(self.client._action_ready, "wait", side_effect=wait)
        patched.start()
        self.addCleanup(patched.stop)
        thread = threading.Thread(
            target=lambda: result.append(self.client.get_action(block=True)), daemon=True,
        )
        thread.start()
        self.assertTrue(waiting.wait(2), "consumer did not enter wait")
        return thread, result

    def test_chunk_wakes_an_already_waiting_consumer(self):
        queue = self.client._action_queue
        thread, result = self.waiting_consumer()
        self.client._aggregate_action_queues([self.action(0, 3)])
        thread.join(2)
        self.assertFalse(thread.is_alive())
        np.testing.assert_array_equal(result[0], np.full(6, 3))
        self.assertIs(self.client._action_queue, queue)
        self.assertEqual(self.client.queue_size(), 0)

    def test_stop_wakes_a_consumer_without_a_timeout(self):
        thread, result = self.waiting_consumer()
        self.client.stop()
        thread.join(2)
        self.assertFalse(thread.is_alive())
        self.assertEqual(result, [None])

    def test_empty_poll_and_timeout(self):
        self.assertIsNone(self.client.get_action())
        self.assertIsNone(self.client.get_action(block=True, timeout=0.01))
        self.assertFalse(self.client.actions_available())

    def test_overlap_aggregation_and_consumed_steps(self):
        self.client._aggregate_fn = lambda old, new: (old + new) / 2
        self.client._aggregate_action_queues([self.action(0, 0), self.action(1, 2)])
        self.assertFalse(self.client.ready_to_send_observation())
        self.client.get_action()
        self.assertTrue(self.client.ready_to_send_observation())
        self.client._aggregate_action_queues([
            self.action(0, 99), self.action(1, 4), self.action(2, 6),
        ])
        self.assertEqual(self.client.queue_size(), 2)
        np.testing.assert_array_equal(self.client.get_action(), np.full(6, 3))
        np.testing.assert_array_equal(self.client.get_action(), np.full(6, 6))
        self.assertIsNone(self.client.get_action())

    def test_consumed_step_is_marked_before_conversion_outside_lock(self):
        action = self.action(0, 0)
        self.client._aggregate_action_queues([action])
        converting, release = threading.Event(), threading.Event()

        def slow_read():
            converting.set()
            if not release.wait(2):
                raise AssertionError("conversion was not released")
            return np.zeros(6)

        result = []
        with patch.object(action, "get_action", side_effect=slow_read):
            thread = threading.Thread(target=lambda: result.append(self.client.get_action()), daemon=True)
            thread.start()
            try:
                self.assertTrue(converting.wait(2))
                self.client._aggregate_action_queues([self.action(0, 99), self.action(1, 1)])
            finally:
                release.set()
                thread.join(2)
        self.assertFalse(thread.is_alive())
        np.testing.assert_array_equal(result[0], np.zeros(6))
        self.assertEqual(self.client.queue_size(), 1)
        np.testing.assert_array_equal(self.client.get_action(), np.ones(6))

    def test_non_overlapping_later_chunk_preserves_unconsumed_steps(self):
        self.client._aggregate_action_queues([self.action(i, float(i)) for i in range(5)])
        np.testing.assert_array_equal(self.client.get_action(), np.zeros(6))
        # Steps 1..4 remain queued; arriving chunk [4, 5, 6] must keep 1..3 in order.
        self.client._aggregate_action_queues([self.action(4, 40.0), self.action(5, 50.0)])
        got = [int(self.client.get_action()[0]) for _ in range(5)]
        self.assertEqual(got, [1, 2, 3, 40, 50])
        self.assertIsNone(self.client.get_action())

    def test_begin_new_episode_and_allow_actions_through(self):
        self.client._aggregate_action_queues([self.action(i, float(i)) for i in range(4)])
        self.client.begin_new_episode()
        self.assertEqual(self.client.queue_size(), 0)
        # Actions beyond initial actions_per_chunk - 1 are rejected until allowed.
        high_ts = int(self.client.config.actions_per_chunk) + 5
        self.client._aggregate_action_queues([self.action(0, 1.0), self.action(high_ts, 99.0)])
        self.assertEqual(self.client.queue_size(), 1)
        np.testing.assert_array_equal(self.client.get_action(), np.ones(6))
        self.client.allow_actions_through(high_ts)
        self.client._aggregate_action_queues([self.action(high_ts, 99.0)])
        self.assertEqual(self.client.queue_size(), 1)
        np.testing.assert_array_equal(self.client.get_action(), np.full(6, 99.0))


if __name__ == "__main__":
    unittest.main()
