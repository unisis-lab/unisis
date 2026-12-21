"""Event polling must not wait in the OS loop on every physics substep."""
import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from unisis.engine.newton_engine import NewtonScene


class NewtonViewerPollingTests(unittest.TestCase):
    def scene(self):
        scene = NewtonScene.__new__(NewtonScene)
        scene.show_viewer = True
        scene._last_viewer_event_poll = -math.inf
        scene._viewer = SimpleNamespace(is_running=Mock(return_value=True),
                                        renderer=SimpleNamespace(update=Mock()))
        return scene

    def test_repeated_substeps_poll_at_most_60_hz(self):
        scene = self.scene()
        with patch('unisis.engine.newton_engine.time.monotonic',
                   side_effect=[0, 0.001, 0.002, 0.003, 0.017]):
            for _ in range(5):
                scene._viewer_pump_events_only()
        self.assertEqual(scene._viewer.renderer.update.call_count, 2)

    def test_headless_and_closed_viewer_do_not_poll(self):
        scene = self.scene()
        scene.show_viewer = False
        scene._viewer_pump_events_only()
        scene.show_viewer = True
        scene._viewer.is_running.return_value = False
        scene._viewer_pump_events_only()
        scene._viewer.renderer.update.assert_not_called()


if __name__ == '__main__':
    unittest.main()
