"""Newton initialization must configure Warp's supported logging interface."""

import importlib.util
import os
import unittest
from unittest.mock import patch

from unisis.engine.config import Device
from unisis.engine.newton_engine import NewtonEngine


@unittest.skipUnless(importlib.util.find_spec("newton"), "requires Newton")
class NewtonInitializationTests(unittest.TestCase):
    def test_default_initialization_suppresses_info_and_debug_logging(self):
        import warp as wp

        # Use the real Warp config: assigning the removed quiet/verbose flags
        # succeeds as a Python attribute write but leaves log_level unchanged.
        with (
            patch.dict(os.environ, {"UNISIS_NEWTON_WARP_VERBOSE": ""}),
            patch.object(wp.config, "log_level", wp.LOG_INFO),
        ):
            engine = NewtonEngine()
            engine.initialize(Device.CPU)
            self.assertEqual(wp.config.log_level, wp.LOG_WARNING)
            self.assertEqual(str(wp.get_device()), "cpu")

    def test_verbose_opt_in_preserves_callers_logging_level(self):
        import warp as wp

        for value in ("1", "true", " YES ", "on"):
            with (
                self.subTest(value=value),
                patch.dict(os.environ, {"UNISIS_NEWTON_WARP_VERBOSE": value}),
                patch.object(wp.config, "log_level", wp.LOG_DEBUG),
            ):
                NewtonEngine().initialize(Device.CPU)
                self.assertEqual(wp.config.log_level, wp.LOG_DEBUG)


if __name__ == "__main__":
    unittest.main()
