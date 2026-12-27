import json
import unittest

import astropy.units as u

from EXOSIMS.SurveySimulation.linearJScheduler_DDPC import linearJScheduler_DDPC
from tests.TestSupport.Info import resource_path


class TestLinearJSchedulerDDPC(unittest.TestCase):
    """Check the time budget for dual-band detections."""

    def test_dual_band_time_limit(self):
        """Use the original band if only its integration fits the remaining time."""
        with open(resource_path("test-scripts/simplest_3DDPC.json")) as f:
            spec = json.load(f)
        spec["seed"] = 156
        sim = linearJScheduler_DDPC(**spec)
        tk = sim.TimeKeeping
        modes = [
            m for m in sim.OpticalSystem.observingModes if "imag" in m["inst"]["name"]
        ]

        # Including overhead, the first band takes 1.116 days and both take 1.153.
        for days, name in [(1.2, "combined"), (1.14, modes[0]["instName"])]:
            with self.subTest(remaining_days=days):
                tk.exoplanetObsTime = (tk.allocated_time_d - days) * u.d
                _, target, int_time, _, mode = sim.next_target(None, modes)
                self.assertIsNotNone(target)
                limit = min(tk.get_ObsDetectionMaxIntTime(sim.Observatory, mode))
                self.assertLessEqual(int_time, limit)
                self.assertEqual(mode["instName"], name)
