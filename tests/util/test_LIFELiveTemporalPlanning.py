"""Tests for native, resumable MGG temporal preprocessing."""

from copy import deepcopy
from pathlib import Path
from threading import Event
import tempfile
import unittest
from unittest.mock import patch

import astropy.units as u
import numpy as np

from EXOSIMS.Completeness.LIFECompleteness import BatchedPlanningStar
from EXOSIMS.MissionSim import MissionSim
from EXOSIMS.util.LIFELiveTemporalPlanning import (
    LiveTemporalRateCache,
    _coordinates,
    fixed_rates,
    prepare_windows,
)
from EXOSIMS.util.LIFEScheduling import LiveTemporalStar, Visit
from tests.TestSupport.LIFE import make_full_life_mission_specs


class TestLIFELiveTemporalPlanning(unittest.TestCase):
    """Verify exact node reuse, physical parity and restart behavior."""

    def test_cache_integrity(self):
        """Reject changed inputs, invalid values and damaged payloads."""
        with tempfile.TemporaryDirectory() as directory:
            cache = LiveTemporalRateCache(directory)
            key = cache.fingerprint({"physical": 1, "nodes": [0.0, 1.0]})
            different = cache.fingerprint({"physical": 2, "nodes": [0.0, 1.0]})
            rates = np.arange(12, dtype=float).reshape(2, 3, 2)
            self.assertIsNone(cache.load(key, rates.shape))
            np.testing.assert_array_equal(cache.store(key, rates, rates.shape), rates)
            np.testing.assert_array_equal(cache.load(key, rates.shape), rates)
            self.assertIsNone(cache.load(different, rates.shape))
            with self.assertRaises(ValueError):
                cache.load(key, (2, 2, 2))
            with self.assertRaises(ValueError):
                cache.store(key, rates + 1, rates.shape)
            with self.assertRaises(ValueError):
                cache.store(different, rates - 100, rates.shape)
            path = Path(directory) / f"{key}.npz"
            with np.load(path, allow_pickle=False) as entry:
                digest = entry["sha256"].item()
            np.savez(path, fingerprint=key, sha256=digest, rates=rates + 1)
            with self.assertRaisesRegex(ValueError, "checksum"):
                cache.load(key, rates.shape)

    def make_mission(self, specs, workers, label):
        """Initialize a native mission with an isolated temporal cache."""
        config = deepcopy(specs)
        config.update(
            life_workers=workers,
            life_detection_cache_dir=str(Path(specs["cachedir"]) / label),
        )
        mission = MissionSim(**config)
        survey = mission.SurveySimulation
        survey._initialize_life_planning()
        return survey

    def test_native_rates_and_resume(self):
        """Use unchanged nodes, native physical rates and restart cached stars."""
        specs = make_full_life_mission_specs(self)
        specs.update(
            forceStaticEphem=False,
            missionStart=60634.0,
            missionLife=(10.0 * u.day).to_value(u.year),
            missionPortion=1.0,
            ko_dtStep=1.0,
            nokoMap=False,
            nofZ=False,
            seed=42,
            nopar=True,
            cherryPickStars=["STAR_A", "STAR_B", "STAR_C"],
        )
        specs["observingModes"][0]["LIFE_local_zodi_model"] = "darwinsim"
        # Include companion shot noise and empty universe slots.
        catalog = Path(specs["completeness_specs"]["ppop_catalog"])
        lines = catalog.read_text().splitlines()
        row = lines[2].split()
        row[3] = "2.0"
        row[4] = "8.0"
        catalog.write_text("\n".join([*lines, "\t".join(row)]) + "\n")
        serial = self.make_mission(specs, 1, "serial")
        config = serial._life_scheduling_config
        windows = [
            np.array([[0.0, 0.5], [1.0, 1.5]]) for _ in range(serial.TargetList.nStars)
        ]
        visits = tuple(
            Visit(i, 0.0, 0.0, 0.5, 0.5) for i in range(serial.TargetList.nStars)
        )
        self.assertGreaterEqual(len(visits), 2)
        # Interrupt after publishing the first complete star. The next run
        # must retain that entry and calculate only the remaining targets.
        with patch("EXOSIMS.util.LIFELiveTemporalPlanning.fixed_rates") as interrupted:

            def interrupt_second(prepared, coordinates, stopped):
                """Compute one star, then interrupt the next one."""
                if interrupted.call_count == 2:
                    raise KeyboardInterrupt
                return fixed_rates(prepared, coordinates, stopped)

            interrupted.side_effect = interrupt_second
            with self.assertRaises(KeyboardInterrupt):
                prepare_windows(serial, config, windows, visits)
        directory = Path(specs["cachedir"]) / "serial_temporal"
        self.assertEqual(len(list(directory.glob("*.npz"))), 1)

        with patch(
            "EXOSIMS.util.LIFELiveTemporalPlanning.fixed_rates",
            wraps=fixed_rates,
        ) as calculate:
            expected = prepare_windows(serial, config, windows, visits)
            self.assertEqual(calculate.call_count, len(visits) - 1)

        parallel = self.make_mission(specs, 2, "parallel")
        actual = prepare_windows(
            parallel, parallel._life_scheduling_config, windows, visits
        )
        with patch(
            "EXOSIMS.util.LIFELiveTemporalPlanning.fixed_rates",
            side_effect=AssertionError("Unexpected warm calculation"),
        ):
            warm = prepare_windows(
                parallel, parallel._life_scheduling_config, windows, visits
            )

        for star, matrix in enumerate(config["planning_matrices"]):
            legacy = LiveTemporalStar(serial, star, windows[star], matrix)
            prepared = BatchedPlanningStar(
                serial.Completeness, serial.TargetList, star, config["mode"]
            )
            for direct, first, second, cached in zip(
                legacy.windows, expected[star], actual[star], warm[star]
            ):
                np.testing.assert_array_equal(first.times, direct.times)
                np.testing.assert_array_equal(first.rates, second.rates)
                np.testing.assert_array_equal(second.rates, cached.rates)
                np.testing.assert_allclose(
                    first.rates, direct.rates, rtol=1e-9, atol=1e-14 / 86400.0
                )
                coords = _coordinates(serial, star, first.times, config["grid"])
                native = np.asarray(
                    [prepared.rate(c, None).ravel() / 86400.0 for c in coords]
                )
                np.testing.assert_array_equal(first.rates, native)
                np.testing.assert_array_equal(first.rates[direct.rates == 0], 0.0)

        # Exercise the actual native MGG dispatch, including both objectives.
        for objective in ("E", "P"):
            with patch("EXOSIMS.util.LIFEScheduling.prepare_windows", return_value={}):
                serial.configure_life_chronological_policy(
                    policy="mgg", objective=objective
                )
            parallel.configure_life_chronological_policy(
                policy="mgg", objective=objective
            )
            left = serial._life_scheduling_config
            right = parallel._life_scheduling_config
            self.assertGreater(len(left["windowed_visits"]), 0)
            self.assertEqual(left["windowed_visits"], right["windowed_visits"])
            np.testing.assert_array_equal(
                left["planned_allocation"], right["planned_allocation"]
            )
            for star in left["temporal_counts"]:
                np.testing.assert_array_equal(
                    left["temporal_counts"][star], right["temporal_counts"][star]
                )

        # A cancelled kernel must not return an incomplete rate matrix.
        stopped = Event()
        stopped.set()
        nonempty = next(
            i
            for i, matrix in enumerate(config["planning_matrices"])
            if matrix.shape[1] > 0
        )
        prepared = BatchedPlanningStar(
            serial.Completeness, serial.TargetList, nonempty, config["mode"]
        )
        with self.assertRaises(InterruptedError):
            fixed_rates(prepared, [(90 * u.deg, 30 * u.deg)], stopped)


if __name__ == "__main__":
    unittest.main()
