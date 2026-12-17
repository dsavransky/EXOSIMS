"""Tests for the LIFE survey simulation interface."""

import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace

import astropy.units as u
import numpy as np
from astropy.time import Time

from EXOSIMS.Observatory.LIFEObservatory import LIFEObservatory
from EXOSIMS.OpticalSystem.LIFEOpticalSystem import LIFEOpticalSystem
from EXOSIMS.Prototypes.SurveySimulation import SurveySimulation
from EXOSIMS.Prototypes.TimeKeeping import TimeKeeping
from EXOSIMS.PlanetPhysicalModel.LIFEPlanetPhysicalModel import (
    LIFEPlanetPhysicalModel,
)
from EXOSIMS.SimulatedUniverse.LIFESimulatedUniverse import (
    LIFESimulatedUniverse,
)
from EXOSIMS.TargetList.LIFETargetList import LIFETargetList
from EXOSIMS.SurveySimulation.LIFESurveySimulation import (
    LIFESurveySimulation,
)
from EXOSIMS.ZodiacalLight.LIFEZodiacalLight import (
    LIFEZodiacalLight,
)
from copy import deepcopy
from tests.TestSupport.LIFE import make_full_life_mission_specs


def make_survey():
    """Construct a lightweight survey with real LIFE source physics."""
    sim = LIFESurveySimulation.__new__(LIFESurveySimulation)

    optical_system = LIFEOpticalSystem.__new__(LIFEOpticalSystem)
    diameter = 3.0 * u.m
    optical_system.pupilArea = np.pi * (diameter / 2) ** 2

    sim.OpticalSystem = optical_system
    sim.ZodiacalLight = LIFEZodiacalLight(verbose=False)

    sim.TargetList = SimpleNamespace(
        L=np.array([1.0]),
        dist=np.array([10.0]) * u.pc,
    )

    sim.SimulatedUniverse = SimpleNamespace(
        plan2star=np.array([0, 0]),
        nEZ=np.array([1.0, 1.0]),
    )

    reference_positions = np.array(
        [
            [-7.25, -43.5],
            [-7.25, 43.5],
            [7.25, -43.5],
            [7.25, 43.5],
        ]
    )

    def collector_positions(
        rotation_angles,
        nulling_baseline=None,
    ):
        """Supply reference X-array positions at requested rotations."""
        angles = np.atleast_1d(rotation_angles.to_value(u.rad))

        if nulling_baseline is not None:
            baseline = nulling_baseline.to_value(u.m)
            positions = reference_positions * (baseline / 14.5)
        else:
            positions = reference_positions

        cosine = np.cos(angles)[:, None]
        sine = np.sin(angles)[:, None]

        x = positions[:, 0][None, :]
        y = positions[:, 1][None, :]

        rotated_x = cosine * x - sine * y
        rotated_y = sine * x + cosine * y

        return (
            np.stack(
                (rotated_x, rotated_y),
                axis=-1,
            )
            * u.m
        )

    sim.Observatory = SimpleNamespace(get_collector_positions=collector_positions)

    return sim


def make_observation():
    """Create a small mid-infrared observation configuration."""
    wavelengths = np.array([10.0, 12.0]) * u.um
    bin_widths = np.array([0.3, 0.36]) * u.um

    sky_positions, pixel_solid_angles = LIFESurveySimulation.make_life_sky_grid(
        half_width=3.0e-6 * u.rad,
        pixels_per_axis=32,
    )

    mode = {
        "attenuation": 0.05,
        "inst": {
            "QE": lambda lam: (np.ones(len(np.atleast_1d(lam))) / u.photon),
        },
    }

    return {
        "sInd": 0,
        "wavelengths": wavelengths,
        "bin_widths": bin_widths,
        "sky_positions": sky_positions,
        "pixel_solid_angles": pixel_solid_angles,
        "rotation_angles": np.array([0.0, 90.0]) * u.deg,
        "mode": mode,
        "local_zodi_longitude": 135.0 * u.deg,
        "local_zodi_latitude": 45.0 * u.deg,
    }


# ================================================================
# LIFE spectral detection assembly
# ================================================================


class _DetectionGeometry:
    def get_collector_positions(self, rotation_angles, *, nulling_baseline=None):
        b = 14.5 if nulling_baseline is None else nulling_baseline.to_value(u.m)
        p = np.array(
            [
                [-b / 2, -3 * b],
                [-b / 2, 3 * b],
                [b / 2, -3 * b],
                [b / 2, 3 * b],
            ]
        )
        a = np.atleast_1d(rotation_angles.to_value(u.rad))
        c, s = np.cos(a)[:, None], np.sin(a)[:, None]
        return (
            np.stack(
                (
                    c * p[None, :, 0] - s * p[None, :, 1],
                    s * p[None, :, 0] + c * p[None, :, 1],
                ),
                axis=-1,
            )
            * u.m
        )


def _detection_case(ez_scale=1.0):
    survey = LIFESurveySimulation.__new__(LIFESurveySimulation)
    survey.OpticalSystem = LIFEOpticalSystem(
        pupilDiam=2.0,
        obscurFac=0.0,
        scienceInstruments=[
            {
                "name": "LIFE-spectrometer",
                "QE": 0.5,
                "optics": 0.8,
                "idark": 0.02,
                "sread": 4.0,
                "texp": 40.0,
            }
        ],
        starlightSuppressionSystems=[{"name": "nuller", "lam": 10000, "optics": 0.75}],
        observingModes=[
            {
                "instName": "LIFE-spectrometer",
                "systName": "nuller",
                "SNR": 5.0,
                "LIFE_fov_taper": "gaussian",
            }
        ],
    )
    survey.Observatory = _DetectionGeometry()

    def background_rates(**_):
        return {
            "local_left": np.array([[6.0, 8.0], [7.0, 9.0]]) / u.s,
            "local_right": np.array([[5.0, 7.0], [6.0, 8.0]]) / u.s,
            "exozodi_left": ez_scale * np.array([[4.0, 5.0], [6.0, 7.0]]) / u.s,
            "exozodi_right": ez_scale * np.array([[3.0, 4.0], [5.0, 6.0]]) / u.s,
        }

    # Spatial dust integration is covered by separate existing tests.
    survey.get_life_zodiacal_rates = background_rates

    f = u.photon / (u.s * u.m**2 * u.um)
    inputs = dict(
        sInd=0,
        wavelengths=np.array([10.0, 12.0]) * u.um,
        bin_widths=np.array([0.3, 0.36]) * u.um,
        planet_sky_positions=np.array([[100.0, 40.0], [-70.0, 85.0]]) * u.mas,
        planet_spectral_fluxes=np.array([[200.0, 170.0], [90.0, 160.0]]) * f,
        stellar_angular_radius=0.5 * u.mas,
        stellar_spectral_flux=np.array([1e8, 8e7]) * f,
        sky_positions=np.array([[0.0, 0.0], [10.0, 0.0]]) * u.mas,
        pixel_solid_angles=np.array([1e-13, 1e-13]) * u.sr,
        rotation_angles=np.array([0.0, 0.7]) * u.rad,
        mode=survey.OpticalSystem.observingModes[0],
        local_zodi_longitude=135.0 * u.deg,
        local_zodi_latitude=30.0 * u.deg,
        integration_time=600.0 * u.s,
        detector_pixels_per_output=3.0,
        nEZ=1.0,
    )
    return survey, inputs


class TestLIFESurveySimulation(unittest.TestCase):
    """Check LIFE survey simulation geometry, backgrounds and detection assembly."""

    def test_inherits_survey_simulation(self):
        """Check compatibility with the EXOSIMS survey interface."""
        self.assertTrue(issubclass(LIFESurveySimulation, SurveySimulation))

    def test_single_visit_filter(self):
        """Exclude observed targets regardless of revisit bookkeeping."""
        survey = LIFESurveySimulation.__new__(LIFESurveySimulation)

        survey.starVisits = np.array([1, 0, 0, 2])
        survey.nVisitsMax = 5
        survey.starRevisit = np.array([[0, 1.0], [3, 2.0]])

        candidates = np.array([3, 2, 0, 1])

        eligible = survey.revisitFilter(
            candidates,
            10.0 * u.day,
        )

        np.testing.assert_array_equal(
            eligible,
            np.array([2, 1]),
        )

    def test_single_visit_filter_exhausted(self):
        """Return no candidates when all targets have been observed."""
        survey = LIFESurveySimulation.__new__(LIFESurveySimulation)

        survey.starVisits = np.array([1, 1, 1])
        survey.nVisitsMax = 5

        eligible = survey.revisitFilter(
            np.array([0, 1, 2]),
            10.0 * u.day,
        )

        self.assertEqual(eligible.size, 0)

    def test_single_visit_filter_empty(self):
        """Preserve an empty candidate set."""
        survey = LIFESurveySimulation.__new__(LIFESurveySimulation)

        survey.starVisits = np.array([0, 0])
        survey.nVisitsMax = 5

        eligible = survey.revisitFilter(
            np.array([], dtype=int),
            0.0 * u.day,
        )

        self.assertEqual(eligible.size, 0)
        self.assertTrue(np.issubdtype(eligible.dtype, np.integer))

    def test_single_visit_filter_zero_visit_limit(self):
        """Respect a configured maximum of zero observations."""
        survey = LIFESurveySimulation.__new__(LIFESurveySimulation)

        survey.starVisits = np.array([0, 0])
        survey.nVisitsMax = 0

        eligible = survey.revisitFilter(
            np.array([0, 1]),
            0.0 * u.day,
        )

        self.assertEqual(eligible.size, 0)

    def test_choose_next_target_independent_completeness(self):
        """Rank candidates using planning statistics and aligned times."""
        survey = LIFESurveySimulation.__new__(LIFESurveySimulation)

        mode = {"detectionMode": True}

        survey.OpticalSystem = SimpleNamespace(
            observingModes=[
                {"detectionMode": False},
                mode,
            ],
        )

        survey.TargetList = SimpleNamespace(nStars=4)

        statistics = Mock(
            return_value={
                "expected_detections": np.array([1.2, 0.8]),
                "probability_at_least_one": np.array([0.4, 0.7]),
            }
        )

        survey.Completeness = SimpleNamespace(
            get_ppop_detection_statistics=statistics,
        )

        candidates = np.array([1, 3])
        int_times = np.array([1.0, 2.0]) * u.day
        slew_times = np.array([0.0, 0.1, 0.2, 0.3]) * u.day

        sInd, wait_time = survey.choose_next_target(
            None,
            candidates,
            slew_times,
            int_times,
        )

        self.assertEqual(sInd, 3)

        self.assertAlmostEqual(
            wait_time.to_value(u.day),
            0.3,
        )

        statistics.assert_called_once()

        args = statistics.call_args.args

        np.testing.assert_array_equal(
            args[0].to_value(u.day),
            int_times.to_value(u.day),
        )

        self.assertIs(args[1], survey.TargetList)

        np.testing.assert_array_equal(
            args[2],
            candidates,
        )

        self.assertIs(args[3], mode)

        self.assertFalse(hasattr(survey, "SimulatedUniverse"))

    def test_choose_next_target_equal_completeness(self):
        """Resolve equal probabilities independently of candidate order."""
        survey = LIFESurveySimulation.__new__(LIFESurveySimulation)

        survey.TargetList = SimpleNamespace(nStars=3)

        survey.OpticalSystem = SimpleNamespace(
            observingModes=[{"detectionMode": True}],
        )

        survey.Completeness = SimpleNamespace(
            get_ppop_detection_statistics=Mock(
                return_value={
                    "expected_detections": np.array([0.5, 0.5]),
                    "probability_at_least_one": np.array([0.5, 0.5]),
                }
            ),
        )

        sInd, wait_time = survey.choose_next_target(
            None,
            np.array([2, 0]),
            np.array([0.1, 0.2, 0.3]) * u.day,
            np.array([1.0, 1.0]) * u.day,
        )

        self.assertEqual(sInd, 0)

        self.assertAlmostEqual(
            wait_time.to_value(u.day),
            0.1,
        )

    def test_choose_next_target_empty(self):
        """Return no target without evaluating completeness."""
        survey = LIFESurveySimulation.__new__(LIFESurveySimulation)

        result = survey.choose_next_target(
            None,
            np.array([], dtype=int),
            np.array([]) * u.day,
            np.array([]) * u.day,
        )

        self.assertEqual(result, (None, None))

    def _make_life_scheduler(self):
        """Construct a scheduler with controlled planning inputs."""
        survey = LIFESurveySimulation.__new__(LIFESurveySimulation)

        mode = {
            "detectionMode": True,
            "timeMultiplier": 1.5,
            "syst": {
                "name": "nuller",
                "ohTime": 0.2 * u.day,
            },
        }

        survey.TargetList = SimpleNamespace(
            nStars=4,
            filter_mode=mode,
            int_tmin=np.array([1.0, 2.0, 3.0, 4.0]) * u.day,
        )

        survey.OpticalSystem = SimpleNamespace(
            haveOcculter=False,
            intCutoff=10.0 * u.day,
            observingModes=[mode],
        )

        survey.Observatory = SimpleNamespace(
            settlingTime=0.1 * u.day,
        )

        survey.TimeKeeping = SimpleNamespace(
            currentTimeAbs=Time(
                60634.0,
                format="mjd",
                scale="tai",
            ),
            currentTimeNorm=0.0 * u.day,
            get_ObsDetectionMaxIntTime=Mock(
                return_value=(
                    5.0 * u.day,
                    5.0 * u.day,
                    5.0 * u.day,
                )
            ),
        )

        survey.starVisits = np.zeros(4, dtype=int)
        survey.lastObsTimes = np.zeros(4) * u.day
        survey.nVisitsMax = 5
        survey.intTimeFilterInds = np.arange(4)

        survey.koTimes = Time(
            60634.0 + np.arange(11),
            format="mjd",
            scale="tai",
        )

        survey.koMaps = {
            "nuller": np.ones((4, 11), dtype=bool),
        }

        survey.Completeness = SimpleNamespace(
            get_ppop_detection_statistics=Mock(
                side_effect=lambda times, tl, inds, mode: {
                    "expected_detections": (inds + 1) / 4.0,
                    "probability_at_least_one": (inds + 1) / 4.0,
                }
            ),
        )

        return survey, mode

    def test_life_bilp_initialization(self):
        """Verify optimal fixed-time allocation including overhead."""
        sim = LIFESurveySimulation.__new__(LIFESurveySimulation)

        mode = {
            "timeMultiplier": 2.0,
            "syst": {"ohTime": 0.5 * u.h},
        }

        sim.TargetList = SimpleNamespace(
            nStars=8,
            int_tmin=np.array([4.0, 3.0, 2.0, np.nan, np.inf, 0.0, 1.0, 20.0]) * u.h,
            filter_mode=mode,
        )

        sim.OpticalSystem = SimpleNamespace(
            intCutoff=10 * u.h,
        )

        sim.Observatory = SimpleNamespace(
            settlingTime=0.5 * u.h,
        )

        sim.Completeness = Mock()
        sim.Completeness.get_ppop_detection_statistics.return_value = {
            "expected_detections": np.array([0.9, 0.7, 0.6, 0.0]),
        }

        allocation = sim.initialize_life_bilp(
            12 * u.h,
            mode,
        )

        np.testing.assert_allclose(
            allocation.to_value(u.h),
            [0.0, 3.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        )

        args = sim.Completeness.get_ppop_detection_statistics.call_args.args

        np.testing.assert_array_equal(args[2], [0, 1, 2, 6])

        self.assertFalse(
            sim.Completeness.get_ppop_detection_statistics.call_args.kwargs[
                "continuous"
            ]
        )

        charged_time = 2 * np.sum(allocation) + np.count_nonzero(allocation.value) * u.h

        self.assertAlmostEqual(charged_time.to_value(u.h), 12.0)

        sim.Completeness.reset_mock()

        empty = sim.initialize_life_bilp(
            0 * u.h,
            mode,
        )

        np.testing.assert_array_equal(empty.value, np.zeros(8))

        sim.Completeness.get_ppop_detection_statistics.assert_not_called()

        with self.assertRaises(ValueError):
            sim.initialize_life_bilp(-1 * u.h, mode)

        with self.assertRaises(TypeError):
            sim.initialize_life_bilp(12, mode)

        with self.assertRaises(ValueError):
            sim.initialize_life_bilp(12 * u.h, dict(mode))

    def test_life_expected_yield_objective(self):
        """Validate the objective, gradient and time-unit conversion."""
        sim = LIFESurveySimulation.__new__(LIFESurveySimulation)

        mode = {}

        sim.TargetList = SimpleNamespace(
            nStars=3,
            filter_mode=mode,
        )

        weights = np.array([1.0, 2.0, 3.0])

        def statistics(intTimes, TL, sInds, mode, *, continuous):
            self.assertTrue(continuous)

            days = intTimes.to_value(u.day)
            w = weights[sInds]

            return {
                "expected_detections": w * (1.0 - np.exp(-days)),
                "probability_at_least_one": 1.0 - np.exp(-days),
                "d_expected_detections_dt": (w * np.exp(-days) / u.day).to(1 / u.s),
            }

        sim.Completeness = Mock()
        sim.Completeness.get_ppop_detection_statistics.side_effect = statistics

        t = np.array([0.5, 1.0, 2.0])
        sInds = np.array([2, 0, 1])

        objective, gradient = sim.life_expected_yield_objective(
            t,
            sInds,
            mode,
        )

        w = weights[sInds]

        self.assertAlmostEqual(
            objective,
            -np.sum(w * (1.0 - np.exp(-t))),
        )

        np.testing.assert_allclose(
            gradient,
            -w * np.exp(-t),
        )

        self.assertEqual(
            sim.Completeness.get_ppop_detection_statistics.call_count,
            1,
        )

        # Compare analytical and numerical derivatives.
        step = 1e-6
        numerical = np.zeros_like(t)

        for i in range(t.size):
            plus = t.copy()
            minus = t.copy()

            plus[i] += step
            minus[i] -= step

            f_plus, _ = sim.life_expected_yield_objective(plus, sInds, mode)

            f_minus, _ = sim.life_expected_yield_objective(minus, sInds, mode)

            numerical[i] = (f_plus - f_minus) / (2 * step)

        np.testing.assert_allclose(
            gradient,
            numerical,
            rtol=1e-7,
            atol=1e-9,
        )

        # Preserve the derivative at zero integration time.
        objective, gradient = sim.life_expected_yield_objective(
            np.zeros(3),
            sInds,
            mode,
        )

        self.assertEqual(objective, 0.0)

        np.testing.assert_allclose(
            gradient,
            -w,
        )

        with self.assertRaises(ValueError):
            sim.life_expected_yield_objective(t[:2], sInds, mode)

        with self.assertRaises(ValueError):
            sim.life_expected_yield_objective(t, sInds, dict(mode))

    def test_optimize_life_expected_yield(self):
        """Validate constrained SLSQP against an analytical optimum."""
        sim = LIFESurveySimulation.__new__(LIFESurveySimulation)

        mode = {
            "timeMultiplier": 2.0,
            "syst": {"ohTime": 0.125 * u.day},
        }

        sim.TargetList = SimpleNamespace(
            nStars=3,
            filter_mode=mode,
        )

        sim.Observatory = SimpleNamespace(
            settlingTime=0.125 * u.day,
        )

        sim.OpticalSystem = SimpleNamespace(
            intCutoff=10.0 * u.day,
        )

        initial = np.array([1.0, 1.0, 0.0]) * u.day

        sim.initialize_life_slsqp = Mock(
            return_value=initial,
        )

        sim.Completeness = Mock()
        sim.Completeness._continuous_completeness_config = None

        weights = np.array([1.0, 2.0, 10.0])

        def statistics(intTimes, TL, sInds, mode, *, continuous):
            days = intTimes.to_value(u.day)
            w = weights[sInds]

            return {
                "expected_detections": w * (1.0 - np.exp(-days)),
                "d_expected_detections_dt": (w * np.exp(-days) / u.day),
            }

        sim.Completeness.get_ppop_detection_statistics.side_effect = statistics

        allocation = sim.optimize_life_expected_yield(
            6.5 * u.day,
            mode,
        )

        expected = np.array(
            [
                (3.0 - np.log(2.0)) / 2.0,
                (3.0 + np.log(2.0)) / 2.0,
                0.0,
            ]
        )

        np.testing.assert_allclose(
            allocation.to_value(u.day),
            expected,
            atol=2e-3,
            rtol=0,
        )

        charged_time = 2.0 * np.sum(allocation) + 2.0 * 0.25 * u.day

        self.assertAlmostEqual(
            charged_time.to_value(u.day),
            6.5,
        )

        sim.Completeness.configure_continuous_completeness.assert_called_with()

        # Reject improvements that exist only in the smooth surrogate.
        def inconsistent_statistics(intTimes, TL, sInds, mode, *, continuous):
            result = statistics(
                intTimes,
                TL,
                sInds,
                mode,
                continuous=continuous,
            )

            if not continuous:
                days = intTimes.to_value(u.day)

                result["expected_detections"] = np.where(
                    np.isclose(days, 1.0),
                    1.0,
                    0.0,
                )

            return result

        sim.Completeness.get_ppop_detection_statistics.side_effect = (
            inconsistent_statistics
        )

        allocation = sim.optimize_life_expected_yield(
            6.5 * u.day,
            mode,
        )

        np.testing.assert_array_equal(
            allocation.to_value(u.day),
            initial.to_value(u.day),
        )

    def test_life_bilp_joint_probability(self):
        """Select complementary rather than overlapping targets."""
        from EXOSIMS.util.LIFEScheduling import (
            exact_joint_probability,
        )

        sim = LIFESurveySimulation.__new__(LIFESurveySimulation)

        mode = {
            "timeMultiplier": 1.0,
            "syst": {"ohTime": 0.0 * u.day},
        }

        sim.TargetList = SimpleNamespace(
            nStars=3,
            filter_mode=mode,
            int_tmin=np.ones(3) * u.day,
        )

        sim.Observatory = SimpleNamespace(
            settlingTime=0.0 * u.day,
        )

        sim.OpticalSystem = SimpleNamespace(
            intCutoff=10.0 * u.day,
        )

        thresholds = np.array(
            [
                [1, 1, np.inf, np.inf],
                [1, 1, np.inf, np.inf],
                [np.inf, np.inf, 1, 1],
            ]
        )

        allocation = sim.initialize_life_bilp(
            2.0 * u.day,
            mode,
            objective="P",
            thresholds=thresholds,
        ).to_value(u.day)

        self.assertEqual(np.count_nonzero(allocation), 2)

        self.assertEqual(allocation[2], 1.0)

        self.assertEqual(
            exact_joint_probability(allocation, thresholds),
            1.0,
        )

        self.assertLessEqual(allocation.sum(), 2.0)

    def test_optimize_life_joint_probability(self):
        """Optimize complementary detections with native SLSQP."""
        from EXOSIMS.util.LIFEScheduling import (
            exact_joint_probability,
        )

        sim = LIFESurveySimulation.__new__(LIFESurveySimulation)

        mode = {
            "timeMultiplier": 1.0,
            "syst": {"ohTime": 0.0 * u.day},
        }

        sim.TargetList = SimpleNamespace(
            nStars=3,
            filter_mode=mode,
        )

        sim.Observatory = SimpleNamespace(
            settlingTime=0.0 * u.day,
        )

        sim.OpticalSystem = SimpleNamespace(
            intCutoff=10.0 * u.day,
        )

        sim.Completeness = Mock()

        thresholds = np.array(
            [
                [1.0, np.inf],
                [np.inf, 1.0],
                [1.0, 1.0],
            ]
        )

        initial = np.array([0.9, 1.0, 0.0]) * u.day

        sim.initialize_life_slsqp = Mock(return_value=initial)

        allocation = sim.optimize_life_expected_yield(
            2.2 * u.day,
            mode,
            n_bins=4,
            objective="P",
            thresholds=thresholds,
        ).to_value(u.day)

        self.assertLessEqual(allocation.sum(), 2.2 + 1e-10)

        self.assertEqual(allocation[2], 0.0)

        self.assertEqual(
            exact_joint_probability(allocation, thresholds),
            1.0,
        )

        sim.Completeness.configure_continuous_completeness.assert_not_called()

    def test_calc_targ_intTime_reference(self):
        """Reuse physical reference times with correct target indexing."""
        survey, mode = self._make_life_scheduler()

        result = survey.calc_targ_intTime(
            np.array([3, 1]),
            survey.koTimes[:2],
            mode,
        )

        np.testing.assert_array_equal(
            result.to_value(u.day),
            np.array([4.0, 2.0]),
        )

        result[0] = 9.0 * u.day

        self.assertEqual(
            survey.TargetList.int_tmin[3],
            4.0 * u.day,
        )

    def test_calc_targ_intTime_wrong_mode(self):
        """Reject reference times calculated for a different mode."""
        survey, mode = self._make_life_scheduler()

        with self.assertRaises(NotImplementedError):
            survey.calc_targ_intTime(
                np.array([0]),
                survey.koTimes[:1],
                dict(mode),
            )

    def test_life_lookahead_mission_endpoint(self):
        """Use the full mission budget without bypassing keepout."""
        survey, mode = self._make_life_scheduler()

        survey.Observatory.settlingTime = 0.0 * u.day
        mode["syst"]["ohTime"] = 0.0 * u.day
        mode["timeMultiplier"] = 1.0

        for key in (
            "koAngles_Sun",
            "koAngles_Moon",
            "koAngles_Earth",
            "koAngles_Small",
        ):
            mode["syst"][key] = [0.0, 180.0]

        mode["syst"]["koAngles_Sun"] = [95.0, 135.0]

        tk = survey.TimeKeeping
        tk.missionStart = tk.currentTimeAbs.copy()
        tk.missionLife = 50.0 * u.hour
        tk.missionPortion = 1.0
        tk.OBendTimes = np.array([50.0]) * u.hour

        grid = np.array([0.0, 12.0, 24.0, 36.0, 48.0])

        survey.koTimes = tk.missionStart + grid * u.hour
        survey.koMaps["nuller"] = np.ones((4, 5), dtype=bool)

        survey.Observatory.has_earth_pos_interp = True

        survey.Observatory.keepout = Mock(
            return_value=np.array(
                [[[True], [False], [True], [True]]],
                dtype=bool,
            )
        )

        matrices = [
            np.array([[49.0]]) * u.hour,
            np.array([[49.0]]) * u.hour,
            np.array([[51.0]]) * u.hour,
            np.empty((1, 0)) * u.hour,
        ]

        survey.Completeness.get_ppop_detection_times = Mock(
            side_effect=lambda tl, sInd, mode: matrices[sInd]
        )

        survey.configure_life_lookahead(depth=1)

        config = survey._life_lookahead_config

        self.assertAlmostEqual(config["end"] * 24.0, 50.0)

        np.testing.assert_allclose(
            config["grid"] * 24.0,
            [0.0, 12.0, 24.0, 36.0, 48.0, 50.0],
            rtol=0,
            atol=1e-7,
        )

        actions = survey._life_lookahead_actions(
            0.0,
            frozenset(),
        )

        self.assertEqual({action[0] for action in actions}, {0})

        self.assertTrue(survey.Observatory.has_earth_pos_interp)

        survey.configure_life_lookahead(depth=1)

        survey.Observatory.keepout.assert_called_once()

    def test_life_lookahead_probability_coverage(self):
        """Track complementary universes without double counting."""
        survey, mode = self._make_life_scheduler()

        survey.Observatory.settlingTime = 0.0 * u.day
        mode["syst"]["ohTime"] = 0.0 * u.day
        mode["timeMultiplier"] = 1.0

        tk = survey.TimeKeeping
        tk.missionStart = tk.currentTimeAbs.copy()
        tk.missionLife = 2.25 * u.day
        tk.missionPortion = 1.0
        tk.OBendTimes = np.array([2.25]) * u.day

        grid = np.arange(0.0, 2.5, 0.25)

        survey.koTimes = tk.missionStart + grid * u.day

        survey.koMaps["nuller"] = np.ones((4, grid.size), dtype=bool)

        matrices = [
            np.array([[1], [1], [np.inf], [np.inf]]) * u.day,
            np.array([[1], [1], [np.inf], [np.inf]]) * u.day,
            np.array([[np.inf], [np.inf], [1], [1]]) * u.day,
            np.empty((4, 0)) * u.day,
        ]

        survey.Completeness.get_ppop_detection_times = Mock(
            side_effect=lambda tl, sInd, mode: matrices[sInd]
        )

        for depth in (1, 2, 3):
            with self.subTest(depth=depth):
                survey.starVisits[:] = 0

                tk.currentTimeNorm = 0.0 * u.day
                tk.currentTimeAbs = tk.missionStart.copy()

                survey.configure_life_chronological_policy(
                    policy="lookahead",
                    depth=depth,
                    objective="P",
                )

                config = survey._life_lookahead_config

                action = survey._life_lookahead_search(0.0, frozenset())

                self.assertEqual(action[0], 0)

                # Hypothetical search must not mutate mission state.
                self.assertFalse(np.any(config["covered"]))
                self.assertFalse(np.any(survey.starVisits))

                _, sInd, exposure, _ = survey.next_target(None, mode)

                self.assertEqual(sInd, 0)

                np.testing.assert_array_equal(
                    config["covered"],
                    [True, True, False, False],
                )

                # Advance mock time by the executed observation.
                tk.currentTimeNorm = exposure.copy()
                tk.currentTimeAbs = tk.missionStart + exposure

                actions = survey._life_lookahead_actions(
                    exposure.to_value(u.day),
                    frozenset({0}),
                )

                # Star B adds no probability; star C covers the rest.
                self.assertEqual(
                    {action[0] for action in actions},
                    {2},
                )

                _, sInd, exposure, _ = survey.next_target(0, mode)

                self.assertEqual(sInd, 2)

                self.assertTrue(np.all(config["covered"]))

                epoch, actions = survey._life_future_actions(2.0, frozenset({0, 2}))

                self.assertIsNone(epoch)
                self.assertEqual(actions, [])

    def test_life_slsqp_secondary_allocation(self):
        """Improve exact yield without losing probability coverage."""
        from EXOSIMS.util.LIFEScheduling import (
            exact_joint_probability,
            refine_probability_allocation,
        )

        sim = LIFESurveySimulation.__new__(LIFESurveySimulation)

        mode = {
            "timeMultiplier": 1.0,
            "syst": {"ohTime": 0.05 * u.day},
        }

        sim.TargetList = SimpleNamespace(
            nStars=2,
            filter_mode=mode,
        )

        sim.Observatory = SimpleNamespace(
            settlingTime=0.05 * u.day,
        )

        sim.OpticalSystem = SimpleNamespace(
            intCutoff=10.0 * u.day,
        )

        sim.Completeness = Mock()
        sim.Completeness._continuous_completeness_config = None

        thresholds = np.array(
            [
                [1.0, np.inf],
                [np.inf, 1.0],
            ]
        )

        initial = np.array([1.0, 1.0]) * u.day

        weights = np.array([2.0, 1.0])

        def statistics(intTimes, TL, sInds, mode, *, continuous):
            days = intTimes.to_value(u.day)
            w = weights[sInds]

            if continuous:
                expected = w * days
            else:
                expected = 0.5 * (days >= 1.0) + 0.5 * (sInds == 0) * (days >= 1.8)

            return {
                "expected_detections": expected,
                "d_expected_detections_dt": w / u.day,
            }

        sim.Completeness.get_ppop_detection_statistics.side_effect = statistics

        allocation = refine_probability_allocation(
            sim,
            3.2 * u.day,
            mode,
            initial,
            thresholds,
        ).to_value(u.day)

        np.testing.assert_allclose(
            allocation,
            [2.0, 1.0],
            atol=1e-8,
            rtol=0,
        )

        self.assertEqual(
            exact_joint_probability(allocation, thresholds),
            1.0,
        )

        charged = allocation.sum() + 0.1 * np.count_nonzero(allocation)

        self.assertLessEqual(charged, 3.2 + 1e-9)

        np.testing.assert_array_equal(
            initial.to_value(u.day),
            [1.0, 1.0],
        )

        diagnostics = sim._life_slsqp_secondary_optimization

        self.assertTrue(diagnostics["solver_attempted"])
        self.assertTrue(diagnostics["solver_success"])
        self.assertTrue(diagnostics["accepted"])

        self.assertEqual(
            diagnostics["reason"],
            "accepted",
        )

        self.assertAlmostEqual(diagnostics["initial_probability"], 1.0)

        self.assertAlmostEqual(diagnostics["candidate_probability"], 1.0)

        self.assertAlmostEqual(diagnostics["initial_expected_yield"], 1.0)

        self.assertAlmostEqual(diagnostics["candidate_expected_yield"], 1.5)

        unchanged = refine_probability_allocation(
            sim,
            2.2 * u.day,
            mode,
            initial,
            thresholds,
        )

        np.testing.assert_array_equal(
            unchanged.to_value(u.day),
            initial.to_value(u.day),
        )

        diagnostics = sim._life_slsqp_secondary_optimization

        self.assertFalse(diagnostics["solver_attempted"])
        self.assertFalse(diagnostics["accepted"])

        self.assertEqual(
            diagnostics["reason"],
            "no_redistributable_time",
        )

    def test_life_slsqp_expected_yield_fallback(self):
        """Preserve probability priority during dynamic optimization."""
        survey, mode = self._make_life_scheduler()

        survey.Observatory.settlingTime = 0.0 * u.day
        mode["syst"]["ohTime"] = 0.0 * u.day
        mode["timeMultiplier"] = 1.0

        tk = survey.TimeKeeping
        tk.missionStart = tk.currentTimeAbs.copy()
        tk.missionLife = 5.0 * u.day
        tk.missionPortion = 1.0
        tk.OBendTimes = np.array([5.0]) * u.day

        grid = np.arange(0.0, 5.25, 0.25)
        survey.koTimes = tk.missionStart + grid * u.day

        visible = np.ones((4, grid.size), dtype=bool)
        visible[2, grid < 2.0] = False
        survey.koMaps["nuller"] = visible

        matrices = [
            np.array([[1.0], [np.inf]]) * u.day,
            np.array([[0.5], [np.inf]]) * u.day,
            np.array([[np.inf], [1.0]]) * u.day,
            np.empty((2, 0)) * u.day,
        ]

        survey.Completeness.get_ppop_detection_times = Mock(
            side_effect=lambda tl, sInd, mode: matrices[sInd]
        )

        survey.configure_life_chronological_policy(
            policy="lookahead",
            objective="P",
        )

        config = survey._life_lookahead_config

        config.update(
            policy="slsqp",
            slsqp_static_opt_times=False,
            slsqp_n_bins=400,
            slsqp_warm_allocation=np.array([1.0, 0.5, 1.0, 0.0]),
            slsqp_eligible=np.array([True, True, True, False]),
            slsqp_random_seed=42,
        )

        config["covered"][:] = [True, False]

        def mock_refine(sim, budget, mode, initial, **kwargs):
            return initial.copy()

        with patch(
            "EXOSIMS.util.LIFEScheduling.refine_life_slsqp",
            side_effect=mock_refine,
        ) as optimizer:

            # A future probability improvement remains feasible.
            action = survey._life_lookahead_search(0.0, frozenset({0}))

            self.assertIsNone(action)

            self.assertEqual(
                optimizer.call_args.kwargs["objective"],
                "P",
            )

            # Probability saturation permits expected-yield optimization.
            config["covered"][:] = True

            action = survey._life_lookahead_search(3.5, frozenset({0, 2}))

            self.assertIsNotNone(action)
            self.assertEqual(action[0], 1)
            self.assertAlmostEqual(action[1], 0.5)

            self.assertEqual(
                optimizer.call_args.kwargs["objective"],
                "E",
            )

            self.assertTrue(np.all(config["covered"]))
            self.assertEqual(config["objective"], "P")

            # Termination is valid after exhausting productive targets.
            self.assertIsNone(survey._life_lookahead_search(4.25, frozenset({0, 1, 2})))

    def test_life_lookahead_expected_yield_fallback(self):
        """Preserve probability priority and continue with expected yield."""
        survey, mode = self._make_life_scheduler()

        survey.Observatory.settlingTime = 0.0 * u.day
        mode["syst"]["ohTime"] = 0.0 * u.day
        mode["timeMultiplier"] = 1.0

        tk = survey.TimeKeeping
        tk.missionStart = tk.currentTimeAbs.copy()
        tk.missionLife = 5.0 * u.day
        tk.missionPortion = 1.0
        tk.OBendTimes = np.array([5.0]) * u.day

        grid = np.arange(0.0, 5.25, 0.25)
        survey.koTimes = tk.missionStart + grid * u.day

        visible = np.ones((4, grid.size), dtype=bool)
        visible[2, grid < 2.0] = False
        survey.koMaps["nuller"] = visible

        matrices = [
            np.array([[1.0], [np.inf]]) * u.day,
            np.array([[0.5], [np.inf]]) * u.day,
            np.array([[np.inf], [1.0]]) * u.day,
            np.empty((2, 0)) * u.day,
        ]

        survey.Completeness.get_ppop_detection_times = Mock(
            side_effect=lambda tl, sInd, mode: matrices[sInd]
        )

        for depth in (1, 2, 3, 5):
            with self.subTest(depth=depth):
                survey.configure_life_chronological_policy(
                    policy="lookahead",
                    depth=depth,
                    objective="P",
                )

                config = survey._life_lookahead_config
                config["covered"][:] = [True, False]

                # Probability remains improvable at a future epoch.
                self.assertIsNone(survey._life_lookahead_search(0.0, frozenset({0})))

                epoch, actions = survey._life_future_actions(0.0, frozenset({0}))

                self.assertGreater(epoch, 0.0)
                self.assertEqual({action[0] for action in actions}, {2})

                # Once all universes are covered, continue with E.
                config["covered"][:] = True

                action = survey._life_lookahead_search(3.5, frozenset({0, 2}))

                self.assertIsNotNone(action)
                self.assertEqual(action[0], 1)
                self.assertAlmostEqual(action[1], 0.5)

                self.assertTrue(np.all(config["covered"]))
                self.assertEqual(config["objective"], "P")

                # No remaining productive targets.
                self.assertIsNone(
                    survey._life_lookahead_search(4.25, frozenset({0, 1, 2}))
                )

    def test_life_lookahead_closing_visibility_window(self):
        """Verify that lookahead can preserve a closing visibility window."""
        survey, mode = self._make_life_scheduler()

        survey.Observatory.settlingTime = 0.0 * u.day
        mode["syst"]["ohTime"] = 0.0 * u.day
        mode["timeMultiplier"] = 1.0

        tk = survey.TimeKeeping

        tk.missionStart = tk.currentTimeAbs.copy()
        tk.missionLife = 6.0 * u.day
        tk.missionPortion = 1.0
        tk.OBendTimes = np.array([6.0]) * u.day

        grid = np.arange(0.0, 6.25, 0.25)

        survey.koTimes = tk.missionStart + grid * u.day

        visible = np.ones(
            (4, grid.size),
            dtype=bool,
        )

        # Star B becomes unavailable after day one.
        visible[1, grid > 1.0] = False

        survey.koMaps["nuller"] = visible

        matrices = [
            np.array([[2.0, 2.0, 2.0]]) * u.day,
            np.array([[0.75]]) * u.day,
            np.array([[3.0]]) * u.day,
            np.empty((1, 0)) * u.day,
        ]

        survey.Completeness.get_ppop_detection_times = Mock(
            side_effect=lambda tl, sInd, mode: matrices[sInd]
        )

        for depth, expected in ((1, 0), (2, 1), (3, 1), (5, 1)):
            with self.subTest(depth=depth):
                survey.configure_life_lookahead(
                    depth=depth,
                    beam_width=8,
                )

                action = survey._life_lookahead_search(
                    0.0,
                    frozenset(),
                )

                self.assertEqual(action[0], expected)

                # Hypothetical search must not change mission state.
                np.testing.assert_array_equal(
                    survey.starVisits,
                    np.zeros(4),
                )

                self.assertEqual(
                    tk.currentTimeNorm,
                    0.0 * u.day,
                )

        # The configured k=5 scheduler executes only its first decision.
        _, sInd, exposure, slew = survey.next_target(
            None,
            mode,
        )

        self.assertEqual(sInd, 1)
        self.assertAlmostEqual(exposure.to_value(u.day), 0.75)
        self.assertEqual(slew, 0.0 * u.day)
        self.assertEqual(survey.starVisits[1], 1)

    def test_full_life_chronological_lookahead(self):
        """Exercise chronological scheduling with native LIFE modules."""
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
            cherryPickStars=["STAR_A", "STAR_B", "STAR_C"],
        )

        configurations = (
            ("greedy", 1, "E"),
            ("lookahead", 1, "E"),
            ("lookahead", 2, "E"),
            ("lookahead", 3, "E"),
            ("lookahead", 5, "E"),
            ("lookahead", 1, "P"),
            ("lookahead", 2, "P"),
            ("lookahead", 3, "P"),
            ("slsqp", 1, "E"),
            ("slsqp", 1, "P"),
            ("ayo", 1, "E"),
            ("ayo", 1, "P"),
            ("random", 1, "E"),
            ("linearj", 2, "E"),
            ("linearj", 2, "P"),
            ("linearj_native", 2, "E"),
            ("linearj_native", 2, "P"),
            ("linearj_scaled", 2, "E"),
            ("linearj_scaled", 2, "P"),
            ("linearj_native_revisit", 2, "E"),
            ("linearj_scaled_revisit", 2, "P"),
            ("linearj_exosims", 2, "E"),
            ("linearj_exosims", 2, "P"),
            ("lifesimft_greedy", 1, "E"),
            ("lifesimft_greedy", 1, "P"),
            ("lifesimft_greedy_window", 1, "E"),
            ("lifesimft_greedy_window", 1, "P"),
            ("ayo_window", 1, "E"),
            ("ayo_window", 1, "P"),
            ("slsqp_window", 1, "E"),
            ("slsqp_window", 1, "P"),
        )

        for policy, depth, objective in configurations:
            with self.subTest(policy=policy, depth=depth, objective=objective):
                survey = LIFESurveySimulation(**deepcopy(specs))

                tl = survey.TargetList

                if policy in ("greedy", "random", "slsqp", "slsqp_window", "linearj_native", "linearj_scaled", "linearj_native_revisit", "linearj_scaled_revisit", "linearj_exosims"):
                    for sInd in range(tl.nStars):
                        matrix = survey.Completeness.get_ppop_detection_times(
                            tl,
                            sInd,
                            tl.filter_mode,
                        )

                        finite = matrix[np.isfinite(matrix)]

                        if finite.size:
                            tl.int_tmin[sInd] = 1.01 * np.min(finite)

                if policy in ("linearj_native", "linearj_scaled", "linearj_native_revisit", "linearj_scaled_revisit", "linearj_exosims"):
                    # Test reference times were deliberately set above, so
                    # update the synthetic eligibility filter consistently.
                    survey.intTimeFilterInds = np.flatnonzero(
                        np.isfinite(tl.int_tmin.to_value(u.day))
                        & (tl.int_tmin.to_value(u.day) > 0)
                    )

                if policy.endswith("_revisit") or policy == "linearj_exosims":
                    survey.revisit_wait = 0.1 * u.day
                    survey.nVisitsMax = 2

                if policy == "linearj_exosims":
                    from EXOSIMS.util.LIFELinearJReference import build_star_visit_table
                    references = tl.int_tmin.to_value(u.day).copy()
                    references[~np.isin(np.arange(tl.nStars),survey.intTimeFilterInds)] = np.nan
                    sample_ids = np.arange(min(2,survey.Completeness.PlanetPopulation.ppop_total_universes))
                    tables = [
                        build_star_visit_table(survey.Completeness,tl,i,tl.filter_mode,
                            references[i],survey.Completeness.get_ppop_detection_times(tl,i,tl.filter_mode).to_value(u.day),
                            sample_ids,cap=2)
                        for i in range(tl.nStars)
                    ]
                    survey._life_reference_visit_tables=dict(reference=references,
                        counts=np.stack([x[0] for x in tables]),first=np.stack([x[1] for x in tables]))

                survey.configure_life_chronological_policy(
                    policy=policy,
                    depth=depth,
                    beam_width=8,
                    random_seed=42,
                    n_bins=400,
                    objective=objective,
                    linearj_depth=depth if policy in ("linearj", "linearj_native", "linearj_scaled", "linearj_native_revisit", "linearj_scaled_revisit", "linearj_exosims") else 2,
                )

                self.assertEqual(
                    survey._life_lookahead_config["objective"],
                    objective,
                )

                self.assertEqual(
                    len(survey._life_lookahead_config["options"]),
                    survey.TargetList.nStars,
                )

                survey.run_sim()

                if policy in (
                    "lifesimft_greedy_window",
                    "ayo_window",
                    "slsqp_window",
                    "linearj",
                    "linearj_native",
                    "linearj_scaled",
                    "linearj_native_revisit",
                    "linearj_scaled_revisit",
                    "linearj_exosims",
                ):
                    visits = survey._life_lookahead_config["windowed_visits"]

                    self.assertEqual(len(survey.DRM), len(visits))

                    if policy in ("linearj_native", "linearj_scaled", "linearj_native_revisit", "linearj_scaled_revisit", "linearj_exosims"):
                        reference = survey._life_lookahead_config["linearj_reference_times"]
                        for visit in visits:
                            self.assertEqual(visit.exposure, reference[visit.star] * survey._life_lookahead_config.get("linearj_scale", 1.0))

                    for drm, visit in zip(survey.DRM, visits):
                        self.assertEqual(drm["star_ind"], visit.star)

                        self.assertAlmostEqual(
                            drm["arrival_time"].to_value(u.day),
                            visit.departure,
                            places=8,
                        )

                        self.assertAlmostEqual(
                            drm["det_time"].to_value(u.day),
                            visit.exposure,
                            places=8,
                        )

                self.assertGreater(len(survey.DRM), 0)

                self.assertTrue(np.all(survey.starVisits <= (2 if policy.endswith("_revisit") or policy == "linearj_exosims" else 1)))

                self.assertLessEqual(
                    survey.TimeKeeping.currentTimeNorm,
                    10.0 * u.day,
                )

                mode = survey.TargetList.filter_mode

                overhead = survey.Observatory.settlingTime + mode["syst"]["ohTime"]

                multiplier = mode["timeMultiplier"]
                grid = survey.koTimes.tai.mjd

                visible = survey.koMaps[mode["syst"]["name"]]

                previous_end = 0.0 * u.day

                for drm in survey.DRM:
                    arrival = drm["arrival_time"]
                    exposure = drm["det_time"]

                    start = arrival + overhead
                    end = start + multiplier * exposure

                    self.assertGreaterEqual(
                        arrival.to_value(u.day) + 1e-9,
                        previous_end.to_value(u.day),
                    )

                    self.assertGreater(
                        exposure,
                        0.0 * u.day,
                    )

                    self.assertLessEqual(
                        exposure * multiplier,
                        survey.OpticalSystem.intCutoff,
                    )

                    start_mjd = (survey.TimeKeeping.missionStart + start).tai.mjd

                    end_mjd = (survey.TimeKeeping.missionStart + end).tai.mjd

                    self.assertGreaterEqual(
                        start_mjd,
                        grid[0],
                    )

                    self.assertLessEqual(
                        end_mjd,
                        grid[-1],
                    )

                    lo = max(
                        np.searchsorted(grid, start_mjd) - 1,
                        0,
                    )

                    hi = min(
                        np.searchsorted(grid, end_mjd) + 1,
                        grid.size,
                    )

                    self.assertTrue(
                        np.all(
                            visible[
                                drm["star_ind"],
                                lo:hi,
                            ]
                        )
                    )

                    previous_end = end

    def test_life_slsqp_chronological_recovery(self):
        """Recover additional targets while preserving objective priority."""
        from EXOSIMS.util.LIFEScheduling import (
            slsqp_recovery_actions,
        )

        survey, mode = self._make_life_scheduler()

        survey.Observatory.settlingTime = 0.0 * u.day
        mode["syst"]["ohTime"] = 0.0 * u.day
        mode["timeMultiplier"] = 1.0

        tk = survey.TimeKeeping
        tk.missionStart = tk.currentTimeAbs.copy()
        tk.missionLife = 5.0 * u.day
        tk.missionPortion = 1.0
        tk.OBendTimes = np.array([5.0]) * u.day

        grid = np.arange(0.0, 5.25, 0.25)
        survey.koTimes = tk.missionStart + grid * u.day

        visible = np.ones((4, grid.size), dtype=bool)
        visible[2, grid < 2.0] = False

        survey.koMaps["nuller"] = visible

        matrices = [
            np.array([[1.0], [np.inf]]) * u.day,
            np.array([[0.5], [np.inf]]) * u.day,
            np.array([[np.inf], [1.0]]) * u.day,
            np.array([[0.25], [np.inf]]) * u.day,
        ]

        survey.Completeness.get_ppop_detection_times = Mock(
            side_effect=lambda tl, sInd, mode: matrices[sInd]
        )

        initial = np.array([1.0, 0.5, 0.0, 0.0]) * u.day

        survey.optimize_life_expected_yield = Mock(return_value=initial)

        with patch(
            "EXOSIMS.util.LIFEScheduling.refine_probability_allocation",
            return_value=initial,
        ):
            survey.configure_life_chronological_policy(
                policy="slsqp",
                objective="P",
                recover_unused_time=True,
            )

        config = survey._life_lookahead_config

        survey.starVisits[0] = 1
        config["covered"][:] = [True, False]
        config["recovery_covered"][:] = [True, False]

        tk.currentTimeNorm = 1.0 * u.day
        tk.currentTimeAbs = tk.missionStart + 1.0 * u.day

        def mock_refine(sim, budget, mode, initial, **kwargs):
            return initial.copy()

        with patch(
            "EXOSIMS.util.LIFEScheduling.refine_life_slsqp",
            side_effect=mock_refine,
        ):
            # Wait for an excluded target that improves probability.
            self.assertIsNone(survey._life_lookahead_search(1.0, frozenset({0})))

            epoch, actions, recovered = slsqp_recovery_actions(
                survey, 1.0, frozenset({0})
            )

            self.assertTrue(recovered)
            self.assertGreater(epoch, 2.0)
            self.assertEqual(actions[0][0], 2)

            self.assertEqual(config["recovery_visits"], [])

            # Verify that mission advancement uses the recovery epoch.
            tk.allocate_time = Mock(return_value=True)
            survey.defaultAddExoplanetObsTime = False

            self.assertTrue(survey.advance_life_mission(mode))

            wait_time = tk.allocate_time.call_args.args[0]

            self.assertAlmostEqual(
                wait_time.to_value(u.day),
                epoch - 1.0,
            )

            tk.currentTimeNorm = epoch * u.day
            tk.currentTimeAbs = tk.missionStart + epoch * u.day

            _, sInd, exposure, _ = survey.next_target(None, mode)

            self.assertEqual(sInd, 2)
            self.assertTrue(np.all(config["covered"]))
            self.assertTrue(np.all(config["recovery_covered"]))
            self.assertEqual(len(config["recovery_visits"]), 1)

            # Once saturated, retain primary SLSQP-E.
            tk.currentTimeNorm = 3.5 * u.day
            tk.currentTimeAbs = tk.missionStart + 3.5 * u.day

            _, sInd, exposure, _ = survey.next_target(2, mode)

            self.assertEqual(sInd, 1)
            self.assertEqual(len(config["recovery_visits"]), 1)

            # Recover another excluded target after exhaustion.
            tk.currentTimeNorm = 4.25 * u.day
            tk.currentTimeAbs = tk.missionStart + 4.25 * u.day

            _, sInd, exposure, _ = survey.next_target(1, mode)

            self.assertEqual(sInd, 3)
            self.assertEqual(len(config["recovery_visits"]), 2)

            self.assertIsNone(
                survey._life_lookahead_search(4.75, frozenset({0, 1, 2, 3}))
            )

        np.testing.assert_array_equal(
            config["planned_allocation"],
            [1.0, 0.5, 0.0, 0.0],
        )

    def test_life_static_probability_priority(self):
        """Prioritize marginal probability before expected yield."""
        from EXOSIMS.util.LIFEScheduling import (
            static_probability_actions,
        )

        survey, mode = self._make_life_scheduler()

        survey.Observatory.settlingTime = 0.0 * u.day
        mode["syst"]["ohTime"] = 0.0 * u.day
        mode["timeMultiplier"] = 1.0

        tk = survey.TimeKeeping
        tk.missionStart = tk.currentTimeAbs.copy()
        tk.missionLife = 5.0 * u.day
        tk.missionPortion = 1.0
        tk.OBendTimes = np.array([5.0]) * u.day

        grid = np.arange(0.0, 5.25, 0.25)
        survey.koTimes = tk.missionStart + grid * u.day

        visible = np.ones((4, grid.size), dtype=bool)
        visible[2, grid < 2.0] = False

        survey.koMaps["nuller"] = visible

        survey.TargetList.Name = np.array(["0", "1", "2", "3"])

        survey.Completeness.PlanetPopulation = SimpleNamespace(get_ppop_star_id=int)

        matrices = [
            np.array([[1.0], [np.inf]]) * u.day,
            np.array([[0.5], [np.inf]]) * u.day,
            np.array([[np.inf], [1.0]]) * u.day,
            np.empty((2, 0)) * u.day,
        ]

        survey.Completeness.get_ppop_detection_times = Mock(
            side_effect=lambda tl, sInd, mode: matrices[sInd]
        )

        allocation = np.array([1.0, 0.5, 1.0, 0.0])

        with patch(
            "EXOSIMS.util.LIFEScheduling.allocate_greedy",
            return_value=allocation,
        ):
            survey.configure_life_chronological_policy(
                policy="lifesimft_greedy",
                objective="P",
            )

        config = survey._life_lookahead_config

        config["covered"][:] = [True, False]

        # Star 1 is immediately available but adds no P.
        # Star 2 becomes available later and improves P.
        self.assertIsNone(survey._life_lookahead_search(1.0, frozenset({0})))

        epoch, actions, recovered = static_probability_actions(
            survey, 1.0, frozenset({0})
        )

        self.assertGreater(epoch, 2.0)
        self.assertEqual(actions[0][0], 2)
        self.assertFalse(recovered)

        # Hypothetical searches must not change coverage.
        np.testing.assert_array_equal(
            config["covered"],
            [True, False],
        )

        # After saturation, the remaining allocated star
        # must be observed for expected yield.
        config["covered"][:] = True

        action = survey._life_lookahead_search(3.5, frozenset({0, 2}))

        self.assertIsNotNone(action)
        self.assertEqual(action[0], 1)
        self.assertAlmostEqual(action[1], 0.5)

        self.assertEqual(config["objective"], "P")

        np.testing.assert_array_equal(
            config["planned_allocation"],
            allocation,
        )

        self.assertIsNone(survey._life_lookahead_search(4.25, frozenset({0, 1, 2})))

    def test_life_chronological_recovery(self):
        """Recover productive unvisited targets after allocation failure."""
        from EXOSIMS.util.LIFEScheduling import (
            recovery_future_actions,
        )

        survey, mode = self._make_life_scheduler()

        survey.Observatory.settlingTime = 0.0 * u.day
        mode["syst"]["ohTime"] = 0.0 * u.day
        mode["timeMultiplier"] = 1.0

        tk = survey.TimeKeeping
        tk.missionStart = tk.currentTimeAbs.copy()
        tk.missionLife = 5.0 * u.day
        tk.missionPortion = 1.0
        tk.OBendTimes = np.array([5.0]) * u.day

        grid = np.arange(0.0, 5.25, 0.25)
        survey.koTimes = tk.missionStart + grid * u.day

        visible = np.ones((4, grid.size), dtype=bool)

        visible[0, :] = False
        visible[2, grid < 2.0] = False

        survey.koMaps["nuller"] = visible

        survey.TargetList.Name = np.array(["0", "1", "2", "3"])

        survey.Completeness.PlanetPopulation = SimpleNamespace(get_ppop_star_id=int)

        matrices = [
            np.array([[1.0], [np.inf]]) * u.day,
            np.array([[0.5], [np.inf]]) * u.day,
            np.array([[np.inf], [1.0]]) * u.day,
            np.empty((2, 0)) * u.day,
        ]

        survey.Completeness.get_ppop_detection_times = Mock(
            side_effect=lambda tl, sInd, mode: matrices[sInd]
        )

        with patch(
            "EXOSIMS.util.LIFEScheduling.allocate_greedy",
            return_value=np.array([1.0, 0.0, 0.0, 0.0]),
        ):
            survey.configure_life_chronological_policy(
                policy="lifesimft_greedy",
                objective="P",
            )

            self.assertIsNone(survey._life_lookahead_search(0.0, frozenset()))

            survey.configure_life_chronological_policy(
                policy="lifesimft_greedy",
                objective="P",
                recover_unused_time=True,
            )

        config = survey._life_lookahead_config

        # Recover an unallocated target.
        action = survey._life_lookahead_search(0.0, frozenset())

        self.assertIsNotNone(action)
        self.assertEqual(action[0], 1)
        self.assertAlmostEqual(action[1], 0.5)

        _, sInd, exposure, _ = survey.next_target(None, mode)

        self.assertEqual(sInd, 1)

        np.testing.assert_array_equal(
            config["recovery_covered"],
            [True, False],
        )

        self.assertEqual(len(config["recovery_visits"]), 1)

        # Preserve future probability opportunities.
        epoch, actions = recovery_future_actions(
            survey,
            exposure.to_value(u.day),
            frozenset({1}),
        )

        self.assertGreater(epoch, 2.0)

        self.assertEqual({action[0] for action in actions}, {2})

        # Terminate when no productive target remains.
        epoch, actions = recovery_future_actions(survey, 4.0, frozenset({0, 1, 2}))

        self.assertIsNone(epoch)
        self.assertEqual(actions, [])

        np.testing.assert_array_equal(
            config["planned_allocation"],
            [1.0, 0.0, 0.0, 0.0],
        )

    def test_lifesimft_greedy_objective_dispatch(self):
        """Verify distinct E/P allocations through the scheduler interface."""
        survey, mode = self._make_life_scheduler()

        survey.Observatory.settlingTime = 0.0 * u.day
        mode["syst"]["ohTime"] = 0.0 * u.day
        mode["timeMultiplier"] = 1.0

        tk = survey.TimeKeeping
        tk.missionStart = tk.currentTimeAbs.copy()
        tk.missionLife = 2.1 * u.day
        tk.missionPortion = 1.0
        tk.OBendTimes = np.array([2.1]) * u.day

        grid = np.array([0.0, 1.0, 2.1])
        survey.koTimes = tk.missionStart + grid * u.day

        survey.koMaps["nuller"] = np.ones((4, grid.size), dtype=bool)

        survey.TargetList.Name = np.array(["0", "1", "2", "3"])

        survey.Completeness.PlanetPopulation = SimpleNamespace(get_ppop_star_id=int)

        matrices = [
            np.array([[1], [1], [np.inf], [np.inf]]) * u.day,
            np.array([[1], [1], [np.inf], [np.inf]]) * u.day,
            np.array([[np.inf], [np.inf], [1], [1]]) * u.day,
            np.empty((4, 0)) * u.day,
        ]

        survey.Completeness.get_ppop_detection_times = Mock(
            side_effect=lambda tl, sInd, mode: matrices[sInd]
        )

        for objective, expected in (
            ("E", [0, 1]),
            ("P", [0, 2]),
        ):
            with self.subTest(objective=objective):
                survey.configure_life_chronological_policy(
                    policy="lifesimft_greedy",
                    objective=objective,
                )

                config = survey._life_lookahead_config

                allocation = config["planned_allocation"]

                np.testing.assert_array_equal(
                    np.flatnonzero(allocation),
                    expected,
                )

                self.assertLessEqual(allocation.sum(), 2.1)

                action = survey._life_lookahead_search(
                    0.0,
                    frozenset(),
                )

                self.assertIn(action[0], expected)

                self.assertAlmostEqual(action[1], allocation[action[0]])

    def test_life_greedy_differs_from_lookahead_one(self):
        """Distinguish completeness and yield-efficiency policies."""
        survey, mode = self._make_life_scheduler()

        tk = survey.TimeKeeping

        tk.missionStart = tk.currentTimeAbs.copy()
        tk.missionLife = 6.0 * u.day
        tk.missionPortion = 1.0
        tk.OBendTimes = np.array([6.0]) * u.day

        grid = np.arange(0.0, 6.25, 0.25)

        survey.koTimes = tk.missionStart + grid * u.day

        survey.koMaps["nuller"] = np.ones(
            (4, grid.size),
            dtype=bool,
        )

        matrices = [
            np.array(
                [
                    [1.0, 1.0, 1.0],
                    [2.0, np.inf, np.inf],
                ]
            )
            * u.day,
            np.array([[2.0], [2.0]]) * u.day,
            np.empty((2, 0)) * u.day,
            np.empty((2, 0)) * u.day,
        ]

        survey.Completeness.get_ppop_detection_times = Mock(
            side_effect=lambda tl, sInd, mode: matrices[sInd]
        )

        survey.configure_life_chronological_policy(
            policy="greedy",
        )

        greedy = survey._life_lookahead_search(
            0.0,
            frozenset(),
        )

        config = survey._life_lookahead_config

        np.testing.assert_allclose(
            config["options"][0][0],
            [1.0],
        )

        np.testing.assert_allclose(
            config["options"][1][0],
            [2.0],
        )

        self.assertEqual(greedy[0], 1)
        self.assertAlmostEqual(greedy[1], 2.0)

        next_greedy = survey._life_lookahead_search(
            0.0,
            frozenset({1}),
        )

        self.assertEqual(next_greedy[0], 0)
        self.assertAlmostEqual(next_greedy[1], 1.0)
        survey.configure_life_chronological_policy(
            policy="lookahead",
            depth=1,
        )

        lookahead = survey._life_lookahead_search(
            0.0,
            frozenset(),
        )

        self.assertEqual(greedy[0], 1)
        self.assertEqual(lookahead[0], 0)

        for _ in range(2):
            survey.configure_life_chronological_policy(
                policy="random",
                random_seed=42,
            )

            config = survey._life_lookahead_config

            np.testing.assert_allclose(
                config["options"][0][0],
                [1.0],
            )

            np.testing.assert_allclose(
                config["options"][1][0],
                [2.0],
            )

            action = survey._life_lookahead_search(
                0.0,
                frozenset(),
            )

            expected_star = min(
                (0, 1),
                key=lambda i: config["random_priority"][i],
            )

            self.assertEqual(action[0], expected_star)

            self.assertAlmostEqual(
                action[1],
                survey.TargetList.int_tmin[expected_star].to_value(u.day),
            )

            if _ == 0:
                first_action = action
            else:
                self.assertEqual(action, first_action)

        np.testing.assert_array_equal(
            survey.starVisits,
            np.zeros(4),
        )

        self.assertEqual(tk.currentTimeNorm, 0.0 * u.day)

    def test_next_target_selection_bookkeeping(self):
        """Select a target without allocating observation time."""
        survey, mode = self._make_life_scheduler()

        DRM, sInd, intTime, waitTime = survey.next_target(
            None,
            mode,
        )

        self.assertEqual(DRM, {})
        self.assertEqual(sInd, 3)
        self.assertEqual(intTime, 4.0 * u.day)
        self.assertEqual(waitTime, 0.0 * u.day)

        np.testing.assert_array_equal(
            survey.starVisits,
            np.array([0, 0, 0, 1]),
        )

        self.assertAlmostEqual(
            survey.lastObsTimes[3].to_value(u.day),
            0.3,
        )

        self.assertEqual(
            survey.TimeKeeping.currentTimeNorm,
            0.0 * u.day,
        )

        survey.TimeKeeping.get_ObsDetectionMaxIntTime.assert_called_once()

        self.assertFalse(hasattr(survey, "SimulatedUniverse"))

    def test_next_target_invalid_integration_times(self):
        """Exclude nonpositive and nonfinite science integration times."""
        survey, mode = self._make_life_scheduler()

        for invalid in (0.0, -1.0, np.nan, np.inf):
            with self.subTest(invalid=invalid):
                survey.starVisits[:] = 0
                survey.TargetList.int_tmin[3] = invalid * u.day

                _, sInd, intTime, _ = survey.next_target(
                    None,
                    mode,
                )

                self.assertEqual(sInd, 2)
                self.assertEqual(intTime, 3.0 * u.day)

    def test_next_target_time_budget(self):
        """Exclude exposures exceeding any mission-time constraint."""
        survey, mode = self._make_life_scheduler()

        survey.TimeKeeping.get_ObsDetectionMaxIntTime.return_value = (
            5.0 * u.day,
            2.5 * u.day,
            4.0 * u.day,
        )

        _, sInd, intTime, _ = survey.next_target(None, mode)

        self.assertEqual(sInd, 1)
        self.assertEqual(intTime, 2.0 * u.day)

    def test_next_target_integration_cutoff(self):
        """Apply the integration cutoff to the multiplied exposure."""
        survey, mode = self._make_life_scheduler()

        survey.OpticalSystem.intCutoff = 5.0 * u.day

        _, sInd, intTime, _ = survey.next_target(None, mode)

        self.assertEqual(sInd, 2)
        self.assertEqual(intTime, 3.0 * u.day)

    def test_next_target_intermediate_keepout(self):
        """Reject a target entering keepout during its exposure."""
        survey, mode = self._make_life_scheduler()

        survey.koMaps["nuller"][3, 3] = False

        _, sInd, intTime, _ = survey.next_target(None, mode)

        self.assertEqual(sInd, 2)
        self.assertEqual(intTime, 3.0 * u.day)

    def test_next_target_multiplier_keepout(self):
        """Include timeMultiplier when checking observation visibility."""
        survey, mode = self._make_life_scheduler()

        survey.koMaps["nuller"][3, 5] = False

        _, sInd, intTime, _ = survey.next_target(None, mode)

        self.assertEqual(sInd, 2)
        self.assertEqual(intTime, 3.0 * u.day)

    def test_next_target_keepout_map_boundary(self):
        """Reject exposures extending beyond available keepout samples."""
        survey, mode = self._make_life_scheduler()

        survey.koTimes = survey.koTimes[:6]
        survey.koMaps["nuller"] = survey.koMaps["nuller"][:, :6]

        _, sInd, intTime, _ = survey.next_target(None, mode)

        self.assertEqual(sInd, 2)
        self.assertEqual(intTime, 3.0 * u.day)

    def test_next_target_exhausted(self):
        """Return no target when all eligible stars have been visited."""
        survey, mode = self._make_life_scheduler()

        survey.starVisits[:] = 1

        result = survey.next_target(None, mode)

        self.assertEqual(result, ({}, None, None, None))

        survey.Completeness.get_ppop_detection_statistics.assert_not_called()

    def test_next_target_no_available_budget(self):
        """Return no target when no science integration time remains."""
        survey, mode = self._make_life_scheduler()

        survey.TimeKeeping.get_ObsDetectionMaxIntTime.return_value = (
            5.0 * u.day,
            0.0 * u.day,
            5.0 * u.day,
        )

        result = survey.next_target(None, mode)

        self.assertEqual(result, ({}, None, None, None))

        np.testing.assert_array_equal(
            survey.starVisits,
            np.zeros(4, dtype=int),
        )

    def _make_life_mission_loop(self):
        """Construct a mission loop with real time allocation."""
        survey, mode = self._make_life_scheduler()

        survey.TargetList.Name = np.array(["STAR_A", "STAR_B", "STAR_C", "STAR_D"])

        survey.intTimeFilterInds = np.array([0, 1])

        survey.SimulatedUniverse = SimpleNamespace(
            plan2star=np.array([0]),
        )

        survey.TimeKeeping = TimeKeeping(
            missionStart=60634.0,
            missionLife=(10.0 * u.day).to_value(u.year),
            missionPortion=1.0,
            verbose=False,
        )

        survey.fZ_unit = 1 / u.arcsec**2
        survey.JEZ_unit = u.ph / u.s / u.m**2 / u.arcsec**2

        survey.DRM = []
        survey.defaultAddExoplanetObsTime = True
        survey.logger = Mock()
        survey.vprint = Mock()

        survey.observation_characterization = Mock(
            side_effect=AssertionError("Characterization must not be executed."),
        )

        survey.scheduleRevisit = Mock(
            side_effect=AssertionError("Revisit scheduling must not be executed."),
        )

        def observe(sInd, intTime, mode):
            """Return controlled detection outputs after allocating time."""
            duration = (
                intTime * mode["timeMultiplier"]
                + survey.Observatory.settlingTime
                + mode["syst"]["ohTime"]
            )

            self.assertTrue(survey.TimeKeeping.allocate_time(duration, True))

            n_planets = np.count_nonzero(survey.SimulatedUniverse.plan2star == sInd)

            return (
                np.ones(n_planets, dtype=int),
                2.0 * survey.fZ_unit,
                np.ones(n_planets) * survey.JEZ_unit,
                {
                    "WA": np.full(n_planets, 0.1) * u.arcsec,
                    "dMag": np.full(n_planets, 20.0),
                },
                np.full(n_planets, 7.0),
                False,
            )

        survey.observation_detection = Mock(side_effect=observe)

        return survey, mode

    def test_run_sim_detection_only(self):
        """Execute populated and empty target observations."""
        survey, mode = self._make_life_mission_loop()

        survey.run_sim()

        self.assertEqual(len(survey.DRM), 2)

        empty, populated = survey.DRM

        self.assertEqual(empty["star_ind"], 1)
        self.assertEqual(populated["star_ind"], 0)

        self.assertEqual(empty["star_name"], "STAR_B")
        self.assertEqual(populated["star_name"], "STAR_A")

        self.assertEqual(empty["ObsNum"], 1)
        self.assertEqual(populated["ObsNum"], 2)

        self.assertEqual(empty["OB_nb"], 0)
        self.assertEqual(populated["OB_nb"], 0)

        self.assertEqual(empty["det_time"], 2.0 * u.day)
        self.assertEqual(populated["det_time"], 1.0 * u.day)

        self.assertEqual(empty["plan_inds"].size, 0)
        self.assertEqual(empty["det_status"].size, 0)
        self.assertEqual(empty["det_SNR"].size, 0)
        self.assertEqual(empty["det_JEZ"].size, 0)

        np.testing.assert_array_equal(
            populated["plan_inds"],
            np.array([0]),
        )

        np.testing.assert_array_equal(
            populated["det_status"],
            np.array([1]),
        )

        np.testing.assert_array_equal(
            populated["det_SNR"],
            np.array([7.0]),
        )

        for record in survey.DRM:
            self.assertEqual(record["char_time"], 0.0 * u.day)
            self.assertEqual(record["char_params"], {})
            self.assertIsNone(record["char_mode"])
            self.assertEqual(record["FA_det_status"], 0)

            np.testing.assert_array_equal(
                record["char_status"],
                np.zeros(record["plan_inds"].size, dtype=int),
            )

            self.assertNotIn("inst", record["det_mode"])
            self.assertNotIn("syst", record["det_mode"])

        survey.observation_characterization.assert_not_called()
        survey.scheduleRevisit.assert_not_called()

        self.assertEqual(
            survey.observation_detection.call_count,
            2,
        )

        np.testing.assert_array_equal(
            survey.starVisits,
            np.array([1, 1, 0, 0]),
        )

        self.assertAlmostEqual(
            empty["arrival_time"].to_value(u.day),
            0.0,
        )

        self.assertAlmostEqual(
            populated["arrival_time"].to_value(u.day),
            3.3,
        )

        self.assertAlmostEqual(
            empty["exoplanetObsTime"].to_value(u.day),
            3.3,
        )

        self.assertAlmostEqual(
            populated["exoplanetObsTime"].to_value(u.day),
            5.1,
        )

        self.assertAlmostEqual(
            survey.TimeKeeping.currentTimeNorm.to_value(u.day),
            5.1,
        )

        self.assertAlmostEqual(
            survey.TimeKeeping.exoplanetObsTime.to_value(u.day),
            5.1,
        )

    def test_run_sim_no_eligible_targets(self):
        """Terminate without allocating time when targets are exhausted."""
        survey, mode = self._make_life_mission_loop()

        survey.starVisits[:] = 1

        survey.run_sim()

        self.assertEqual(survey.DRM, [])

        self.assertEqual(
            survey.TimeKeeping.currentTimeNorm,
            0.0 * u.day,
        )

        survey.observation_detection.assert_not_called()
        survey.observation_characterization.assert_not_called()
        survey.scheduleRevisit.assert_not_called()

    def test_run_sim_resources_exhausted(self):
        """Do not select targets after mission resources are exhausted."""
        survey, mode = self._make_life_mission_loop()

        tk = survey.TimeKeeping

        self.assertTrue(
            tk.allocate_time(
                tk.missionLife.to(u.day),
                True,
            )
        )

        with patch.object(
            survey,
            "next_target",
            wraps=survey.next_target,
        ) as select_target:
            survey.run_sim()

        select_target.assert_not_called()

        self.assertEqual(survey.DRM, [])
        survey.observation_detection.assert_not_called()

    def test_run_sim_waits_for_visibility(self):
        """Wait for a future visible target with configurable idle accounting."""
        for charge_idle in (True, False):
            with self.subTest(charge_idle=charge_idle):
                survey, mode = self._make_life_mission_loop()

                survey.defaultAddExoplanetObsTime = charge_idle
                survey.intTimeFilterInds = np.array([0])

                survey.koMaps["nuller"][0, :2] = False

                survey.run_sim()

                self.assertEqual(len(survey.DRM), 1)

                record = survey.DRM[0]

                self.assertEqual(record["star_ind"], 0)

                self.assertAlmostEqual(
                    record["arrival_time"].to_value(u.day),
                    2.0,
                )

                self.assertAlmostEqual(
                    survey.TimeKeeping.currentTimeNorm.to_value(u.day),
                    3.8,
                )

                expected_science_time = 3.8 if charge_idle else 1.8

                self.assertAlmostEqual(
                    survey.TimeKeeping.exoplanetObsTime.to_value(u.day),
                    expected_science_time,
                )

                survey.observation_detection.assert_called_once()

    def test_run_sim_no_future_visibility(self):
        """Terminate when no remaining target becomes observable."""
        survey, mode = self._make_life_mission_loop()

        survey.koMaps["nuller"][:] = False

        survey.run_sim()

        self.assertEqual(survey.DRM, [])

        self.assertEqual(
            survey.TimeKeeping.currentTimeNorm,
            0.0 * u.day,
        )

        survey.observation_detection.assert_not_called()

    def test_run_sim_advances_to_next_observing_block(self):
        """Advance across an observing-block boundary and scheduled gap."""
        survey, mode = self._make_life_mission_loop()

        survey.TimeKeeping = TimeKeeping(
            missionStart=60634.0,
            missionLife=(10.0 * u.day).to_value(u.year),
            missionPortion=0.5,
            OBduration=2.0,
            verbose=False,
        )

        survey.defaultAddExoplanetObsTime = False
        survey.intTimeFilterInds = np.array([0])

        survey.koMaps["nuller"][0, :4] = False

        survey.run_sim()

        self.assertEqual(len(survey.DRM), 1)

        record = survey.DRM[0]

        self.assertEqual(record["star_ind"], 0)
        self.assertEqual(record["OB_nb"], 1)

        self.assertAlmostEqual(
            record["arrival_time"].to_value(u.day),
            4.0,
        )

        self.assertAlmostEqual(
            survey.TimeKeeping.currentTimeNorm.to_value(u.day),
            5.8,
        )

        self.assertAlmostEqual(
            survey.TimeKeeping.exoplanetObsTime.to_value(u.day),
            1.8,
        )

    def test_run_sim_no_feasible_remaining_exposure(self):
        """Do not wait for targets that cannot fit the remaining budget."""
        survey, mode = self._make_life_mission_loop()

        survey.TargetList.int_tmin[:] = 12.0 * u.day

        survey.run_sim()

        self.assertEqual(survey.DRM, [])

        self.assertEqual(
            survey.TimeKeeping.currentTimeNorm,
            0.0 * u.day,
        )

        survey.observation_detection.assert_not_called()

    def test_run_sim_non_science_time_mission_boundary(self):
        """Bound reserved non-science time by the remaining mission life."""
        survey, mode = self._make_life_mission_loop()

        survey.TimeKeeping = TimeKeeping(
            missionStart=60634.0,
            missionLife=(10.0 * u.day).to_value(u.year),
            missionPortion=0.5,
            verbose=False,
        )

        survey.intTimeFilterInds = np.array([0])

        tk = survey.TimeKeeping

        self.assertTrue(
            tk.allocate_time(
                7.0 * u.day,
                addExoplanetObsTime=False,
            )
        )

        survey.run_sim()

        self.assertEqual(len(survey.DRM), 1)

        self.assertAlmostEqual(
            survey.DRM[0]["arrival_time"].to_value(u.day),
            7.0,
        )

        self.assertAlmostEqual(
            tk.currentTimeNorm.to_value(u.day),
            10.0,
        )

        self.assertAlmostEqual(
            tk.exoplanetObsTime.to_value(u.day),
            1.8,
        )

    def test_life_sky_grid(self):
        """Check sky-grid dimensions and total solid angle."""
        half_width = 3.0 * u.arcsec

        sky, solid_angles = LIFESurveySimulation.make_life_sky_grid(
            half_width=half_width,
            pixels_per_axis=20,
        )

        self.assertEqual(sky.shape, (400, 2))
        self.assertEqual(solid_angles.shape, (400,))

        expected_solid_angle = 4.0 * half_width.to_value(u.rad) ** 2

        np.testing.assert_allclose(
            solid_angles.sum().to_value(u.sr),
            expected_solid_angle,
            rtol=1e-6,
            atol=1e-12,
        )

    def test_zodiacal_rate_shapes(self):
        """Check output shapes and photon-rate units."""

        survey = make_survey()
        observation = make_observation()
        rates = survey.get_life_zodiacal_rates(**observation)

        self.assertEqual(
            set(rates),
            {"local_left", "local_right", "exozodi_left", "exozodi_right"},
        )

        for rate in rates.values():
            self.assertEqual(rate.shape, (2, 2))
            self.assertTrue(rate.unit.is_equivalent(1 / u.s))
            self.assertTrue(np.all(np.isfinite(rate.value)))
            self.assertTrue(np.all(rate.value >= 0))

    def test_local_zodi_positive(self):
        """Check the local zodiacal contribution is nonzero."""

        survey = make_survey()
        observation = make_observation()
        rates = survey.get_life_zodiacal_rates(**observation)

        self.assertTrue(np.all(rates["local_left"] > 0 / u.s))
        self.assertTrue(np.all(rates["local_right"] > 0 / u.s))

    def test_exozodi_rates_positive(self):
        """Verify that a nonzero dust disk produces detected photon rates."""
        survey = make_survey()
        observation = make_observation()

        rates = survey.get_life_zodiacal_rates(**observation, nEZ=1.0)

        for key in ("exozodi_left", "exozodi_right"):
            self.assertTrue(np.all(rates[key] > 0 / u.s))

    def test_zodiacal_rotation_symmetry(self):
        """Verify 90-degree rotational symmetry for axisymmetric dust."""
        survey = make_survey()
        observation = make_observation()

        observation["rotation_angles"] = np.array([0.0, 90.0]) * u.deg
        rates = survey.get_life_zodiacal_rates(**observation, nEZ=1.0)

        for key, rate in rates.items():
            np.testing.assert_allclose(
                rate[0].to_value(1 / u.s),
                rate[1].to_value(1 / u.s),
                rtol=1e-10,
                atol=0,
                err_msg=f"Rotation invariance failed for {key}",
            )

    def test_zodiacal_bin_width_scaling(self):
        """Verify photon rates scale linearly with spectral-bin widths."""
        survey = make_survey()
        observation = make_observation()

        original = survey.get_life_zodiacal_rates(**observation, nEZ=1.0)

        wider = observation.copy()
        wider["bin_widths"] = 2.0 * observation["bin_widths"]

        doubled = survey.get_life_zodiacal_rates(**wider, nEZ=1.0)

        for key in original:
            np.testing.assert_allclose(
                doubled[key].to_value(1 / u.s),
                2.0 * original[key].to_value(1 / u.s),
                rtol=1e-12,
                atol=0,
            )

    def test_explicit_nez_without_planets(self):
        """Allow a dust disk around a star with no simulated planets."""
        survey = make_survey()
        observation = make_observation()

        survey.SimulatedUniverse.plan2star = np.array([], dtype=int)
        survey.SimulatedUniverse.nEZ = np.array([], dtype=float)

        rates = survey.get_life_zodiacal_rates(**observation, nEZ=1.0)

        self.assertTrue(np.all(rates["exozodi_left"] > 0 / u.s))
        self.assertTrue(np.all(rates["exozodi_right"] > 0 / u.s))

    def test_exozodi_scaling(self):
        """Check that exozodi rates scale linearly with dust level."""

        survey = make_survey()
        observation = make_observation()
        one_zodi = survey.get_life_zodiacal_rates(
            **observation,
            nEZ=1.0,
        )

        three_zodis = survey.get_life_zodiacal_rates(
            **observation,
            nEZ=3.0,
        )

        for key in ("exozodi_left", "exozodi_right"):
            np.testing.assert_allclose(
                three_zodis[key].value,
                3.0 * one_zodi[key].value,
                rtol=1e-12,
                atol=0,
            )

        for key in ("local_left", "local_right"):
            np.testing.assert_allclose(
                three_zodis[key].value,
                one_zodi[key].value,
                rtol=1e-12,
                atol=0,
            )

    def test_zero_exozodi(self):
        """Check zero dust level gives zero exozodiacal emission."""

        survey = make_survey()
        observation = make_observation()
        rates = survey.get_life_zodiacal_rates(
            **observation,
            nEZ=0.0,
        )

        np.testing.assert_allclose(
            rates["exozodi_left"].value,
            0.0,
            atol=1e-14,
        )

        np.testing.assert_allclose(
            rates["exozodi_right"].value,
            0.0,
            atol=1e-14,
        )

        self.assertTrue(np.all(rates["local_left"] > 0 / u.s))

    def test_automatic_system_nez(self):
        """Check extraction of a shared system-level dust value."""

        survey = make_survey()
        observation = make_observation()
        automatic = survey.get_life_zodiacal_rates(**observation)

        explicit = survey.get_life_zodiacal_rates(
            **observation,
            nEZ=1.0,
        )

        for key in automatic:
            np.testing.assert_allclose(
                automatic[key].value,
                explicit[key].value,
                rtol=1e-12,
                atol=0,
            )

    def test_reject_inconsistent_system_nez(self):
        """Reject ambiguous dust levels assigned to the same system."""

        survey = make_survey()
        observation = make_observation()
        survey.SimulatedUniverse.nEZ = np.array([1.0, 3.0])

        with self.assertRaisesRegex(ValueError, "Multiple nEZ"):
            survey.get_life_zodiacal_rates(**observation)

    def test_reject_missing_system_nez(self):
        """Require explicit dust level when no planet record exists."""

        survey = make_survey()
        observation = make_observation()
        survey.SimulatedUniverse.plan2star = np.array([1, 1])

        with self.assertRaisesRegex(ValueError, "No planet-associated"):
            survey.get_life_zodiacal_rates(**observation)

    def test_reject_invalid_star_index(self):
        """Reject indices outside the target list."""

        survey = make_survey()
        observation = make_observation()
        arguments = observation.copy()
        arguments["sInd"] = 4

        with self.assertRaisesRegex(ValueError, "valid target"):
            survey.get_life_zodiacal_rates(**arguments)

    def test_life_reference_rate_provider(self):
        """Validate EXOSIMS integration times for hypothetical planets."""
        survey, inputs = _detection_case()

        TL = LIFETargetList.__new__(LIFETargetList)

        TL.Teff = np.array([5772.0]) * u.K
        TL.radius = np.array([1.0]) * u.Rsun
        TL.dist = np.array([10.0]) * u.pc
        TL.L = np.array([1.0])

        TL.diameter = (2 * (TL.radius / TL.dist).decompose().value * u.rad).to(u.mas)

        TL.PlanetPhysicalModel = LIFEPlanetPhysicalModel(verbose=False)

        survey.TargetList = TL

        OS = survey.OpticalSystem

        wavelengths = inputs["wavelengths"]
        widths = inputs["bin_widths"]
        mode = inputs["mode"]

        fZ = 1.0 / u.arcsec**2
        JEZ = 1.0 * u.photon / (u.s * u.m**2 * u.arcsec**2)

        stellar_spectrum = TL.blackbody_photon_flux_density(
            wavelengths,
            TL.Teff[0],
            TL.radius[0],
            TL.dist[0],
        )

        physical_planet = TL.PlanetPhysicalModel.get_thermal_spectrum(
            wavelengths,
            288 * u.K,
            1 * u.earthRad,
            10 * u.pc,
        )

        contrast = (
            (np.sum(physical_planet * widths) / np.sum(stellar_spectrum * widths))
            .decompose()
            .value
        )

        dMag = -2.5 * np.log10(contrast)
        WA = 100 * u.mas

        # Explicit reference observation configuration.
        def reference_context(
            target_list,
            sInd,
            local_zodi,
            exozodi,
            observing_mode,
            TK,
        ):
            self.assertIs(target_list, TL)
            self.assertEqual(sInd, 0)
            self.assertEqual(local_zodi, fZ)
            self.assertEqual(exozodi, JEZ)

            return {
                "temperature": 288 * u.K,
                "position_angle": 0 * u.deg,
                "sky_positions": inputs["sky_positions"],
                "pixel_solid_angles": inputs["pixel_solid_angles"],
                "rotation_angles": inputs["rotation_angles"],
                "local_zodi_longitude": inputs["local_zodi_longitude"],
                "local_zodi_latitude": inputs["local_zodi_latitude"],
                "detector_pixels_per_output": inputs["detector_pixels_per_output"],
                "nEZ": 1.0,
            }

        OS.life_rate_provider = survey.make_life_rate_provider(reference_context)

        # Independent reference using physical planet properties.
        manual_inputs = dict(inputs)

        manual_inputs["planet_sky_positions"] = np.array([[100.0, 0.0]]) * u.mas

        manual_inputs["planet_spectral_fluxes"] = physical_planet

        manual_inputs["stellar_angular_radius"] = TL.diameter[0] / 2

        manual_inputs["stellar_spectral_flux"] = stellar_spectrum[0]

        reference = survey.get_life_detection_metrics(**manual_inputs)

        # Preserve the controlled two-bin observation fixture.
        with patch.object(
            OS,
            "get_spectral_bins_from_mode",
            return_value=(wavelengths, widths),
        ):
            result = OS.calc_intTime(
                TL,
                np.array([0]),
                fZ,
                JEZ,
                np.array([dMag]),
                WA,
                mode,
            )

            np.testing.assert_allclose(
                result.to_value(u.s),
                reference["required_integration_time"].to_value(u.s),
                rtol=1e-12,
                atol=0,
            )

            # Multiple independent hypothetical candidates.
            times = OS.calc_intTime(
                TL,
                np.array([0, 0]),
                fZ,
                JEZ,
                np.array([dMag, dMag + 5]),
                WA,
                mode,
            )

            self.assertEqual(times.shape, (2,))
            self.assertGreater(times[1], times[0])

            np.testing.assert_allclose(
                times[0].to_value(u.s),
                result[0].to_value(u.s),
                rtol=1e-12,
                atol=0,
            )

    def test_independent_life_reference_rate_provider(self):
        """Verify standalone and survey reference providers agree."""
        survey, inputs = _detection_case()
        OS = survey.OpticalSystem

        TL = LIFETargetList.__new__(LIFETargetList)
        TL.Teff = np.array([5772.0]) * u.K
        TL.radius = np.array([1.0]) * u.Rsun
        TL.dist = np.array([10.0]) * u.pc
        TL.L = np.array([1.0])
        TL.diameter = (2 * (TL.radius / TL.dist).decompose().value * u.rad).to(u.mas)

        TL.PlanetPhysicalModel = LIFEPlanetPhysicalModel(verbose=False)
        TL.ZodiacalLight = LIFEZodiacalLight(verbose=False)
        TL.OpticalSystem = OS

        survey.TargetList = TL
        survey.ZodiacalLight = TL.ZodiacalLight

        # Restore the physical zodiacal-light calculation.
        del survey.get_life_zodiacal_rates

        wavelengths = inputs["wavelengths"]
        widths = inputs["bin_widths"]
        mode = inputs["mode"]

        sky_positions, pixel_solid_angles = LIFESurveySimulation.make_life_sky_grid(
            half_width=3.0e-6 * u.rad,
            pixels_per_axis=32,
        )

        survey_context = {
            "temperature": 288 * u.K,
            "position_angle": 0 * u.deg,
            "sky_positions": sky_positions,
            "pixel_solid_angles": pixel_solid_angles,
            "rotation_angles": inputs["rotation_angles"],
            "local_zodi_longitude": inputs["local_zodi_longitude"],
            "local_zodi_latitude": inputs["local_zodi_latitude"],
            "detector_pixels_per_output": inputs["detector_pixels_per_output"],
            "nEZ": 1.0,
        }

        standalone_context = dict(survey_context)
        rotation_angles = standalone_context.pop("rotation_angles")

        standalone_context["collector_positions"] = (
            LIFEObservatory.calculate_collector_positions(
                rotation_angles,
                nulling_baseline=14.5 * u.m,
                baseline_ratio=6.0,
                nulling_baseline_range=(10.0, 100.0),
                imaging_baseline_range=None,
            )
        )

        sInds = np.array([0, 0])
        dMag = np.array([15.0, 20.0])
        WA = 100 * u.mas

        fZ = 1.0 / u.arcsec**2
        JEZ = 1.0 * u.photon / (u.s * u.m**2 * u.arcsec**2)

        with patch.object(
            OS,
            "get_spectral_bins_from_mode",
            return_value=(wavelengths, widths),
        ):
            OS.life_rate_provider = survey.make_life_rate_provider(
                lambda *args: survey_context
            )

            survey_rates = OS._get_life_spectral_rates(
                TL, sInds, fZ, JEZ, dMag, WA, mode, None
            )

            survey_times = OS.calc_intTime(TL, sInds, fZ, JEZ, dMag, WA, mode)

            # Replace the survey-dependent provider.
            OS.life_rate_provider = OS.make_life_rate_provider(
                lambda *args: standalone_context
            )

            del survey

            standalone_rates = OS._get_life_spectral_rates(
                TL, sInds, fZ, JEZ, dMag, WA, mode, None
            )

            standalone_times = OS.calc_intTime(TL, sInds, fZ, JEZ, dMag, WA, mode)

        expected_shape = (
            sInds.size,
            rotation_angles.size * wavelengths.size,
        )

        for expected, actual in zip(survey_rates, standalone_rates):
            self.assertEqual(expected.shape, expected_shape)
            self.assertEqual(actual.shape, expected_shape)

            np.testing.assert_allclose(
                actual.to_value(1 / u.s),
                expected.to_value(1 / u.s),
                rtol=1e-12,
                atol=0,
            )

        np.testing.assert_allclose(
            standalone_times.to_value(u.s),
            survey_times.to_value(u.s),
            rtol=1e-12,
            atol=0,
        )

        self.assertTrue(np.all(np.isfinite(standalone_times.value)))
        self.assertTrue(np.all(standalone_times > 0 * u.s))
        self.assertGreater(standalone_times[1], standalone_times[0])

    def test_life_target_detection_metrics(self):
        """Generate observation inputs directly from physical LIFE modules."""
        survey, inputs = _detection_case()

        TL = LIFETargetList.__new__(LIFETargetList)

        TL.Teff = np.array([5772.0, 3300.0]) * u.K
        TL.radius = np.array([1.0, 0.3]) * u.Rsun
        TL.dist = np.array([10.0, 20.0]) * u.pc
        TL.L = np.array([1.0, 0.01])

        TL.diameter = (2 * (TL.radius / TL.dist).decompose().value * u.rad).to(u.mas)

        SU = LIFESimulatedUniverse.__new__(LIFESimulatedUniverse)

        SU.TargetList = TL
        SU.PlanetPhysicalModel = LIFEPlanetPhysicalModel(verbose=False)

        SU.nPlans = 3

        SU.plan2star = np.array([0, 1, 0])

        SU.Tp = np.array([288.0, 250.0, 350.0]) * u.K
        SU.Rp = np.array([1.0, 1.0, 2.0]) * u.earthRad

        SU.planet_sky_positions = (
            np.array(
                [
                    [100.0, 40.0],
                    [50.0, 30.0],
                    [-70.0, 85.0],
                ]
            )
            * u.mas
        )

        SU.nEZ = np.array([1.0, 1.0, 1.0])

        survey.TargetList = TL
        survey.SimulatedUniverse = SU

        wavelengths = inputs["wavelengths"]

        # Construct the reference observation manually.
        reference_inputs = dict(inputs)

        reference_inputs["planet_sky_positions"] = SU.planet_sky_positions[[0, 2]]

        reference_inputs["planet_spectral_fluxes"] = (
            SU.PlanetPhysicalModel.get_thermal_spectrum(
                wavelengths,
                [288.0, 350.0] * u.K,
                [1.0, 2.0] * u.earthRad,
                [10.0, 10.0] * u.pc,
            )
        )

        reference_inputs["stellar_angular_radius"] = TL.diameter[0] / 2

        reference_inputs["stellar_spectral_flux"] = TL.blackbody_photon_flux_density(
            wavelengths,
            5772.0 * u.K,
            1.0 * u.Rsun,
            10.0 * u.pc,
        )[0]

        reference = survey.get_life_detection_metrics(**reference_inputs)

        # Remove manually supplied physical properties.
        automatic_inputs = dict(inputs)

        for key in (
            "planet_sky_positions",
            "planet_spectral_fluxes",
            "stellar_angular_radius",
            "stellar_spectral_flux",
        ):
            automatic_inputs.pop(key)

        result = survey.get_life_target_detection_metrics(**automatic_inputs)

        # Only planets around the selected star are included.
        np.testing.assert_array_equal(
            result["planet_indices"],
            [0, 2],
        )

        self.assertEqual(result["snr"].shape, (2,))

        # Automatic and manual observation assembly must agree.
        for key in (
            "signal_rates",
            "noise_variance_rates",
            "required_integration_time",
        ):
            with self.subTest(key=key):
                np.testing.assert_allclose(
                    result[key].to_value(reference[key].unit),
                    reference[key].value,
                    rtol=1e-12,
                    atol=0,
                )

        np.testing.assert_allclose(
            result["snr"],
            reference["snr"],
            rtol=1e-12,
            atol=0,
        )

        TL._life_target_baseline_config = {
            "nulling_baseline": 14.5,
            "baseline_ratio": 6.0,
            "nulling_baseline_range": (10.0, 100.0),
            "imaging_baseline_range": None,
        }
        selected = TL.life_nulling_baseline_for_target(0)
        manual = survey.get_life_detection_metrics(
            **dict(reference_inputs, nulling_baseline=selected)
        )
        adaptive = survey.get_life_target_detection_metrics(
            **dict(automatic_inputs, nulling_baseline=None)
        )
        np.testing.assert_allclose(adaptive["snr"], manual["snr"], rtol=1e-12, atol=0)
        np.testing.assert_allclose(
            adaptive["required_integration_time"].to_value(u.s),
            manual["required_integration_time"].to_value(u.s),
            rtol=1e-12,
            atol=0,
        )
        TL._life_target_baseline_config = None

        # Reject invalid target indices.
        for invalid_index in (-1, 2):
            invalid_inputs = dict(
                automatic_inputs,
                sInd=invalid_index,
            )

            with self.assertRaises(ValueError):
                survey.get_life_target_detection_metrics(**invalid_inputs)

        # Explicitly reject observations without planetary candidates.
        SU.plan2star = np.array([0, 0, 0])

        empty_inputs = dict(automatic_inputs, sInd=1)

        with self.assertRaisesRegex(ValueError, "no planets"):
            survey.get_life_target_detection_metrics(**empty_inputs)

    def test_independent_optical_system_detection_metrics(self):
        """Verify that detection physics does not require survey state."""
        survey, inputs = _detection_case()

        expected = survey.get_life_detection_metrics(**inputs)

        optical_system = survey.OpticalSystem

        collector_positions = survey.Observatory.get_collector_positions(
            inputs["rotation_angles"],
            nulling_baseline=inputs.get("nulling_baseline"),
        )

        zodiacal_rates = survey.get_life_zodiacal_rates(
            sInd=inputs["sInd"],
            wavelengths=inputs["wavelengths"],
            bin_widths=inputs["bin_widths"],
            sky_positions=inputs["sky_positions"],
            pixel_solid_angles=inputs["pixel_solid_angles"],
            rotation_angles=inputs["rotation_angles"],
            mode=inputs["mode"],
            local_zodi_longitude=inputs["local_zodi_longitude"],
            local_zodi_latitude=inputs["local_zodi_latitude"],
            nEZ=inputs.get("nEZ"),
            nulling_baseline=inputs.get("nulling_baseline"),
        )

        del survey

        actual = optical_system.get_life_detection_metrics(
            collector_positions=collector_positions,
            wavelengths=inputs["wavelengths"],
            bin_widths=inputs["bin_widths"],
            planet_sky_positions=inputs["planet_sky_positions"],
            planet_spectral_fluxes=inputs["planet_spectral_fluxes"],
            stellar_angular_radius=inputs["stellar_angular_radius"],
            stellar_spectral_flux=inputs["stellar_spectral_flux"],
            zodiacal_rates=zodiacal_rates,
            mode=inputs["mode"],
            integration_time=inputs["integration_time"],
            detector_pixels_per_output=inputs["detector_pixels_per_output"],
            rotation_fractions=inputs.get("rotation_fractions"),
            snr_threshold=inputs.get("snr_threshold"),
        )

        self.assertEqual(actual.keys(), expected.keys())

        for key in expected:
            with self.subTest(component=key):
                if isinstance(expected[key], u.Quantity):
                    self.assertEqual(actual[key].unit, expected[key].unit)
                    np.testing.assert_allclose(
                        actual[key].to_value(expected[key].unit),
                        expected[key].value,
                        rtol=1e-12,
                        atol=0,
                    )
                else:
                    np.testing.assert_allclose(
                        actual[key],
                        expected[key],
                        rtol=1e-12,
                        atol=0,
                    )

    def test_life_detection_metrics_manual_photon_budget(self):
        """Verify the assembled detection signal and photon-noise budget."""
        survey, inputs = _detection_case()
        result = survey.get_life_detection_metrics(**inputs)

        def rate(key):
            return result[key].to_value(1 / u.s)

        self.assertEqual(result["signal_rates"].shape, (2, 4))
        self.assertEqual(result["noise_variance_rates"].shape, (2, 4))

        pl, pr = rate("planet_left"), rate("planet_right")

        background = sum(
            rate(key)
            for key in (
                "stellar_left",
                "stellar_right",
                "local_left",
                "local_right",
                "exozodi_left",
                "exozodi_right",
            )
        )
        detector = rate("detector_dark_rate") + rate("detector_read_variance_rate")
        background += 2 * detector[None, :]

        # Each candidate sees photon noise from ALL planets.
        expected_signal = (0.5 * (pl - pr)).transpose(1, 0, 2).reshape(2, 4)

        expected_variance = (
            np.broadcast_to(
                0.5 * ((pl + pr).sum(axis=1) + background)[:, None, :],
                pl.shape,
            )
            .transpose(1, 0, 2)
            .reshape(2, 4)
        )

        np.testing.assert_allclose(rate("signal_rates"), expected_signal)
        np.testing.assert_allclose(rate("noise_variance_rates"), expected_variance)

        information = np.sum(expected_signal**2 / expected_variance, axis=1)
        np.testing.assert_allclose(result["snr"], np.sqrt(600 * information))
        np.testing.assert_allclose(
            result["required_integration_time"].to_value(u.s),
            25 / information,
        )

    def test_life_detection_companion_contributes_photon_noise(self):
        """Verify that companion planets contribute additional photon noise."""
        survey, inputs = _detection_case()
        full = survey.get_life_detection_metrics(**inputs)

        without = dict(inputs)
        without["planet_spectral_fluxes"] = inputs["planet_spectral_fluxes"].copy()
        without["planet_spectral_fluxes"][1] = 0 * u.photon / (u.s * u.m**2 * u.um)

        no_companion = survey.get_life_detection_metrics(**without)

        np.testing.assert_allclose(
            full["signal_rates"][0].to_value(1 / u.s),
            no_companion["signal_rates"][0].to_value(1 / u.s),
        )
        self.assertTrue(
            np.all(
                full["noise_variance_rates"][0]
                > no_companion["noise_variance_rates"][0]
            )
        )

    def test_life_detection_more_exozodi_reduces_snr(self):
        """Verify that increasing exozodi reduces SNR and increases detection time."""
        low_sim, low_inputs = _detection_case(ez_scale=1.0)
        high_sim, high_inputs = _detection_case(ez_scale=10.0)

        low = low_sim.get_life_detection_metrics(**low_inputs)
        high = high_sim.get_life_detection_metrics(**high_inputs)

        self.assertTrue(np.all(high["snr"] < low["snr"]))
        self.assertTrue(
            np.all(high["required_integration_time"] > low["required_integration_time"])
        )

    def test_life_detection_requires_one_spectrum_per_planet(self):
        """Reject inconsistent planet spectrum dimensions."""
        survey, inputs = _detection_case()
        inputs["planet_spectral_fluxes"] = (
            np.ones((2, 3)) * u.photon / (u.s * u.m**2 * u.um)
        )

        with self.assertRaisesRegex(ValueError, "planet_spectral_fluxes"):
            survey.get_life_detection_metrics(**inputs)

    def test_darwinsim_local_zodi_selection(self):
        """The survey must forward local-zodiacal model choice."""
        survey = make_survey()
        parameters = make_observation()
        default = survey.get_life_zodiacal_rates(**parameters)
        parameters["mode"] = {
            **parameters["mode"],
            "LIFE_local_zodi_model": "darwinsim",
        }
        darwinsim = survey.get_life_zodiacal_rates(**parameters)
        self.assertTrue(np.all(darwinsim["local_left"] > 0 / u.s))
        self.assertTrue(np.all(darwinsim["local_right"] > 0 / u.s))
        self.assertFalse(
            np.allclose(
                default["local_left"].to_value(1 / u.s),
                darwinsim["local_left"].to_value(1 / u.s),
                rtol=1e-5,
                atol=1e-10,
            )
        )
        np.testing.assert_array_equal(
            default["exozodi_left"].value,
            darwinsim["exozodi_left"].value,
        )

    def _make_fourier_observation(self, inner_angle=None):
        """Construct a Fourier observation with a chosen dust edge."""
        survey = make_survey()
        survey.OpticalSystem.pupilDiam = 3.0 * u.m
        observation = make_observation()

        observation["mode"].update(
            {
                "LIFE_background_method": "fourier",
                "LIFE_fov_boundary": "circle",
                "LIFE_fov_taper": "none",
                "LIFE_radial_samples": 8193,
            }
        )

        if inner_angle is not None:
            radius = survey.ZodiacalLight.get_exozodi_inner_radius(1.0)
            distance = radius.to_value(u.m) / inner_angle * u.m
            survey.TargetList.dist[0] = distance.to(u.pc)

        return survey, observation

    def test_fourier_fov_inside_cavity(self):
        """Exozodi vanishes if the entire FoV lies inside the cavity."""
        survey, obs = self._make_fourier_observation(2.1e-6)

        rates = survey.get_life_zodiacal_rates(**obs, nEZ=1.0)

        for key in ("exozodi_left", "exozodi_right"):
            np.testing.assert_array_equal(rates[key].value, 0.0)

        for key in ("local_left", "local_right"):
            self.assertTrue(np.all(rates[key].value > 0))

    def test_fourier_fov_partial_overlap(self):
        """Only wavelengths whose FoV reaches the disk detect dust."""
        survey, obs = self._make_fourier_observation(1.8e-6)

        rates = survey.get_life_zodiacal_rates(**obs, nEZ=1.0)

        for key in ("exozodi_left", "exozodi_right"):
            np.testing.assert_array_equal(rates[key].value[:, 0], 0.0)
            self.assertTrue(np.all(rates[key].value[:, 1] > 0))

    def test_fourier_zero_dust(self):
        """Zero dust abundance gives zero exozodiacal photon rates."""
        survey, obs = self._make_fourier_observation()

        rates = survey.get_life_zodiacal_rates(**obs, nEZ=0.0)

        for key in ("exozodi_left", "exozodi_right"):
            np.testing.assert_array_equal(rates[key].value, 0.0)

        for key in ("local_left", "local_right"):
            self.assertTrue(np.all(rates[key].value > 0))

    def test_selectable_exozodi_methods(self):
        """All accelerated methods must reproduce the continuous reference."""
        survey, obs = self._make_fourier_observation()

        reference = survey.get_life_zodiacal_rates(**obs, nEZ=1.0)

        for method in ("hankel_linear", "hankel_log", "thin_rings"):
            with self.subTest(method=method):
                obs["mode"]["LIFE_exozodi_method"] = method
                obs["mode"]["LIFE_exozodi_samples"] = (
                    8193 if method == "hankel_linear" else 256
                )

                with (
                    patch.object(
                        survey.ZodiacalLight,
                        "get_exozodi_radial_profile",
                        wraps=survey.ZodiacalLight.get_exozodi_radial_profile,
                    ) as profile,
                    patch.object(
                        survey.ZodiacalLight,
                        "get_exozodi_thin_rings",
                        wraps=survey.ZodiacalLight.get_exozodi_thin_rings,
                    ) as rings,
                    patch.object(
                        survey.OpticalSystem,
                        "get_thin_ring_background_rates",
                        wraps=survey.OpticalSystem.get_thin_ring_background_rates,
                    ) as ring_response,
                ):
                    actual = survey.get_life_zodiacal_rates(**obs, nEZ=1.0)

                if method == "thin_rings":
                    rings.assert_called_once()
                    ring_response.assert_called_once()
                    profile.assert_not_called()
                    self.assertEqual(rings.call_args.kwargs["n_rings"], 256)
                else:
                    profile.assert_called_once()
                    rings.assert_not_called()
                    ring_response.assert_not_called()

                    self.assertEqual(
                        profile.call_args.kwargs["spacing"],
                        "log" if method == "hankel_log" else "linear",
                    )

                    self.assertEqual(
                        profile.call_args.kwargs["n_samples"],
                        8193 if method == "hankel_linear" else 256,
                    )

                for key in ("local_left", "local_right"):
                    np.testing.assert_array_equal(
                        actual[key].value, reference[key].value
                    )

                for key in ("exozodi_left", "exozodi_right"):
                    np.testing.assert_allclose(
                        actual[key].value,
                        reference[key].value,
                        rtol=1e-3,
                        atol=0,
                    )

    def test_selectable_exozodi_cavities(self):
        """All methods must correctly handle full and partial dust cavities."""
        for method in ("hankel_linear", "hankel_log", "thin_rings"):
            for inner_angle in (1.8e-6, 2.1e-6):
                with self.subTest(method=method, inner=inner_angle):
                    survey, obs = self._make_fourier_observation(inner_angle)

                    obs["mode"].update(
                        {
                            "LIFE_exozodi_method": method,
                            "LIFE_exozodi_samples": 256,
                        }
                    )

                    rates = survey.get_life_zodiacal_rates(**obs, nEZ=1.0)

                    for key in ("exozodi_left", "exozodi_right"):
                        np.testing.assert_array_equal(rates[key].value[:, 0], 0.0)

                        if inner_angle > 2e-6:
                            np.testing.assert_array_equal(rates[key].value, 0.0)
                        else:
                            self.assertTrue(np.all(rates[key].value[:, 1] > 0))

    def test_selectable_exozodi_zero_dust(self):
        """Every selectable method must return zero flux for zero zodis."""
        survey, obs = self._make_fourier_observation()

        for method in ("hankel_linear", "hankel_log", "thin_rings"):
            with self.subTest(method=method):
                obs["mode"].update(
                    {
                        "LIFE_exozodi_method": method,
                        "LIFE_exozodi_samples": 256,
                    }
                )

                rates = survey.get_life_zodiacal_rates(**obs, nEZ=0.0)

                for key in ("exozodi_left", "exozodi_right"):
                    np.testing.assert_array_equal(rates[key].value, 0.0)

    def test_independent_local_and_exozodi_methods(self):
        """All 12 local/exozodi integration combinations must work."""
        survey, obs = self._make_fourier_observation()

        obs["mode"].pop("LIFE_background_method", None)
        obs["mode"]["LIFE_exozodi_samples"] = 256

        local_reference = {}
        exozodi_reference = {}

        for local in ("grid", "hankel_linear", "analytic"):
            for ez in (
                "grid",
                "hankel_linear",
                "hankel_log",
                "thin_rings",
            ):
                with self.subTest(local=local, ez=ez):
                    obs["mode"].update(
                        {
                            "LIFE_local_zodi_method": local,
                            "LIFE_exozodi_method": ez,
                        }
                    )

                    rates = survey.get_life_zodiacal_rates(**obs, nEZ=1.0)

                    for key, rate in rates.items():
                        self.assertTrue(np.all(np.isfinite(rate.value)))
                        self.assertTrue(np.all(rate.value >= 0))

                        if key.startswith("local"):
                            cache = local_reference
                            cache_key = (local, key)
                        else:
                            cache = exozodi_reference
                            cache_key = (ez, key)

                        if cache_key not in cache:
                            cache[cache_key] = rate.value.copy()

                        np.testing.assert_array_equal(rate.value, cache[cache_key])

    def test_independent_optical_system_zodiacal_rates(self):
        """Verify background rates without SurveySimulation state."""
        survey, obs = self._make_fourier_observation()

        optical = survey.OpticalSystem
        zodiacal_light = survey.ZodiacalLight

        collector_positions = survey.Observatory.get_collector_positions(
            obs["rotation_angles"]
        )

        independent_inputs = {
            "zodiacal_light": zodiacal_light,
            "collector_positions": collector_positions,
            "wavelengths": obs["wavelengths"],
            "bin_widths": obs["bin_widths"],
            "sky_positions": obs["sky_positions"],
            "pixel_solid_angles": obs["pixel_solid_angles"],
            "star_distance": survey.TargetList.dist[0],
            "star_luminosity": survey.TargetList.L[0],
            "nEZ": 1.0,
            "local_zodi_longitude": obs["local_zodi_longitude"],
            "local_zodi_latitude": obs["local_zodi_latitude"],
        }

        base_mode = dict(obs["mode"])
        base_mode.pop("LIFE_background_method", None)
        base_mode["LIFE_exozodi_samples"] = 256

        cases = []

        for local in ("grid", "hankel_linear", "analytic"):
            for ez in (
                "grid",
                "hankel_linear",
                "hankel_log",
                "thin_rings",
            ):
                mode = {
                    **base_mode,
                    "LIFE_local_zodi_method": local,
                    "LIFE_exozodi_method": ez,
                }

                expected = survey.get_life_zodiacal_rates(
                    **{**obs, "mode": mode},
                    nEZ=1.0,
                )

                cases.append((local, ez, mode, expected))

        del survey

        for local, ez, mode, expected in cases:
            with self.subTest(local=local, ez=ez):
                actual = optical.get_life_zodiacal_rates(
                    **independent_inputs,
                    mode=mode,
                )

                self.assertEqual(set(actual), set(expected))

                for key in expected:
                    self.assertEqual(actual[key].unit, expected[key].unit)
                    self.assertEqual(actual[key].shape, expected[key].shape)

                    np.testing.assert_array_equal(
                        actual[key].value,
                        expected[key].value,
                    )

    def test_analytic_local_zodi_dispatch(self):
        """Analytical local zodi must not invoke radial quadrature."""
        survey, obs = self._make_fourier_observation()

        obs["mode"].update(
            {
                "LIFE_local_zodi_method": "analytic",
                "LIFE_exozodi_method": "thin_rings",
                "LIFE_exozodi_samples": 256,
            }
        )

        optical = survey.OpticalSystem

        with (
            patch.object(
                optical,
                "get_axisymmetric_background_rates",
                side_effect=AssertionError("Unexpected radial integration"),
            ),
            patch.object(
                optical,
                "get_uniform_disk_background_rates",
                wraps=optical.get_uniform_disk_background_rates,
            ) as analytic,
        ):
            rates = survey.get_life_zodiacal_rates(**obs, nEZ=1.0)

        analytic.assert_called_once()

        self.assertTrue(np.all(rates["local_left"].value > 0))

    def test_jwst_absolute_coordinates_and_analytic_integration(self):
        """JWST coordinates come from the target, not solar longitude."""
        from astropy.coordinates import SkyCoord, BarycentricMeanEcliptic

        survey, obs = self._make_fourier_observation()

        survey.TargetList.coords = SkyCoord(
            lon=[120] * u.deg,
            lat=[-45] * u.deg,
            frame=BarycentricMeanEcliptic(),
        )

        zodi = survey.ZodiacalLight

        zodi._jwst_local_zodi_table = np.broadcast_to(
            np.arange(3, 21)[:, None, None] * 1e12,
            (18, 300, 300),
        )

        obs["mode"].update(
            {
                "LIFE_local_zodi_model": "jwst",
                "LIFE_local_zodi_method": "analytic",
                "LIFE_exozodi_method": "hankel_log",
                "LIFE_exozodi_samples": 256,
                "LIFE_radial_samples": 32769,
            }
        )

        with patch.object(
            zodi,
            "get_local_zodi_spectral_radiance",
            wraps=zodi.get_local_zodi_spectral_radiance,
        ) as model:

            analytic = survey.get_life_zodiacal_rates(**obs, nEZ=1.0)

            kwargs = model.call_args.kwargs

            self.assertAlmostEqual(kwargs["absolute_longitude"].to_value(u.deg), 120)

            self.assertAlmostEqual(kwargs["latitude"].to_value(u.deg), -45)

        obs["mode"]["LIFE_local_zodi_method"] = "hankel_linear"

        numerical = survey.get_life_zodiacal_rates(**obs, nEZ=1.0)

        for key in ("local_left", "local_right"):
            np.testing.assert_allclose(
                analytic[key].value,
                numerical[key].value,
                rtol=1e-7,
            )

        for key in ("exozodi_left", "exozodi_right"):
            np.testing.assert_array_equal(
                analytic[key].value,
                numerical[key].value,
            )


class TestLIFESurveySimulationIntegration(unittest.TestCase):
    """Validate full physical LIFE module integration."""

    def test_full_life_survey_simulation_initialization(self):
        """Initialize LIFE survey modules through the inherited constructor."""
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
        )

        survey = LIFESurveySimulation(**deepcopy(specs))

        su = survey.SimulatedUniverse
        tl = survey.TargetList
        obs = survey.Observatory
        tk = survey.TimeKeeping
        osys = survey.OpticalSystem

        # Verify module identity and independent planning population.
        self.assertIsInstance(su, LIFESimulatedUniverse)
        self.assertIsInstance(tl, LIFETargetList)
        self.assertIsInstance(obs, LIFEObservatory)
        self.assertIsInstance(osys, LIFEOpticalSystem)

        self.assertIs(tl, su.TargetList)
        self.assertIs(osys, tl.OpticalSystem)
        self.assertIs(survey.ZodiacalLight, tl.ZodiacalLight)
        self.assertIs(survey.Completeness, tl.Completeness)
        self.assertIs(survey.PlanetPopulation, su.PlanetPopulation)
        self.assertIsNot(
            survey.Completeness.PlanetPopulation,
            survey.PlanetPopulation,
        )

        self.assertEqual(tl.nStars, 2)
        self.assertEqual(su.nPlans, 2)

        # Verify mission time and ephemeris initialization.
        self.assertTrue(obs.havejplephem)
        self.assertTrue(obs.has_earth_pos_interp)
        self.assertEqual(tk.currentTimeNorm, 0.0 * u.day)

        self.assertAlmostEqual(
            (tk.missionFinishAbs - tk.missionStart).to_value(u.day),
            10.0,
        )

        # Verify inherited visibility-map initialization.
        mode = tl.filter_mode
        system = mode["syst"]["name"]

        self.assertEqual(survey.koTimes.size, 10)

        visibility = survey.koMaps[system]

        self.assertEqual(visibility.shape, (tl.nStars, 10))
        self.assertEqual(visibility.dtype, np.dtype(bool))

        # Verify conventional zodiacal-map interface compatibility.
        fz_map = survey.ZodiacalLight.fZMap[system]

        self.assertEqual(fz_map.shape, visibility.shape)
        self.assertTrue(np.all(np.isfinite(fz_map)))
        self.assertTrue(np.all(fz_map >= 0))

        # The current LIFE rate provider uses fixed reference conditions.
        # These are not yet mission-time-optimized integration times.
        self.assertEqual(
            survey.intTimesIntTimeFilter.shape,
            (tl.nStars,),
        )

        expected_times = (
            osys.calc_intTime(
                tl,
                np.arange(tl.nStars),
                None,
                None,
                tl.int_dMag,
                tl.int_WA,
                mode,
                TK=tk,
            )
            * mode["timeMultiplier"]
        )

        np.testing.assert_allclose(
            survey.intTimesIntTimeFilter.to_value(u.day),
            expected_times.to_value(u.day),
            rtol=1e-12,
        )

        # Verify initial mission bookkeeping.
        self.assertEqual(survey.DRM, [])

        np.testing.assert_array_equal(
            survey.starVisits,
            np.zeros(tl.nStars, dtype=int),
        )

        np.testing.assert_array_equal(
            survey.fullSpectra,
            np.zeros(su.nPlans, dtype=int),
        )

        np.testing.assert_array_equal(
            survey.partialSpectra,
            np.zeros(su.nPlans, dtype=int),
        )

    def test_full_life_bilp_slsqp_integration(self):
        """Validate BILP and SLSQP using native LIFE mission modules."""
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
            cherryPickStars=["STAR_A", "STAR_B", "STAR_C"],
        )

        survey = LIFESurveySimulation(**deepcopy(specs))

        tl = survey.TargetList
        comp = survey.Completeness
        mode = tl.filter_mode

        self.assertEqual(tl.nStars, 3)

        self.assertIsNot(
            comp.PlanetPopulation,
            survey.SimulatedUniverse.PlanetPopulation,
        )

        budget = 10.0 * u.day

        overhead = survey.Observatory.settlingTime + mode["syst"]["ohTime"]

        multiplier = mode["timeMultiplier"]

        indices = np.arange(tl.nStars)

        # Obtain physical detection thresholds from the planning population.
        matrices = [comp.get_ppop_detection_times(tl, int(i), mode) for i in indices]

        # Set deterministic test reference exposures using native thresholds.
        # STAR_B has no planets in the planning population.
        productive = []

        for i, matrix in enumerate(matrices):
            finite = matrix[np.isfinite(matrix)]

            if finite.size:
                tl.int_tmin[i] = 1.01 * np.min(finite)
                productive.append(i)

        self.assertEqual(len(productive), 2)

        initial = survey.initialize_life_bilp(
            budget,
            mode,
        )

        optimized = survey.optimize_life_expected_yield(
            budget,
            mode,
        )

        self.assertEqual(initial.shape, (tl.nStars,))
        self.assertEqual(optimized.shape, (tl.nStars,))

        self.assertEqual(
            np.count_nonzero(initial.value),
            2,
        )

        for allocation in (initial, optimized):
            self.assertTrue(np.all(np.isfinite(allocation)))
            self.assertTrue(np.all(allocation >= 0 * u.day))

            charged = (
                multiplier * np.sum(allocation)
                + np.count_nonzero(allocation.value) * overhead
            )

            self.assertLessEqual(
                charged.to_value(u.day),
                budget.to_value(u.day) + 1e-9,
            )

            self.assertTrue(
                np.all(allocation * multiplier <= survey.OpticalSystem.intCutoff)
            )

        # Independently count detections from the native threshold matrices.
        def exact_yield(allocation):
            counts = np.zeros(3, dtype=int)

            for i, matrix in enumerate(matrices):
                counts += np.sum(
                    np.isfinite(matrix) & (matrix <= allocation[i]),
                    axis=1,
                )

            return np.mean(counts)

        self.assertGreater(exact_yield(initial), 0.0)

        self.assertGreaterEqual(
            exact_yield(optimized),
            exact_yield(initial),
        )

        statistics = comp.get_ppop_detection_statistics(
            optimized,
            tl,
            indices,
            mode,
            continuous=False,
        )

        self.assertAlmostEqual(
            np.sum(statistics["expected_detections"]),
            exact_yield(optimized),
        )

        # All targets are passed to upstream-style SLSQP. A target with
        # no planets must still contribute no detections.
        self.assertEqual(survey._life_slsqp_optimization["n_variables"], tl.nStars)

        # Optimization must not advance mission time or execute observations.
        self.assertEqual(
            survey.TimeKeeping.currentTimeNorm,
            0.0 * u.day,
        )

        self.assertEqual(survey.DRM, [])

        self.assertIsNone(
            comp._continuous_completeness_config,
        )

    def test_full_life_mission_local_zodi_coordinates(self):
        """Evaluate time-dependent coordinates using actual mission modules."""
        specs = make_full_life_mission_specs(self)

        specs.update(
            forceStaticEphem=False,
            missionStart=60634.0,
            missionLife=(10.0 * u.day).to_value(u.year),
            missionPortion=1.0,
            ko_dtStep=1.0,
            seed=42,
        )

        survey = LIFESurveySimulation(**deepcopy(specs))

        obs = survey.Observatory
        tl = survey.TargetList
        tk = survey.TimeKeeping
        zl = survey.ZodiacalLight

        initial_time = tk.currentTimeNorm.copy()

        times = tk.missionStart + np.array([0.5, 5.5]) * u.day

        wavelengths = np.array([6.0, 10.0, 15.0]) * u.um

        longitude_changes = []

        for sInd in range(tl.nStars):
            longitudes = []

            for time in times:
                with self.subTest(target=sInd, time=time.mjd):
                    longitude, latitude = zl.get_life_local_zodi_coordinates(
                        obs,
                        tl,
                        sInd,
                        time,
                    )

                    self.assertTrue(np.isfinite(longitude.value))
                    self.assertTrue(np.isfinite(latitude.value))

                    self.assertGreaterEqual(
                        longitude,
                        -180.0 * u.deg,
                    )

                    self.assertLess(longitude, 180.0 * u.deg)

                    self.assertLessEqual(
                        abs(latitude),
                        90.0 * u.deg,
                    )

                    longitudes.append(longitude.to_value(u.deg))

                    for model in ("mennesson", "darwinsim"):
                        with self.subTest(model=model):
                            radiance = zl.get_local_zodi_spectral_radiance(
                                wavelengths,
                                longitude,
                                latitude,
                                model=model,
                            )

                            self.assertEqual(radiance.shape, (3,))
                            self.assertTrue(np.all(np.isfinite(radiance.value)))
                            self.assertTrue(np.all(radiance.value > 0))

            longitude_changes.append((longitudes[1] - longitudes[0] + 180) % 360 - 180)

        # The relative observing geometry changes during the mission.
        self.assertTrue(np.any(np.abs(longitude_changes) > 0.01))

        # Calculating geometry must not advance mission time.
        self.assertEqual(tk.currentTimeNorm, initial_time)
        self.assertEqual(survey.DRM, [])

    def test_full_life_empty_system_observation(self):
        """Observe an empty planetary system without inventing properties."""
        specs = make_full_life_mission_specs(
            self,
            empty_mission_star="STAR_B",
        )

        specs.update(
            forceStaticEphem=False,
            missionStart=60634.0,
            missionLife=(10.0 * u.day).to_value(u.year),
            missionPortion=1.0,
            ko_dtStep=1.0,
            settlingTime=0.1,
            ntFlux=4,
            seed=42,
        )

        specs["starlightSuppressionSystems"][0]["ohTime"] = 0.2
        specs["observingModes"][0]["timeMultiplier"] = 1.5

        survey = LIFESurveySimulation(**deepcopy(specs))

        su = survey.SimulatedUniverse
        tl = survey.TargetList
        tk = survey.TimeKeeping
        obs = survey.Observatory

        mode = tl.filter_mode

        self.assertEqual(tl.nStars, 2)
        self.assertEqual(su.nPlans, 1)

        sInd = int(np.flatnonzero(tl.Name == "STAR_B")[0])

        self.assertEqual(
            np.count_nonzero(su.plan2star == sInd),
            0,
        )

        initial_positions = su.r.copy()
        initial_propag_times = survey.propagTimes.copy()
        initial_time = tk.currentTimeNorm.copy()
        initial_obs_time = tk.exoplanetObsTime.copy()
        initial_absolute_time = tk.currentTimeAbs.copy()

        duration = 1.0 * u.day

        expected_allocation = (
            duration * mode["timeMultiplier"]
            + obs.settlingTime
            + mode["syst"]["ohTime"]
        )

        # An empty system must not invoke planetary photon-rate
        # calculations.
        with patch.object(
            survey,
            "get_life_target_detection_metrics",
            side_effect=AssertionError("Unexpected planetary detection calculation."),
        ) as metrics:
            (
                detected,
                fZ,
                JEZ,
                system_params,
                snr,
                false_alarm,
            ) = survey.observation_detection(
                sInd,
                duration,
                mode,
            )

        metrics.assert_not_called()

        # Mission time is consumed despite the absence of planets.
        self.assertAlmostEqual(
            (tk.currentTimeNorm - initial_time).to_value(u.day),
            expected_allocation.to_value(u.day),
        )

        self.assertAlmostEqual(
            (tk.exoplanetObsTime - initial_obs_time).to_value(u.day),
            expected_allocation.to_value(u.day),
        )

        self.assertAlmostEqual(
            (tk.currentTimeAbs - initial_absolute_time).to_value(u.day),
            expected_allocation.to_value(u.day),
            places=9,
        )

        # Empty per-planet outputs preserve their types and units.
        self.assertEqual(detected.shape, (0,))
        self.assertTrue(np.issubdtype(detected.dtype, np.integer))

        self.assertEqual(snr.shape, (0,))
        self.assertEqual(JEZ.shape, (0,))
        self.assertTrue(JEZ.unit.is_equivalent(survey.JEZ_unit))

        self.assertFalse(false_alarm)

        # The local zodiacal foreground is still present.
        self.assertTrue(fZ.unit.is_equivalent(survey.fZ_unit))
        self.assertTrue(np.isfinite(fZ.value))
        self.assertGreater(fZ.value, 0)

        for key in ("d", "phi", "dMag", "WA"):
            with self.subTest(parameter=key):
                self.assertEqual(system_params[key].shape, (0,))

        # The detection record must remain compatible with EXOSIMS.
        for column in range(4):
            with self.subTest(column=column):
                self.assertEqual(
                    survey.lastDetected[sInd, column].shape,
                    (0,),
                )

        # No planetary systems should have been propagated.
        np.testing.assert_array_equal(
            su.r.to_value(u.AU),
            initial_positions.to_value(u.AU),
        )

        np.testing.assert_array_equal(
            survey.propagTimes.to_value(u.day),
            initial_propag_times.to_value(u.day),
        )

        self.assertEqual(survey.DRM, [])

    def test_full_life_observation_detection(self):
        """Execute a physical observation and allocate mission time."""
        specs = make_full_life_mission_specs(self)

        specs.update(
            forceStaticEphem=False,
            missionStart=60634.0,
            missionLife=(10.0 * u.day).to_value(u.year),
            missionPortion=1.0,
            ko_dtStep=1.0,
            settlingTime=0.1,
            ntFlux=4,
            seed=42,
        )

        specs["starlightSuppressionSystems"][0]["ohTime"] = 0.2

        specs["observingModes"][0]["timeMultiplier"] = 1.5

        survey = LIFESurveySimulation(**deepcopy(specs))

        su = survey.SimulatedUniverse
        tl = survey.TargetList
        tk = survey.TimeKeeping
        obs = survey.Observatory

        mode = tl.filter_mode

        sInd = 0
        duration = 1.0 * u.day

        pInds = np.flatnonzero(su.plan2star == sInd)
        other_indices = np.flatnonzero(su.plan2star != sInd)

        initial_positions = su.r.copy()
        initial_time = tk.currentTimeNorm.copy()
        initial_absolute_time = tk.currentTimeAbs.copy()
        initial_obs_time = tk.exoplanetObsTime.copy()

        overhead = obs.settlingTime + mode["syst"]["ohTime"]

        expected_allocation = duration * mode["timeMultiplier"] + overhead

        (
            detected,
            fZ,
            JEZ,
            system_params,
            snr,
            false_alarm,
        ) = survey.observation_detection(
            sInd,
            duration,
            mode,
        )

        # Verify mission-time and observing-budget advancement.
        self.assertAlmostEqual(
            (tk.currentTimeNorm - initial_time).to_value(u.day),
            expected_allocation.to_value(u.day),
        )

        self.assertAlmostEqual(
            (tk.currentTimeAbs - initial_absolute_time).to_value(u.day),
            expected_allocation.to_value(u.day),
            places=9,
        )

        self.assertAlmostEqual(
            (tk.exoplanetObsTime - initial_obs_time).to_value(u.day),
            expected_allocation.to_value(u.day),
        )

        expected_last_midpoint = (
            initial_time + overhead + duration - duration / (2.0 * survey.ntFlux)
        )

        self.assertAlmostEqual(
            survey.propagTimes[sInd].to_value(u.day),
            expected_last_midpoint.to_value(u.day),
        )

        # Verify physical detection results.
        self.assertEqual(snr.shape, (pInds.size,))
        self.assertTrue(np.all(np.isfinite(snr)))
        self.assertTrue(np.all(snr > 0))

        np.testing.assert_array_equal(
            detected,
            (snr >= mode["SNR"]).astype(int),
        )

        self.assertFalse(false_alarm)

        # Verify conventional diagnostic units and values.
        self.assertTrue(fZ.unit.is_equivalent(survey.fZ_unit))
        self.assertTrue(np.isfinite(fZ.value))
        self.assertGreater(fZ.value, 0)

        self.assertTrue(JEZ.unit.is_equivalent(survey.JEZ_unit))

        expected_jez = (su.nEZ[pInds] * tl.JEZ0[mode["hex"]][sInd]).to(survey.JEZ_unit)

        np.testing.assert_allclose(
            JEZ.to_value(survey.JEZ_unit),
            expected_jez.value,
            rtol=1e-12,
        )

        self.assertEqual(
            system_params["WA"].shape,
            (pInds.size,),
        )

        self.assertTrue(np.all(np.isnan(system_params["dMag"])))

        # Verify the inherited detection-record structure.
        np.testing.assert_array_equal(
            survey.lastDetected[sInd, 0],
            detected == 1,
        )

        np.testing.assert_allclose(
            survey.lastDetected[sInd, 3],
            system_params["WA"].to_value(u.arcsec),
        )

        # Only the observed planetary system is propagated.
        self.assertFalse(
            np.allclose(
                su.r[pInds].to_value(u.AU),
                initial_positions[pInds].to_value(u.AU),
            )
        )

        np.testing.assert_array_equal(
            su.r[other_indices].to_value(u.AU),
            initial_positions[other_indices].to_value(u.AU),
        )

        # Failed time allocation must not propagate planets.
        previous_time = tk.currentTimeNorm.copy()
        previous_obs_time = tk.exoplanetObsTime.copy()
        previous_positions = su.r.copy()
        previous_propag_times = survey.propagTimes.copy()

        with self.assertRaisesRegex(
            RuntimeError,
            "Could not allocate",
        ):
            survey.observation_detection(
                sInd,
                100.0 * u.day,
                mode,
            )

        self.assertEqual(tk.currentTimeNorm, previous_time)
        self.assertEqual(tk.exoplanetObsTime, previous_obs_time)

        np.testing.assert_array_equal(
            su.r.to_value(u.AU),
            previous_positions.to_value(u.AU),
        )

        np.testing.assert_array_equal(
            survey.propagTimes.to_value(u.day),
            previous_propag_times.to_value(u.day),
        )

        # DRM entries are created by the outer survey loop.
        self.assertEqual(survey.DRM, [])

    def test_full_life_temporal_detection_metrics(self):
        """Integrate physical LIFE sensitivity over evolving geometry."""
        specs = make_full_life_mission_specs(self)

        specs.update(
            forceStaticEphem=False,
            missionStart=60634.0,
            missionLife=(10.0 * u.day).to_value(u.year),
            missionPortion=1.0,
            ko_dtStep=1.0,
            ntFlux=4,
            seed=42,
        )

        survey = LIFESurveySimulation(**deepcopy(specs))

        su = survey.SimulatedUniverse
        tl = survey.TargetList
        tk = survey.TimeKeeping

        mode = tl.filter_mode

        sInd = 0

        pInds = np.flatnonzero(su.plan2star == sInd)
        other_indices = np.flatnonzero(su.plan2star != sInd)

        initial_positions = su.r.copy()
        initial_propag_times = survey.propagTimes.copy()
        initial_time = tk.currentTimeNorm.copy()
        initial_obs_time = tk.exoplanetObsTime.copy()

        exposure_start = 1.0 * u.day
        duration = 4.0 * u.day

        context = tl.life_reference_context(
            tl,
            sInd,
            None,
            None,
            mode,
            tk,
        )

        rotation_angles = (
            np.asarray(specs["life_reference_observation"]["rotation_angles_deg"])
            * u.deg
        )

        original_metrics = survey.get_life_target_detection_metrics

        evaluated_snr = []
        evaluated_times = []

        def record_metrics(**inputs):
            """Record physical interval results without replacing physics."""
            result = original_metrics(**inputs)

            evaluated_snr.append(result["snr"].copy())
            evaluated_times.append(survey.propagTimes[sInd].copy())

            self.assertEqual(
                inputs["integration_time"],
                1.0 * u.day,
            )

            return result

        with patch.object(
            survey,
            "get_life_target_detection_metrics",
            side_effect=record_metrics,
        ) as metrics:
            result = survey.get_life_temporal_detection_metrics(
                sInd,
                duration,
                mode,
                exposure_start=exposure_start,
                rotation_angles=rotation_angles,
                sky_positions=context["sky_positions"],
                pixel_solid_angles=context["pixel_solid_angles"],
                detector_pixels_per_output=context["detector_pixels_per_output"],
                rotation_fractions=context["rotation_fractions"],
            )

        self.assertEqual(metrics.call_count, 4)

        np.testing.assert_array_equal(
            result["planet_indices"],
            pInds,
        )

        expected_midpoints = np.array([1.5, 2.5, 3.5, 4.5])

        np.testing.assert_allclose(
            result["midpoint_times"].to_value(u.day),
            expected_midpoints,
        )

        np.testing.assert_allclose(
            u.Quantity(evaluated_times).to_value(u.day),
            expected_midpoints,
        )

        self.assertEqual(
            result["interval_snr"].shape,
            (4, pInds.size),
        )

        self.assertTrue(np.all(np.isfinite(result["interval_snr"])))

        self.assertTrue(np.all(result["snr"] > 0))

        np.testing.assert_allclose(
            result["snr"],
            np.linalg.norm(np.asarray(evaluated_snr), axis=0),
            rtol=1e-12,
        )

        # The observing geometry must evolve during the exposure.
        longitudes = result["local_zodi_longitudes"].to_value(u.deg)

        longitude_change = (longitudes[-1] - longitudes[0] + 180) % 360 - 180

        self.assertGreater(abs(longitude_change), 0.01)

        # Only the observed planetary system is propagated.
        self.assertFalse(
            np.allclose(
                su.r[pInds].to_value(u.AU),
                initial_positions[pInds].to_value(u.AU),
            )
        )

        np.testing.assert_array_equal(
            su.r[other_indices].to_value(u.AU),
            initial_positions[other_indices].to_value(u.AU),
        )

        self.assertEqual(
            survey.propagTimes[sInd],
            4.5 * u.day,
        )

        other_stars = np.arange(tl.nStars) != sInd

        np.testing.assert_array_equal(
            survey.propagTimes[other_stars].to_value(u.day),
            initial_propag_times[other_stars].to_value(u.day),
        )

        # Temporal calculation does not allocate mission time.
        self.assertEqual(tk.currentTimeNorm, initial_time)
        self.assertEqual(tk.exoplanetObsTime, initial_obs_time)
        self.assertEqual(survey.DRM, [])


if __name__ == "__main__":
    unittest.main()
