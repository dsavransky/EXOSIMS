"""Unit tests for LIFE completeness detection statistics."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord

from tests.SurveySimulation.test_LIFESurveySimulation import _detection_case
from EXOSIMS.Completeness.LIFECompleteness import (
    BatchedPlanningStar,
    LIFECompleteness,
)
from EXOSIMS.Observatory.LIFEObservatory import LIFEObservatory
from EXOSIMS.OpticalSystem.LIFEOpticalSystem import LIFEOpticalSystem
from EXOSIMS.Prototypes.Completeness import Completeness
from EXOSIMS.TargetList.LIFETargetList import LIFETargetList
from EXOSIMS.ZodiacalLight.LIFEZodiacalLight import LIFEZodiacalLight
from tests.TestSupport.LIFE import make_life_completeness_case


class TestLIFECompleteness(unittest.TestCase):
    """Validate LIFE Monte Carlo detection statistics."""

    def setUp(self):
        """Construct four simulated planetary systems."""
        self.times = (
            np.array(
                [
                    [1.0, 2.0, np.inf],
                    [np.inf, np.inf, np.inf],
                    [0.5, 2.5, 4.0],
                    [np.inf, np.inf, np.inf],
                ]
            )
            * u.h
        )

    def test_batched_planning_information_matches_reference(self):
        """Verify native optical equivalence without remote catalog downloads."""
        from EXOSIMS.Observatory.LIFEObservatory import LIFEObservatory
        from EXOSIMS.OpticalSystem.LIFEOpticalSystem import LIFEOpticalSystem
        from EXOSIMS.PlanetPhysicalModel.LIFEPlanetPhysicalModel import (
            LIFEPlanetPhysicalModel,
        )
        from EXOSIMS.TargetList.LIFETargetList import LIFETargetList
        from EXOSIMS.ZodiacalLight.LIFEZodiacalLight import LIFEZodiacalLight
        from scipy.interpolate import LinearNDInterpolator

        # Only the explicit optical evaluator is needed. Avoid the
        # prototype constructors' unrelated Vega photometry downloads.
        optical = LIFEOpticalSystem.__new__(LIFEOpticalSystem)
        optical.pupilDiam = 3.0 * u.m
        optical.pupilArea = np.pi * optical.pupilDiam**2 / 4
        zodi = LIFEZodiacalLight.__new__(LIFEZodiacalLight)
        zodi.zodi_intens_unit = u.W / (u.m**2 * u.sr * u.um)
        zodi.zodi_intens_unit_photon = u.photon / (u.s * u.m**2 * u.um * u.sr)
        zodi.load_zodi_wavelength_data()
        zodi.load_zodi_spatial_data()
        zodi.zodi_intensity_interp = LinearNDInterpolator(
            zodi.zodi_points.value, zodi.zodi_values.value, fill_value=np.nan
        )
        base_mode = dict(
            SNR=5.0,
            lam=11 * u.um,
            deltaLam=2 * u.um,
            attenuation=0.6,
            inst=dict(
                name="LIFE-spectrometer",
                Rs=33.3,
                QE=lambda wl: np.full(wl.shape, 0.7) / u.photon,
                idark=0.001 / u.s,
                texp=100 * u.s,
                sread=0.1,
            ),
            LIFE_background_method="fourier",
            LIFE_local_zodi_method="analytic",
            LIFE_fov_boundary="circle",
            LIFE_fov_taper="none",
        )
        positions = LIFEObservatory.calculate_collector_positions(
            np.array([0, 60, 120]) * u.deg,
            nulling_baseline=20.0,
            baseline_ratio=6.0,
            nulling_baseline_range=None,
            imaging_baseline_range=None,
        )
        context = dict(
            temperature=288 * u.K,
            position_angle=0 * u.rad,
            nEZ=1.0,
            collector_positions=positions,
            sky_positions=None,
            pixel_solid_angles=None,
            detector_pixels_per_output=3.0,
            rotation_fractions=np.array([0.0, 0.3, 0.7]),
        )
        tl = SimpleNamespace(
            nStars=1,
            Name=["STAR_A"],
            OpticalSystem=optical,
            ZodiacalLight=zodi,
            Teff=np.array([5772.0]) * u.K,
            radius=np.array([1.0]) * u.solRad,
            diameter=np.array([0.0009301]) * u.arcsec,
            dist=np.array([10.0]) * u.pc,
            L=np.ones(1),
            life_reference_context=lambda *a: context.copy(),
            blackbody_photon_flux_density=LIFETargetList.blackbody_photon_flux_density,
        )

        def system(count, dust):
            """Construct one synthetic universe in stable planet order.

            Args:
                count (int): Number of planets.
                dust (float): System-level exozodi abundance.

            Returns:
                dict: Physical and orbital arrays.
            """
            return {
                "e": np.linspace(0, 0.1, count),
                "nu": np.linspace(0.2, 0.8, count) * u.rad,
                "Porb": np.linspace(40, 365, count) * u.day,
                "a": np.linspace(0.3, 1, count) * u.AU,
                "w": np.linspace(0.1, 0.3, count) * u.rad,
                "O": np.linspace(0.2, 0.5, count) * u.rad,
                "I": np.linspace(0.1, 0.7, count) * u.rad,
                "star_distance": np.full(count, 10.0) * u.pc,
                "planet_sky_positions": (
                    np.column_stack(
                        (np.linspace(0.03, 0.1, count), np.linspace(0.02, 0.06, count))
                    )
                    * u.arcsec
                ),
                "Tp": np.linspace(250, 330, count) * u.K,
                "Rp": np.linspace(0.8, 1.7, count) * u.earthRad,
                "nEZ": np.full(count, dust),
            }

        systems = [system(2, 3.0), system(0, 0.0), system(1, 0.0), system(2, 7.5)]
        comp = LIFECompleteness.__new__(LIFECompleteness)
        comp.PlanetPopulation = SimpleNamespace(
            get_ppop_systems=lambda _: systems, get_ppop_star_id=lambda _: 0
        )
        comp.PlanetPhysicalModel = LIFEPlanetPhysicalModel

        for method in ("hankel_log", "thin_rings"):
            for local in ("mennesson", "darwinsim"):
                mode = dict(
                    base_mode,
                    LIFE_exozodi_method=method,
                    LIFE_local_zodi_model=local,
                )
                prepared = BatchedPlanningStar(comp, tl, 0, mode)
                for epoch in (None, 0.0, 5.0, 15.4):
                    coordinates = ((90 + (epoch or 0)) * u.deg, 30 * u.deg)
                    with self.subTest(method=method, local=local, epoch=epoch):
                        direct = comp.planning_information_rate(
                            tl, 0, mode, coordinates, epoch=epoch
                        )
                        batched = prepared.rate(coordinates, epoch)
                        self.assertEqual(batched.shape, direct.shape)
                        np.testing.assert_allclose(
                            batched, direct, rtol=1e-9, atol=1e-14
                        )
                        np.testing.assert_array_equal(batched[direct == 0], 0.0)

    def test_physical_completeness_contract(self):
        """Validate completeness with a fully initialized LIFE target list."""
        comp, tl = make_life_completeness_case(self)

        nominal = comp.target_completeness(tl)

        self.assertEqual(nominal.shape, (tl.nStars,))
        self.assertTrue(np.all((nominal >= 0) & (nominal <= 1)))

        for budget in (1 * u.day, np.ones(tl.nStars) * u.day):
            actual = comp.comp_per_intTime(
                budget,
                tl,
                np.arange(tl.nStars),
                None,
                None,
                None,
                tl.filter_mode,
            )

            self.assertEqual(actual.shape, (tl.nStars,))
            self.assertTrue(np.all((actual >= 0) & (actual <= 1)))

    def test_exosims_inheritance(self):
        """Use the standard EXOSIMS Completeness module type."""
        self.assertTrue(issubclass(LIFECompleteness, Completeness))
        self.assertEqual(LIFECompleteness._modtype, "Completeness")

    def test_detection_times_from_spectral_rates(self):
        """Check integration times and downstream detection statistics."""
        signal = (
            np.array(
                [
                    [[5.0, 0.0], [0.0, 0.0], [1.0, -1.0]],
                    [[0.0, 0.0], [2.0, 0.0], [0.0, 0.0]],
                ]
            )
            / u.s
        )
        variance = np.ones((2, 3, 2)) / u.s

        times = LIFEOpticalSystem.calc_life_int_time(
            signal, variance, snr_threshold=5.0
        )

        self.assertEqual(times.shape, (2, 3))
        self.assertTrue(times.unit.is_equivalent(u.s))

        expected = np.array([[1.0, np.nan, 12.5], [np.nan, 6.25, np.nan]])
        np.testing.assert_allclose(times.to_value(u.s), expected)

        seconds = times.to_value(u.s)
        thresholds = np.where(np.isnan(seconds), np.inf, seconds) * u.s
        result = LIFECompleteness.detection_statistics(thresholds, 2 * u.s)
        self.assertAlmostEqual(result["expected_detections"], 0.5)
        self.assertAlmostEqual(result["probability_at_least_one"], 0.5)

    def test_signed_spectral_signals(self):
        """Verify that positive and negative chopped signals do not cancel."""
        signal = np.array([[[3.0, -3.0]]]) / u.s
        variance = np.ones((1, 1, 2)) / u.s

        times = LIFEOpticalSystem.calc_life_int_time(
            signal, variance, snr_threshold=3.0
        )

        self.assertAlmostEqual(times[0, 0].to_value(u.s), 0.5)

    def test_unreachable_systematic_floor(self):
        """Return NaN when the optical systematic floor prevents detection."""
        signal = np.ones((1, 1, 2)) / u.s
        variance = np.ones((1, 1, 2)) / u.s
        systematic = np.ones((1, 1, 2)) / u.s

        times = LIFEOpticalSystem.calc_life_int_time(
            signal,
            variance,
            snr_threshold=5.0,
            systematic_rates=systematic,
        )

        self.assertTrue(np.isnan(times[0, 0].value))

    def test_empty_planet_slots_from_rates(self):
        """Allow simulated universes containing no planetary slots."""
        signal = np.empty((3, 0, 2)) / u.s
        variance = np.empty((3, 0, 2)) / u.s

        times = LIFEOpticalSystem.calc_life_int_time(
            signal, variance, snr_threshold=5.0
        )

        self.assertEqual(times.shape, (3, 0))
        result = LIFECompleteness.detection_statistics(times, 10 * u.h)
        self.assertEqual(result["expected_detections"], 0.0)

    def test_invalid_spectral_rate_inputs(self):
        """Reject incorrect dimensions, units and noise-rate shapes."""
        good_signal = np.ones((1, 1, 2)) / u.s
        good_variance = np.ones((1, 1, 2)) / u.s

        with self.assertRaises(TypeError):
            LIFEOpticalSystem.calc_life_int_time(good_signal.value, good_variance, 5.0)

        with self.assertRaises(ValueError):
            LIFEOpticalSystem.calc_life_int_time(
                np.ones((1, 1, 0)) / u.s,
                np.ones((1, 1, 0)) / u.s,
                5.0,
            )

        times = LIFEOpticalSystem.calc_life_int_time(
            np.ones((1, 2)) / u.s, np.ones((1, 2)) / u.s, 5.0
        )
        np.testing.assert_allclose(times.to_value(u.s), [12.5])

        with self.assertRaises(ValueError):
            LIFEOpticalSystem.calc_life_int_time(
                good_signal,
                np.ones((1, 1, 1)) / u.s,
                5.0,
            )

        with self.assertRaises(ValueError):
            LIFEOpticalSystem.calc_life_int_time(good_signal, good_variance, 0.0)

    def test_detection_statistics(self):
        """Distinguish expected yield and at-least-one probability."""
        result = LIFECompleteness.detection_statistics(self.times, 2 * u.h)
        self.assertAlmostEqual(result["expected_detections"], 0.75)
        self.assertAlmostEqual(result["probability_at_least_one"], 0.5)

    def test_detection_counts(self):
        """Preserve the individual planning universe detection counts."""
        counts = LIFECompleteness.detection_counts(
            self.times,
            2 * u.h,
        )

        np.testing.assert_array_equal(
            counts,
            [2, 0, 1, 0],
        )

    def test_joint_mission_detection_statistics(self):
        """Distinguish overlapping and complementary detections."""
        matrices = [
            np.array([[1], [1], [np.inf], [np.inf], [np.inf]]) * u.h,
            np.array([[1], [1], [np.inf], [np.inf], [np.inf]]) * u.h,
            np.array([[np.inf], [np.inf], [1], [1], [np.inf]]) * u.h,
        ]

        a, b, c = [
            LIFECompleteness.detection_counts(matrix, 1 * u.h) for matrix in matrices
        ]

        self.assertAlmostEqual(np.mean(a + b), 0.8)
        self.assertAlmostEqual(np.mean(a + c), 0.8)

        self.assertAlmostEqual(np.mean((a + b) > 0), 0.4)
        self.assertAlmostEqual(np.mean((a + c) > 0), 0.8)

    def test_inclusive_threshold(self):
        """Count planets detectable exactly at the time budget."""
        result = LIFECompleteness.detection_statistics(self.times, 4 * u.h)
        self.assertAlmostEqual(result["expected_detections"], 1.25)
        self.assertAlmostEqual(result["probability_at_least_one"], 0.5)

    def test_unit_conversion(self):
        """Verify consistent results for hours and seconds."""
        hours = LIFECompleteness.detection_statistics(self.times, 2 * u.h)
        seconds = LIFECompleteness.detection_statistics(self.times.to(u.s), 7200 * u.s)
        self.assertEqual(hours, seconds)

    def test_zero_observation_time(self):
        """Require positive observing time for a detection."""
        result = LIFECompleteness.detection_statistics(self.times, 0 * u.h)
        self.assertEqual(result["expected_detections"], 0.0)
        self.assertEqual(result["probability_at_least_one"], 0.0)

    def test_empty_planet_population(self):
        """Handle universes containing no planets."""
        times = np.empty((3, 0)) * u.h
        result = LIFECompleteness.detection_statistics(times, 10 * u.h)
        self.assertEqual(result["expected_detections"], 0.0)
        self.assertEqual(result["probability_at_least_one"], 0.0)

    def test_invalid_detection_times(self):
        """Reject nonphysical detection-time arrays."""
        invalid = [
            np.array([1.0, 2.0]) * u.h,
            np.empty((0, 2)) * u.h,
            np.array([[np.nan]]) * u.h,
            np.array([[-np.inf]]) * u.h,
            np.array([[-1.0]]) * u.h,
            np.array([[0.0]]) * u.h,
        ]

        for times in invalid:
            with self.subTest(shape=times.shape):
                with self.assertRaises(ValueError):
                    LIFECompleteness.detection_statistics(times, 2 * u.h)

    def test_invalid_budget(self):
        """Reject negative, infinite, and vector observation times."""
        invalid = [
            -1 * u.h,
            np.inf * u.h,
            np.nan * u.h,
            np.array([1.0, 2.0]) * u.h,
        ]

        for budget in invalid:
            with self.subTest(budget=budget):
                with self.assertRaises(ValueError):
                    LIFECompleteness.detection_statistics(self.times, budget)

    def test_units_required(self):
        """Reject detection times and budgets without physical units."""
        with self.assertRaises(TypeError):
            LIFECompleteness.detection_statistics(self.times.value, 2 * u.h)

        with self.assertRaises(TypeError):
            LIFECompleteness.detection_statistics(self.times, 2)

    def test_unimplemented_interfaces_are_blocked(self):
        """Prevent fallback to artificial prototype completeness."""
        comp = object.__new__(LIFECompleteness)

        calls = [
            ("completeness_update", (None,) * 4),
            ("comp_calc", (None,) * 3),
            ("dcomp_dt", (None,) * 7),
        ]

        for method, args in calls:
            with self.subTest(method=method):
                with self.assertRaises(NotImplementedError):
                    getattr(comp, method)(*args)

    @staticmethod
    def make_planet_universe(n_planets):
        """Create correctly shaped synthetic planet inputs."""
        return {
            "planet_sky_positions": np.zeros((n_planets, 2)) * u.mas,
            "planet_spectral_fluxes": (
                np.ones((n_planets, 2)) * u.photon / (u.s * u.m**2 * u.um)
            ),
        }

    def test_survey_detection_times_and_statistics(self):
        """Combine variable planet counts across independent universes."""
        survey = Mock()
        survey.get_life_detection_metrics.side_effect = [
            {"required_integration_time": np.array([1.0, np.nan]) * u.h},
            {"required_integration_time": np.array([2.0]) * u.h},
        ]

        observing = {
            "sInd": 0,
            "wavelengths": np.array([10.0, 12.0]) * u.um,
            "nEZ": 1.0,
        }
        universes = [
            self.make_planet_universe(2),
            self.make_planet_universe(1),
            self.make_planet_universe(0),
        ]

        times = LIFECompleteness.detection_times_from_evaluator(
            survey.get_life_detection_metrics, observing, universes, 2 * u.h
        )

        self.assertEqual(times.shape, (3, 2))
        np.testing.assert_allclose(
            times.to_value(u.h),
            [[1.0, np.inf], [2.0, np.inf], [np.inf, np.inf]],
        )
        self.assertEqual(survey.get_life_detection_metrics.call_count, 2)

        for call in survey.get_life_detection_metrics.call_args_list:
            self.assertEqual(call.kwargs["integration_time"].to_value(u.h), 2.0)

        result = LIFECompleteness.detection_statistics(times, 2 * u.h)
        self.assertAlmostEqual(result["expected_detections"], 2 / 3)
        self.assertAlmostEqual(result["probability_at_least_one"], 2 / 3)

    def test_independent_observation_evaluator(self):
        """Calculate completeness without an initialized survey object."""
        evaluator = Mock(
            side_effect=[
                {"required_integration_time": np.array([1.0, 3.0]) * u.h},
                {"required_integration_time": np.array([2.0]) * u.h},
            ]
        )

        observing = {
            "sInd": 0,
            "wavelengths": np.array([10.0, 12.0]) * u.um,
            "nEZ": 1.0,
        }

        universes = [
            self.make_planet_universe(2),
            self.make_planet_universe(0),
            self.make_planet_universe(1),
        ]

        times = LIFECompleteness.detection_times_from_evaluator(
            evaluator,
            observing,
            universes,
            2 * u.h,
        )

        np.testing.assert_allclose(
            times.to_value(u.h),
            [[1.0, 3.0], [np.inf, np.inf], [2.0, np.inf]],
        )

        self.assertEqual(evaluator.call_count, 2)

        result = LIFECompleteness.detection_statistics(times, 2 * u.h)

        self.assertAlmostEqual(result["expected_detections"], 2 / 3)
        self.assertAlmostEqual(result["probability_at_least_one"], 2 / 3)

    def test_all_universes_without_planets(self):
        """Return an empty planet axis without running instrument physics."""
        survey = Mock()
        observing = {"wavelengths": np.array([10.0, 12.0]) * u.um}
        universes = [
            self.make_planet_universe(0),
            self.make_planet_universe(0),
        ]

        times = LIFECompleteness.detection_times_from_evaluator(
            survey.get_life_detection_metrics, observing, universes, 1 * u.h
        )

        self.assertEqual(times.shape, (2, 0))
        survey.get_life_detection_metrics.assert_not_called()

    def test_invalid_survey_population(self):
        """Reject absent universes and inconsistent spectral dimensions."""
        survey = Mock()
        observing = {"wavelengths": np.array([10.0, 12.0]) * u.um}

        with self.assertRaises(ValueError):
            LIFECompleteness.detection_times_from_evaluator(
                survey.get_life_detection_metrics, observing, [], 1 * u.h
            )

        invalid = self.make_planet_universe(1)
        invalid["planet_spectral_fluxes"] = (
            np.ones((1, 3)) * u.photon / (u.s * u.m**2 * u.um)
        )

        with self.assertRaisesRegex(ValueError, "Planet spectra"):
            LIFECompleteness.detection_times_from_evaluator(
                survey.get_life_detection_metrics, observing, [invalid], 1 * u.h
            )

    def test_invalid_survey_detection_time(self):
        """Reject invalid detection times returned by SurveySimulation."""
        survey = Mock()
        survey.get_life_detection_metrics.return_value = {
            "required_integration_time": np.array([-1.0]) * u.s
        }

        observing = {"wavelengths": np.array([10.0, 12.0]) * u.um}

        with self.assertRaisesRegex(ValueError, "invalid detection times"):
            LIFECompleteness.detection_times_from_evaluator(
                survey.get_life_detection_metrics,
                observing,
                [self.make_planet_universe(1)],
                1 * u.h,
            )

    def make_ppop_detection_case(
        self,
        companion_nEZ=1.0,
        companion_distance=10.0,
    ):
        """Construct a physical planning population and reference target list."""
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)

        path = Path(temp.name) / "ppop.txt"

        columns = (
            "Nuniverse Nstar name Rp Mp Porb ap ep ip Omegap "
            "omegap thetap rp AngSep Abond AgeomVIS AgeomMIR Tp Ds z"
        ).split()

        def planet(universe_id, radius, a, anomaly, nEZ, distance=10.0):
            """Construct one physical planetary catalog record."""
            return (
                universe_id,
                0,
                "STAR_A",
                radius,
                radius**3,
                365.25 * a**1.5,
                a,
                0.0,
                0.0,
                0.0,
                0.0,
                anomaly,
                a,
                a / distance,
                0.3,
                0.2,
                0.05,
                288.0,
                distance,
                nEZ,
            )

        rows = [
            planet(0, 1.0, 1.0, 0.0, 1.0),
            planet(
                0,
                5.0,
                1.5,
                0.7,
                companion_nEZ,
                companion_distance,
            ),
            planet(2, 1.0, 1.0, 0.0, 1.0),
            planet(3, 1.0, 1.0, 0.0, 20.0),
        ]

        with path.open("w", encoding="utf-8") as stream:
            stream.write("P-Pop test catalog\n")
            stream.write("\t".join(columns) + "\n")

            for row in rows:
                stream.write("\t".join(map(str, row)) + "\n")

        comp = LIFECompleteness(
            ppop_catalog=path,
            ppop_total_universes=4,
            ppop_nstars=2,
            ppop_star_names=["STAR_A", "STAR_B"],
            modules={
                "PlanetPopulation": "LIFEPlanetPopulation",
                "PlanetPhysicalModel": "LIFEPlanetPhysicalModel",
            },
            life_detection_cache_dir=False,
            cachedir=temp.name,
            verbose=False,
        )

        tl = object.__new__(LIFETargetList)

        # Deliberately reverse the generating-star order.
        tl.Name = np.array(["STAR_B", "STAR_A"])
        tl.nStars = 2
        tl.Teff = np.array([5772.0, 5772.0]) * u.K
        tl.radius = np.array([1.0, 1.0]) * u.Rsun
        tl.dist = np.array([10.0, 10.0]) * u.pc
        tl.L = np.array([1.0, 1.0])
        tl.diameter = 2.0 * (tl.radius / tl.dist).decompose().value * u.rad

        tl.coords = SkyCoord(
            ra=[0.0, 45.0] * u.deg,
            dec=[0.0, 20.0] * u.deg,
            distance=tl.dist,
            frame="icrs",
        )

        tl.ZodiacalLight = LIFEZodiacalLight(verbose=False)

        tl.OpticalSystem = LIFEOpticalSystem(
            pupilDiam=3.0,
            obscurFac=0.0,
            scienceInstruments=[
                {
                    "name": "LIFE-spectrometer",
                    "QE": 0.7,
                    "optics": 0.8,
                }
            ],
            starlightSuppressionSystems=[
                {
                    "name": "nuller",
                    "lam": 10000,
                    "optics": 0.75,
                }
            ],
            observingModes=[
                {
                    "instName": "LIFE-spectrometer",
                    "systName": "nuller",
                    "SNR": 5.0,
                    "LIFE_lambda_min": 10000,
                    "LIFE_lambda_max": 12000,
                    "LIFE_background_method": "fourier",
                    "LIFE_exozodi_method": "hankel_log",
                    "LIFE_local_zodi_method": "analytic",
                    "LIFE_fov_boundary": "circle",
                    "LIFE_fov_taper": "none",
                }
            ],
            verbose=False,
        )

        tl.life_reference_context = tl.make_life_reference_context(
            LIFEObservatory,
            nulling_baseline=20.0 * u.m,
            baseline_ratio=6.0,
            nulling_baseline_range=(10.0, 100.0),
            imaging_baseline_range=None,
            rotation_angles=np.array([0.0, 60.0, 120.0]) * u.deg,
            temperature=500.0 * u.K,
            position_angle=90.0 * u.deg,
            nEZ=99.0,
            local_zodi_longitude=135.0 * u.deg,
            detector_pixels_per_output=3.0,
            sky_positions=None,
            pixel_solid_angles=None,
        )

        return comp, tl, tl.OpticalSystem.observingModes[0]

    def test_ppop_physical_detection_times(self):
        """Connect the real planning population to LIFE spectral physics."""
        comp, tl, mode = self.make_ppop_detection_case()

        times = comp.get_ppop_detection_times(tl, 1, mode)
        seconds = times.to_value(u.s)

        self.assertEqual(times.shape, (4, 2))

        self.assertTrue(np.all(np.isfinite(seconds[0])))
        self.assertTrue(np.all(np.isposinf(seconds[1])))
        self.assertTrue(np.isfinite(seconds[2, 0]))
        self.assertTrue(np.isposinf(seconds[2, 1]))
        self.assertTrue(np.isfinite(seconds[3, 0]))
        self.assertTrue(np.isposinf(seconds[3, 1]))

        # Companion-planet photon noise increases the required exposure.
        self.assertGreater(seconds[0, 0], seconds[2, 0])

        # Higher exozodiacal emission increases the required exposure.
        self.assertGreater(seconds[3, 0], seconds[2, 0])

        OS = tl.OpticalSystem
        wavelengths, widths = OS.get_spectral_bins_from_mode(mode)

        context = tl.life_reference_context(tl, 1, None, None, mode, None)

        context.pop("temperature")
        context.pop("position_angle")
        context.pop("nEZ")

        stellar_spectrum = tl.blackbody_photon_flux_density(
            wavelengths,
            tl.Teff[1],
            tl.radius[1],
            tl.dist[1],
        )[0]

        systems = comp.PlanetPopulation.get_ppop_systems(0)

        for universe_id in (0, 2, 3):
            system = systems[universe_id]

            spectra = comp.PlanetPhysicalModel.get_thermal_spectrum(
                wavelengths,
                system["Tp"],
                system["Rp"],
                system["star_distance"],
            )

            direct = OS.get_life_reference_detection_metrics(
                tl,
                sInd=1,
                wavelengths=wavelengths,
                bin_widths=widths,
                planet_sky_positions=system["planet_sky_positions"],
                planet_spectral_fluxes=spectra,
                stellar_angular_radius=tl.diameter[1] / 2,
                stellar_spectral_flux=stellar_spectrum,
                mode=mode,
                integration_time=1 * u.s,
                nEZ=float(system["nEZ"][0]),
                **context,
            )

            expected = direct["required_integration_time"]

            np.testing.assert_allclose(
                seconds[universe_id, : len(expected)],
                expected.to_value(u.s),
                rtol=1e-12,
            )

        budget = 1.01 * np.max(seconds[np.isfinite(seconds)]) * u.s

        statistics = comp.detection_statistics(times, budget)

        self.assertAlmostEqual(
            statistics["expected_detections"],
            1.0,
        )

        self.assertAlmostEqual(
            statistics["probability_at_least_one"],
            0.75,
        )

    def test_ppop_completeness_interfaces(self):
        """Expose physical detection statistics through EXOSIMS interfaces."""
        comp, tl, mode = self.make_ppop_detection_case()

        times = comp.get_ppop_detection_times(tl, 1, mode)
        seconds = times.to_value(u.s)

        budget = 1.01 * np.max(seconds[np.isfinite(seconds)]) * u.s

        tl.filter_mode = mode
        tl.int_tmin = (
            np.repeat(
                budget.to_value(u.s),
                tl.nStars,
            )
            * u.s
        )

        statistics = comp.get_ppop_detection_statistics(
            budget,
            tl,
            [0, 1],
            mode,
        )

        np.testing.assert_allclose(
            statistics["expected_detections"],
            [0.0, 1.0],
        )

        np.testing.assert_allclose(
            statistics["probability_at_least_one"],
            [0.0, 0.75],
        )

        np.testing.assert_allclose(
            comp.target_completeness(tl),
            [0.0, 0.75],
        )

        actual = comp.comp_per_intTime(
            budget,
            tl,
            [1, 0],
            None,
            None,
            None,
            mode,
        )

        np.testing.assert_allclose(actual, [0.75, 0.0])

        budgets = np.array([0.0, budget.to_value(u.s)]) * u.s

        actual = comp.comp_per_intTime(
            budgets,
            tl,
            [1, 1],
            None,
            None,
            None,
            mode,
        )

        np.testing.assert_allclose(actual, [0.0, 0.75])

        # Preserve undefined reference completeness rather than inventing
        # a detection probability for an undefined reference exposure.
        tl.int_tmin[1] = np.nan * u.s

        actual = comp.target_completeness(tl)

        self.assertEqual(actual[0], 0.0)
        self.assertTrue(np.isnan(actual[1]))

        actual = comp.comp_per_intTime(
            budget,
            tl,
            [1],
            None,
            None,
            None,
            mode,
        )

        np.testing.assert_allclose(actual, [0.75])

    def test_ppop_detection_time_cache(self):
        """Reuse physical detection times across exposure budgets."""
        comp, tl, mode = self.make_ppop_detection_case()

        with patch.object(
            comp,
            "get_ppop_detection_times",
            wraps=comp.get_ppop_detection_times,
        ) as evaluator:
            first = comp.get_ppop_detection_statistics(
                1 * u.h,
                tl,
                [1, 0],
                mode,
            )

            self.assertEqual(evaluator.call_count, 2)

            comp.get_ppop_detection_statistics(
                10 * u.h,
                tl,
                [1, 0],
                mode,
            )

            self.assertEqual(evaluator.call_count, 2)

            # Reorder the target catalog while preserving physical
            # stellar identities and properties.
            for name in (
                "Name",
                "Teff",
                "radius",
                "dist",
                "L",
                "diameter",
                "coords",
            ):
                setattr(tl, name, getattr(tl, name)[::-1])

            reordered = comp.get_ppop_detection_statistics(
                1 * u.h,
                tl,
                [0, 1],
                mode,
            )

            self.assertEqual(evaluator.call_count, 2)

            for name in first:
                np.testing.assert_array_equal(
                    reordered[name],
                    first[name],
                )

            # Changing the detection threshold requires new times.
            mode["SNR"] *= 2

            comp.get_ppop_detection_statistics(
                1 * u.h,
                tl,
                [0],
                mode,
            )

            self.assertEqual(evaluator.call_count, 3)

            # Explicit invalidation supports changed physical settings.
            comp.clear_ppop_detection_cache()

            comp.get_ppop_detection_statistics(
                1 * u.h,
                tl,
                [0],
                mode,
            )

            self.assertEqual(evaluator.call_count, 4)

            # A distinct observing mode also invalidates cached times.
            new_mode = dict(mode)

            comp.get_ppop_detection_statistics(
                1 * u.h,
                tl,
                [0],
                new_mode,
            )

            self.assertEqual(evaluator.call_count, 5)

    def test_default_detection_cache(self):
        """Use the native cache directory and preserve explicit opt-out."""
        native, tl, mode = self.make_ppop_detection_case()
        pop = native.PlanetPopulation
        specs = dict(
            ppop_catalog=pop.ppop_catalog,
            ppop_total_universes=pop.ppop_total_universes,
            ppop_nstars=pop.ppop_nstars,
            ppop_star_names=pop.ppop_star_names,
            modules={
                "PlanetPopulation": "LIFEPlanetPopulation",
                "PlanetPhysicalModel": "LIFEPlanetPhysicalModel",
            },
            cachedir=native.cachedir,
            verbose=False,
        )
        expected = Path(native.cachedir).resolve() / "LIFE" / "detection"
        self.assertIsNone(native._life_detection_cache)
        self.assertIs(native._outspec["life_detection_cache_dir"], False)
        cold = LIFECompleteness(**specs)
        warm = LIFECompleteness(**specs, life_detection_cache_dir=None)
        disabled = LIFECompleteness(
            **specs,
            life_detection_cache_dir=native._outspec["life_detection_cache_dir"],
        )
        self.assertIsNone(disabled._life_detection_cache)
        self.assertIs(disabled._outspec["life_detection_cache_dir"], False)
        for comp in (cold, warm):
            self.assertEqual(comp._life_detection_cache.directory, expected)
            self.assertEqual(comp._outspec["life_detection_cache_dir"], str(expected))
        for index in (0, 1):
            reference = native.get_ppop_detection_times(tl, index, mode)
            calculated = cold.get_ppop_detection_times(tl, index, mode)
            np.testing.assert_array_equal(calculated.value, reference.value)
            with patch.object(
                warm,
                "_calculate_ppop_detection_times",
                side_effect=AssertionError("Unexpected calculation"),
            ):
                loaded = warm.get_ppop_detection_times(tl, index, mode)
            np.testing.assert_array_equal(loaded.value, reference.value)
        self.assertEqual(cold.life_detection_cache_stats["misses"], 2)
        self.assertEqual(warm.life_detection_cache_stats["disk_hits"], 2)

    def test_parallel_detection_cache(self):
        """Compare cold threaded matrices and warm cache reuse to serial physics."""
        native, tl, mode = self.make_ppop_detection_case()
        mode = dict(mode, LIFE_local_zodi_model="darwinsim")
        pop = native.PlanetPopulation
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        specs = dict(
            ppop_catalog=pop.ppop_catalog,
            ppop_total_universes=pop.ppop_total_universes,
            ppop_nstars=pop.ppop_nstars,
            ppop_star_names=pop.ppop_star_names,
            modules={
                "PlanetPopulation": "LIFEPlanetPopulation",
                "PlanetPhysicalModel": "LIFEPlanetPhysicalModel",
            },
            life_detection_cache_dir=directory.name,
            cachedir=native.cachedir,
            verbose=False,
            life_workers=2,
        )
        cold = LIFECompleteness(**specs)
        cold.prepare_ppop_detection_times(tl, [0, 1, 0], mode)
        self.assertEqual(cold.life_detection_cache_stats["misses"], 2)
        warm = LIFECompleteness(**specs)
        with patch.object(
            warm, "_calculate_ppop_detection_times", side_effect=AssertionError
        ):
            warm.prepare_ppop_detection_times(tl, [1, 0], mode)
        self.assertEqual(warm.life_detection_cache_stats["disk_hits"], 2)
        for index in (0, 1):
            expected = native.get_ppop_detection_times(tl, index, mode)
            for comp in (cold, warm):
                actual = comp.get_ppop_detection_times(tl, index, mode)
                np.testing.assert_array_equal(actual.value, expected.value)

    def test_worker_configuration(self):
        """Reject invalid worker counts and bound automatic selection."""
        resolve = LIFECompleteness._resolve_life_workers
        for value in (True, False, 0, -1, 1.5, None, "2"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                resolve(value)
        self.assertEqual(resolve(16), 16)
        with patch("os.cpu_count", return_value=18):
            self.assertEqual(resolve("auto"), 4)
        with patch("os.cpu_count", return_value=None):
            self.assertEqual(resolve("auto"), 1)

    def test_persistent_detection_cache(self):
        """Preserve native physics across independent cache instances."""
        native, tl, mode = self.make_ppop_detection_case()

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)

        def new_completeness():
            pop = native.PlanetPopulation

            return LIFECompleteness(
                ppop_catalog=pop.ppop_catalog,
                ppop_total_universes=pop.ppop_total_universes,
                ppop_nstars=pop.ppop_nstars,
                ppop_star_names=pop.ppop_star_names,
                modules={
                    "PlanetPopulation": "LIFEPlanetPopulation",
                    "PlanetPhysicalModel": "LIFEPlanetPhysicalModel",
                },
                life_detection_cache_dir=directory.name,
                cachedir=native.cachedir,
                verbose=False,
            )

        cold = new_completeness()
        warm = new_completeness()

        # Include a star without any planetary records.
        for index in (0, 1):
            reference = native.get_ppop_detection_times(tl, index, mode)

            calculated = cold.get_ppop_detection_times(tl, index, mode)

            np.testing.assert_array_equal(
                calculated.to_value(u.s),
                reference.to_value(u.s),
            )

        self.assertEqual(cold.life_detection_cache_stats["misses"], 2)

        with (
            patch.object(
                warm,
                "_calculate_ppop_detection_times",
                side_effect=AssertionError("Unexpected calculation"),
            ),
            patch.object(
                warm.PlanetPopulation,
                "_load_ppop_data",
                side_effect=AssertionError("Unexpected population loading"),
            ),
        ):
            for index in (0, 1):
                loaded = warm.get_ppop_detection_times(tl, index, mode)

                reference = native.get_ppop_detection_times(tl, index, mode)

                np.testing.assert_array_equal(
                    loaded.to_value(u.s),
                    reference.to_value(u.s),
                )

                self.assertFalse(loaded.value.flags.writeable)

            for hours in (1, 10, 100):
                expected = native.get_ppop_detection_statistics(
                    hours * u.h, tl, [0, 1], mode
                )

                actual = warm.get_ppop_detection_statistics(
                    hours * u.h, tl, [0, 1], mode
                )

                for name in expected:
                    np.testing.assert_array_equal(actual[name], expected[name])

            # Reordering must not invalidate physical matrices.
            for name in (
                "Name",
                "Teff",
                "radius",
                "dist",
                "L",
                "diameter",
                "coords",
            ):
                setattr(tl, name, getattr(tl, name)[::-1])

            warm.get_ppop_detection_times(tl, 0, mode)
            warm.get_ppop_detection_times(tl, 1, mode)

        self.assertFalse(hasattr(warm.PlanetPopulation, "_ppop_data"))

        self.assertEqual(warm.life_detection_cache_stats["misses"], 0)

        # Change the actual instrument configuration in place.
        mode["SNR"] *= 2

        updated = warm.get_ppop_detection_times(tl, 0, mode)
        reference = native.get_ppop_detection_times(tl, 0, mode)

        np.testing.assert_array_equal(
            updated.to_value(u.s),
            reference.to_value(u.s),
        )

        self.assertEqual(warm.life_detection_cache_stats["misses"], 1)

        # Verify statistics do not reuse stale in-memory entries.
        actual = warm.get_ppop_detection_statistics(10 * u.h, tl, [0], mode)

        expected = native.detection_statistics(reference, 10 * u.h)

        for name in expected:
            self.assertEqual(actual[name][0], expected[name])

    def test_persistent_cache_storage(self):
        """Check persistent matrix integrity and invalidation."""
        from EXOSIMS.util.LIFEDetectionCache import LIFEDetectionCache

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)

        cache = LIFEDetectionCache(directory.name)

        inputs = {
            "star_id": 196,
            "population": "test",
            "snr": 5.0,
            "baseline_m": 10.0,
        }

        matrix = np.array(
            [
                [3600.0, 7200.0],
                [1800.0, np.inf],
                [np.inf, np.inf],
            ],
            dtype=np.float64,
        )

        self.assertIsNone(cache.load(inputs, 3))

        cache.store(inputs, matrix, 3)

        loaded = cache.load(inputs, 3)

        np.testing.assert_array_equal(loaded, matrix)

        self.assertIsInstance(loaded, np.memmap)
        self.assertFalse(loaded.flags.writeable)

        for changed in (
            dict(inputs, snr=7.0),
            dict(inputs, baseline_m=20.0),
            dict(inputs, population="different"),
        ):
            self.assertIsNone(cache.load(changed, 3))

        entry = cache.directory / cache.fingerprint(inputs)

        with (entry / "times.npy").open("ab") as stream:
            stream.write(b"corruption")

        with self.assertRaises(ValueError):
            cache.load(inputs, 3)

    def test_continuous_completeness_curves(self):
        """Check inclusive knots, monotonicity, normalization and derivatives."""
        curves = LIFECompleteness._fit_detection_curves(self.times, 4 * 3600, 8)
        edges = np.linspace(0, 4 * 3600, 9)
        grid = np.linspace(0, 4 * 3600, 1001)
        for name, (curve, derivative) in curves.items():
            exact = [
                LIFECompleteness.detection_statistics(self.times, t * u.s)[name]
                for t in edges
            ]
            np.testing.assert_allclose(curve(edges), exact, atol=1e-12)
            self.assertTrue(np.all(np.diff(curve(grid)) >= -1e-12))
            self.assertTrue(np.all(derivative(grid) >= -1e-12))
            middle = (edges[1:] + edges[:-1]) / 2
            numerical = (curve(middle + 0.01) - curve(middle - 0.01)) / 0.02
            np.testing.assert_allclose(derivative(middle), numerical, atol=1e-11)
        self.assertEqual(curves["expected_detections"][0](edges[-1]), 1.25)
        self.assertEqual(curves["probability_at_least_one"][0](edges[-1]), 0.5)

    def test_continuous_empty_and_unreachable_populations(self):
        """Empty systems and thresholds beyond the horizon contribute zero."""
        for times in (
            np.empty((4, 0)) * u.s,
            np.full((4, 2), np.inf) * u.s,
            np.full((4, 2), 100.0) * u.s,
        ):
            with self.subTest(shape=times.shape):
                curves = LIFECompleteness._fit_detection_curves(times, 10.0, 4)
                for curve, derivative in curves.values():
                    np.testing.assert_array_equal(curve([0, 5, 10]), 0.0)
                    np.testing.assert_array_equal(derivative([0, 5, 10]), 0.0)

    def test_continuous_completeness_interfaces(self):
        """Opt-in values and derivatives use identical curves and physical cache."""
        comp, tl, mode = self.make_ppop_detection_case()
        with patch.object(
            comp, "get_ppop_detection_times", return_value=self.times
        ) as evaluator:
            args = (tl, [1], None, None, None, mode)
            exact = comp.comp_per_intTime(0.75 * u.h, *args)
            np.testing.assert_allclose(exact, [0.25])
            with self.assertRaises(NotImplementedError):
                comp.dcomp_dt(0.75 * u.h, *args)
            comp.configure_continuous_completeness(4 * u.h, n_bins=8)
            actual = comp.comp_per_intTime(0.75 * u.h, *args)
            gradient = comp.dcomp_dt(0.75 * u.h, *args)
            delta = 0.01 * u.s
            numerical = (
                comp.comp_per_intTime(0.75 * u.h + delta, *args)
                - comp.comp_per_intTime(0.75 * u.h - delta, *args)
            ) / (2 * delta)
            np.testing.assert_allclose(
                gradient.to_value(1 / u.s), numerical.to_value(1 / u.s), atol=1e-11
            )
            stats = comp.get_ppop_detection_statistics(
                0.75 * u.h, tl, [1], mode, continuous=True
            )
            np.testing.assert_allclose(actual, stats["probability_at_least_one"])
            np.testing.assert_allclose(
                gradient.to_value(1 / u.s),
                stats["d_probability_at_least_one_dt"].to_value(1 / u.s),
            )
            np.testing.assert_allclose(
                comp.get_ppop_detection_statistics(0.75 * u.h, tl, [1], mode)[
                    "probability_at_least_one"
                ],
                exact,
            )
            self.assertEqual(evaluator.call_count, 1)
            self.assertEqual(len(comp._ppop_continuous_cache), 1)
            with self.assertRaises(ValueError):
                comp.comp_per_intTime(5 * u.h, *args)
            with self.assertRaises(NotImplementedError):
                comp.dcomp_dt(1 * u.h, *args, TK=object())
            comp.clear_ppop_detection_cache()
            self.assertEqual(len(comp._ppop_continuous_cache), 0)
            comp.comp_per_intTime(1 * u.h, *args)
            self.assertEqual(evaluator.call_count, 2)
            comp.configure_continuous_completeness(None)
            np.testing.assert_allclose(comp.comp_per_intTime(0.75 * u.h, *args), exact)
            self.assertEqual(evaluator.call_count, 2)
            with self.assertRaises(NotImplementedError):
                comp.dcomp_dt(1 * u.h, *args)

    def test_continuous_configuration_and_vector_inputs(self):
        """Validate study settings and standard vector/broadcasting contracts."""
        comp, tl, mode = self.make_ppop_detection_case()
        for horizon in (0 * u.s, -1 * u.s, np.inf * u.s, [1, 2] * u.s):
            with self.subTest(horizon=horizon):
                with self.assertRaises(ValueError):
                    comp.configure_continuous_completeness(horizon)
        with self.assertRaises(TypeError):
            comp.configure_continuous_completeness(1)
        for bins in (0, -1, 1.5, True):
            with self.subTest(bins=bins):
                with self.assertRaises(ValueError):
                    comp.configure_continuous_completeness(4 * u.h, bins)
        comp.configure_continuous_completeness(4 * u.h, 8)
        with patch.object(comp, "get_ppop_detection_times", return_value=self.times):
            stats = comp.get_ppop_detection_statistics(
                [0, 4] * u.h, tl, [1, 1], mode, continuous=True
            )
            np.testing.assert_allclose(stats["expected_detections"], [0, 1.25])
            np.testing.assert_allclose(stats["probability_at_least_one"], [0, 0.5])
            self.assertEqual(stats["d_expected_detections_dt"].shape, (2,))
            empty = comp.get_ppop_detection_statistics(
                1 * u.h, tl, [], mode, continuous=True
            )
            self.assertEqual(empty["d_probability_at_least_one_dt"].shape, (0,))
            comp.configure_continuous_completeness(4 * u.h, 16)
            self.assertEqual(len(comp._ppop_continuous_cache), 0)

    def test_ppop_completeness_input_validation(self):
        """Reject invalid budgets, target indices and unsupported overrides."""
        comp, tl, mode = self.make_ppop_detection_case()

        for budget in (
            -1 * u.s,
            np.nan * u.s,
            np.inf * u.s,
            np.ones((2, 2)) * u.s,
            np.ones(3) * u.s,
        ):
            with self.subTest(budget=budget):
                with self.assertRaises(ValueError):
                    comp.get_ppop_detection_statistics(
                        budget,
                        tl,
                        [0, 1],
                        mode,
                    )

        for indices in (
            [-1],
            [2],
            [0.5],
            [True],
            [[0, 1]],
        ):
            with self.subTest(indices=indices):
                with self.assertRaises(ValueError):
                    comp.get_ppop_detection_statistics(
                        1 * u.h,
                        tl,
                        indices,
                        mode,
                    )

        with self.assertRaises(TypeError):
            comp.get_ppop_detection_statistics(
                1.0,
                tl,
                [0],
                mode,
            )

        for overrides in (
            {"C_b": 1 / u.s},
            {"C_sp": 1 / u.s},
            {"TK": object()},
        ):
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(
                    NotImplementedError,
                    "fixed reference conditions",
                ):
                    comp.comp_per_intTime(
                        1 * u.h,
                        tl,
                        [0],
                        None,
                        None,
                        None,
                        mode,
                        **overrides,
                    )

        empty = comp.get_ppop_detection_statistics(
            1 * u.h,
            tl,
            [],
            mode,
        )

        self.assertEqual(empty["expected_detections"].shape, (0,))
        self.assertEqual(empty["probability_at_least_one"].shape, (0,))

    def test_ppop_empty_and_unknown_targets(self):
        """Distinguish verified empty systems from unknown target stars."""
        comp, tl, mode = self.make_ppop_detection_case()

        with patch.object(
            tl.OpticalSystem,
            "get_life_reference_detection_metrics",
            side_effect=AssertionError("Empty system evaluated."),
        ):
            times = comp.get_ppop_detection_times(tl, 0, mode)

        self.assertEqual(times.shape, (4, 0))

        statistics = comp.detection_statistics(times, 100 * u.h)

        self.assertEqual(statistics["expected_detections"], 0.0)
        self.assertEqual(statistics["probability_at_least_one"], 0.0)

        tl.Name[0] = "UNKNOWN"

        with self.assertRaisesRegex(ValueError, "Unverified P-Pop"):
            comp.get_ppop_detection_times(tl, 0, mode)

        with self.assertRaisesRegex(ValueError, "valid target star"):
            comp.get_ppop_detection_times(tl, 2, mode)

    def test_ppop_inconsistent_system_properties(self):
        """Reject ambiguous dust levels and incompatible stellar distances."""
        for options, message in (
            ({"companion_nEZ": 5.0}, "system-level nEZ"),
            ({"companion_distance": 20.0}, "stellar distances disagree"),
        ):
            with self.subTest(options=options):
                comp, tl, mode = self.make_ppop_detection_case(**options)

                with self.assertRaisesRegex(ValueError, message):
                    comp.get_ppop_detection_times(tl, 1, mode)

    def test_real_survey_detection_integration(self):
        """Reuse the existing physical LIFE SurveySimulation test case."""
        survey, inputs = _detection_case()

        observation_time = inputs["integration_time"]
        observing = {
            key: value
            for key, value in inputs.items()
            if key
            not in (
                "integration_time",
                "planet_sky_positions",
                "planet_spectral_fluxes",
            )
        }
        universe = {
            "planet_sky_positions": inputs["planet_sky_positions"],
            "planet_spectral_fluxes": inputs["planet_spectral_fluxes"],
        }

        actual = LIFECompleteness.detection_times_from_evaluator(
            survey.get_life_detection_metrics, observing, [universe], observation_time
        )

        expected = survey.get_life_detection_metrics(**inputs)[
            "required_integration_time"
        ]

        self.assertEqual(actual.shape, (1, 2))
        np.testing.assert_allclose(
            actual[0].to_value(u.s),
            np.where(
                np.isnan(expected.to_value(u.s)),
                np.inf,
                expected.to_value(u.s),
            ),
        )


if __name__ == "__main__":
    unittest.main()
