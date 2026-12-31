"""Focused unittest checks for LIFE stellar properties and blackbody fluxes.

Run from the root of EXOSIMS:
    python -m unittest discover -s tests/TargetList -p 'test_LIFETargetList.py' -v

Optional cached-LTC4 physical-catalog integration check:
    LIFE_LTC4_INTEGRATION=1 python -m unittest discover -s tests/TargetList -p 'test_LIFETargetList.py' -v
"""

import json
import os
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import astropy.units as u
import numpy as np
from astropy.constants import c, h
from astropy.modeling.physical_models import BlackBody
from unittest.mock import patch

from astropy.coordinates import BarycentricMeanEcliptic, SkyCoord
from EXOSIMS.Completeness.LIFECompleteness import LIFECompleteness
from EXOSIMS.Observatory.LIFEObservatory import LIFEObservatory
from EXOSIMS.OpticalSystem.LIFEOpticalSystem import LIFEOpticalSystem
from EXOSIMS.PlanetPhysicalModel.LIFEPlanetPhysicalModel import (
    LIFEPlanetPhysicalModel,
)
from EXOSIMS.Prototypes.TargetList import TargetList
from EXOSIMS.TargetList.LIFETargetList import (
    LIFETargetList,
    reference_rotation_angles,
)
from EXOSIMS.ZodiacalLight.LIFEZodiacalLight import LIFEZodiacalLight
from tests.TestSupport.LIFE import make_full_life_mission_specs


class TestLIFETargetList(unittest.TestCase):
    """Unit tests for LIFE stellar fluxes and physical catalog properties."""

    def test_reference_rotation_samples(self):
        """Generate the original full rotation exactly; preserve custom angles."""
        np.testing.assert_array_equal(
            reference_rotation_angles({"rotation_samples": 360}),
            np.arange(360, dtype=float),
        )
        np.testing.assert_array_equal(
            reference_rotation_angles({"rotation_samples": 3}),
            [0.0, 120.0, 240.0],
        )
        explicit = [8.0, 42.5, 179.0]
        self.assertIs(
            reference_rotation_angles({"rotation_angles_deg": explicit}), explicit
        )
        for config in (
            {},
            {"rotation_angles_deg": explicit, "rotation_samples": 3},
            *({"rotation_samples": count} for count in (0, -1, True, 2.5, "360")),
        ):
            with self.subTest(config=config):
                with self.assertRaises(ValueError):
                    reference_rotation_angles(config)

    def test_preset_target_selection(self):
        """Preserve catalog order, spelling and independent population IDs."""
        tl = self.make_list()
        tl.Name = np.array([" Star B", "Unrelated", "STAR A"])
        tl._outspec = {}
        tl.cherryPickStars = None

        def population(identifier, mapping):
            return SimpleNamespace(
                _ppop_catalog_identifier=identifier,
                _ppop_star_names_by_id=mapping,
                _normalize_star_name=lambda name: "".join(name.split()).casefold(),
            )

        tl.PlanetPopulation = population("evaluation", {0: "stara", 1: "starb"})
        tl.Completeness = SimpleNamespace(
            PlanetPopulation=population("planning", {0: "starb", 1: "stara"})
        )
        tl._select_population_targets()
        self.assertEqual(tl.cherryPickStars, [" Star B", "STAR A"])
        self.assertEqual(tl._outspec["cherryPickStars"], tl.cherryPickStars)

        tl.cherryPickStars = ["STAR A"]
        tl._select_population_targets()
        self.assertEqual(tl.cherryPickStars, ["STAR A"])

        tl.cherryPickStars = None
        tl.PlanetPopulation._ppop_catalog_identifier = None
        tl._select_population_targets()
        self.assertIsNone(tl.cherryPickStars)
        tl.PlanetPopulation._ppop_catalog_identifier = "evaluation"

        for names, message in (
            (["STAR A"], "missing preset stars"),
            (["STAR A", "STAR B", "StarB"], "Duplicate LIFE stellar catalog match"),
        ):
            with self.subTest(names=names):
                tl.Name = np.array(names)
                with self.assertRaisesRegex(ValueError, message):
                    tl._select_population_targets()

        tl.Completeness.PlanetPopulation._ppop_star_names_by_id = {0: "stara"}
        with self.assertRaisesRegex(ValueError, "preset stars disagree"):
            tl._select_population_targets()

    @staticmethod
    def make_list():
        """Build a minimal fixture without running the incomplete full constructor."""
        tl = object.__new__(LIFETargetList)
        tl.nStars = 3
        tl.Teff = np.array([5772.0, 5772.0, 4500.0]) * u.K
        tl.radius = np.array([1.0, 2.0, 0.7]) * u.Rsun
        tl.dist = np.array([10.0, 10.0, 15.0]) * u.pc
        tl.star_fluxes = {}
        return tl

    @staticmethod
    def flat_mode(lower_nm=4000.0, upper_nm=18500.0):
        """Create a flat-throughput LIFE observing mode."""
        return {
            "hex": "life-test-flat",
            "LIFE_lambda_min": lower_nm,
            "LIFE_lambda_max": upper_nm,
            "bandpass": lambda wavelength: np.ones(wavelength.size),
        }

    def test_shared_blackbody_validation_contracts(self):
        """Preserve the distinct stellar and planetary spectral interfaces."""
        stellar = LIFETargetList.blackbody_photon_flux_density
        planetary = LIFEPlanetPhysicalModel.get_thermal_spectrum
        wavelengths = np.array([4.0, 10.0]) * u.um
        args = (288 * u.K, 1 * u.earthRad, 10 * u.pc)

        star_flux = stellar(wavelengths, *args)
        planet_flux = planetary(wavelengths, *args)
        self.assertEqual(star_flux.unit, u.photon / (u.s * u.m**3))
        self.assertEqual(planet_flux.unit, u.photon / (u.s * u.m**2 * u.um))
        np.testing.assert_array_equal(
            star_flux.to_value(planet_flux.unit), planet_flux.value
        )

        empty = np.array([]) * u.um
        self.assertEqual(stellar(empty, *args).shape, (1, 0))
        with self.assertRaisesRegex(ValueError, "At least one wavelength"):
            planetary(empty, *args)

        empty_population = (np.array([]) * u.K, np.array([]) * u.m, np.array([]) * u.pc)
        self.assertEqual(stellar(wavelengths, *empty_population).shape, (0, 2))
        self.assertEqual(planetary(wavelengths, *empty_population).shape, (0, 2))

    def test_target_dependent_baseline(self):
        """Validate target-dependent nulling baseline selection."""
        tl = self.make_list()
        self.assertIsNone(tl.life_nulling_baseline_for_target(0))
        tl._life_target_baseline_config = {
            "nulling_baseline": 14.5,
            "baseline_ratio": 6.0,
            "nulling_baseline_range": (10.0, 100.0),
            "imaging_baseline_range": None,
        }
        tl.dist[:2] = 20 * u.pc
        b0 = tl.life_nulling_baseline_for_target(0).to_value(u.m)
        b1 = tl.life_nulling_baseline_for_target(1).to_value(u.m)
        b2 = tl.life_nulling_baseline_for_target(2).to_value(u.m)
        self.assertAlmostEqual(b0 / b1, 2.0)
        self.assertGreater(b2, b0)
        self.assertTrue(10 <= b0 <= 100)
        tl.dist[2] = 1000 * u.pc
        self.assertEqual(tl.life_nulling_baseline_for_target(2), 100 * u.m)
        tl.dist[0] = 0.1 * u.pc
        self.assertEqual(tl.life_nulling_baseline_for_target(0), 10 * u.m)
        tl._life_target_baseline_config["imaging_baseline_range"] = (120, 300)
        self.assertEqual(tl.life_nulling_baseline_for_target(0), 20 * u.m)
        self.assertEqual(tl.life_nulling_baseline_for_target(2), 50 * u.m)

    def test_independent_reference_context(self):
        """Use explicit mission geometry without an Observatory instance."""
        tl = self.make_list()

        tl.OpticalSystem = object.__new__(LIFEOpticalSystem)
        tl.coords = SkyCoord(
            ra=[0.0, 45.0, 90.0] * u.deg,
            dec=[0.0, 20.0, 40.0] * u.deg,
            distance=tl.dist,
            frame="icrs",
        )

        angles = np.array([0.0, 60.0, 120.0]) * u.deg

        context_provider = tl.make_life_reference_context(
            LIFEObservatory,
            nulling_baseline=20.0 * u.m,
            baseline_ratio=6.0,
            nulling_baseline_range=(10.0, 100.0),
            imaging_baseline_range=None,
            rotation_angles=angles,
            temperature=288.0 * u.K,
            position_angle=0.0 * u.deg,
            nEZ=3.0,
            local_zodi_longitude=135.0 * u.deg,
            detector_pixels_per_output=3.0,
            sky_positions=None,
            pixel_solid_angles=None,
        )

        mode = {
            "LIFE_background_method": "fourier",
            "LIFE_exozodi_method": "hankel_log",
            "LIFE_local_zodi_method": "analytic",
            "LIFE_fov_boundary": "circle",
            "LIFE_fov_taper": "none",
        }

        first = context_provider(tl, 0, None, None, mode, None)
        second = context_provider(tl, 1, None, None, mode, None)

        expected_positions = LIFEObservatory.calculate_collector_positions(
            angles,
            nulling_baseline=20.0 * u.m,
            baseline_ratio=6.0,
            nulling_baseline_range=(10.0, 100.0),
            imaging_baseline_range=None,
        )

        np.testing.assert_allclose(
            first["collector_positions"].to_value(u.m),
            expected_positions.to_value(u.m),
        )

        self.assertEqual(
            first["collector_positions"].shape,
            (3, 4, 2),
        )

        self.assertEqual(first["nEZ"], 3.0)
        self.assertEqual(first["temperature"], 288.0 * u.K)

        expected_latitude = tl.coords[1].transform_to(BarycentricMeanEcliptic()).lat

        self.assertAlmostEqual(
            second["local_zodi_latitude"].to_value(u.deg),
            expected_latitude.to_value(u.deg),
        )

        tl._life_target_baseline_config = {
            "nulling_baseline": 20.0,
            "baseline_ratio": 6.0,
            "nulling_baseline_range": (10.0, 100.0),
            "imaging_baseline_range": None,
        }
        adaptive = tl.make_life_reference_context(
            LIFEObservatory,
            nulling_baseline=20.0 * u.m,
            baseline_ratio=6.0,
            nulling_baseline_range=(10.0, 100.0),
            imaging_baseline_range=None,
            rotation_angles=angles,
            temperature=288.0 * u.K,
            position_angle=0.0 * u.deg,
            nEZ=3.0,
            local_zodi_longitude=135.0 * u.deg,
            detector_pixels_per_output=3.0,
            sky_positions=None,
            pixel_solid_angles=None,
            baseline_policy="lifesim_ms_hz",
        )
        for i in range(tl.nStars):
            expected = LIFEObservatory.calculate_collector_positions(
                angles,
                nulling_baseline=tl.life_nulling_baseline_for_target(i),
                baseline_ratio=6.0,
                nulling_baseline_range=(10.0, 100.0),
                imaging_baseline_range=None,
            )
            context = adaptive(tl, i, None, None, mode, None)
            np.testing.assert_allclose(
                context["collector_positions"].to_value(u.m), expected.to_value(u.m)
            )
        # Conventional scalar exozodi inputs must not alter
        # the explicitly configured reference dust level.
        legacy_JEZ = 100.0 * u.photon / (u.s * u.m**2 * u.arcsec**2)

        legacy_context = context_provider(tl, 0, None, legacy_JEZ, mode, None)

        self.assertEqual(legacy_context["nEZ"], first["nEZ"])

        # Grid integration must not silently use a missing grid.
        with self.assertRaisesRegex(ValueError, "Grid integration requires"):
            context_provider(tl, 0, None, None, {}, None)

    def test_reference_provider_from_mission_specs(self):
        """Connect mission specifications to the physical spectral provider."""
        tl = self.make_list()
        tl._outspec = {}
        tl.L = np.array([1.0, 4.0, 0.25])

        tl.diameter = 2.0 * (tl.radius / tl.dist).decompose().value * u.rad

        tl.StarCatalog = SimpleNamespace(
            Name=np.array(["Star A", "Star B", "Star C"]),
            coords=SkyCoord(
                ra=[0.0, 45.0, 90.0] * u.deg,
                dec=[0.0, 20.0, 40.0] * u.deg,
                distance=tl.dist,
                frame="icrs",
            ),
            _outspec={},
        )

        tl.catalog_atts = ["Name", "coords"]
        tl.required_catalog_atts = ["Name", "coords"]

        tl.ZodiacalLight = LIFEZodiacalLight(verbose=False)
        tl.PlanetPhysicalModel = LIFEPlanetPhysicalModel(verbose=False)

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

        config = {
            "rotation_angles_deg": [0, 60, 120],
            "temperature_K": 288.0,
            "position_angle_deg": 0.0,
            "nEZ": 3.0,
            "local_zodi_longitude_deg": 135.0,
            "detector_pixels_per_output": 3.0,
        }

        specs = {
            "modules": {"Observatory": "LIFEObservatory"},
            "nulling_baseline": 20.0,
            "baseline_ratio": 6.0,
            "nulling_baseline_range": [10.0, 100.0],
            "imaging_baseline_range": None,
            "life_reference_observation": config,
        }

        tl.populate_target_list(**specs)

        self.assertTrue(callable(tl.OpticalSystem.life_rate_provider))
        self.assertEqual(
            tl._outspec["life_reference_observation"],
            config,
        )

        mode = tl.OpticalSystem.observingModes[0]

        times = tl.OpticalSystem.calc_intTime(
            tl,
            np.array([0, 0]),
            None,
            None,
            np.array([15.0, 20.0]),
            100.0 * u.mas,
            mode,
        )

        self.assertEqual(times.shape, (2,))
        self.assertTrue(times.unit.is_equivalent(u.s))
        self.assertTrue(np.all(np.isfinite(times.value)))
        self.assertTrue(np.all(times.value > 0))
        self.assertGreater(times[1], times[0])

        tl.filter_mode = mode
        tl.int_dMag = np.array([20.0])
        tl.int_WA = np.array([100.0]) * u.mas
        tl.skipSaturationCalcs = True
        tl.scaleWAdMag = False
        tl.OpticalSystem.intCutoff = times[0] / 2

        # Reject completeness modules without LIFE population statistics.
        tl.Completeness = SimpleNamespace()

        with self.assertRaisesRegex(
            NotImplementedError,
            "physical population detection statistics",
        ):
            tl.calc_saturation_and_intCutoff_vals()

        tl.Completeness = object.__new__(LIFECompleteness)

        expected_completeness = np.array([0.25, 0.5, 0.75])

        with patch.object(
            tl.Completeness,
            "get_ppop_detection_statistics",
            return_value={
                "probability_at_least_one": expected_completeness,
                "expected_detections": np.array([0.5, 1.0, 1.5]),
            },
        ) as statistics:
            tl.calc_saturation_and_intCutoff_vals()

        statistics.assert_called_once()

        cutoff, target_list, indices, observing_mode = statistics.call_args.args

        self.assertEqual(cutoff, tl.OpticalSystem.intCutoff)
        self.assertIs(target_list, tl)
        self.assertIs(observing_mode, mode)

        np.testing.assert_array_equal(
            indices,
            np.arange(tl.nStars),
        )

        np.testing.assert_array_equal(
            tl.intCutoff_comp,
            expected_completeness,
        )

        np.testing.assert_array_equal(
            tl.int_dMag,
            np.full(tl.nStars, 20.0),
        )

        np.testing.assert_allclose(
            tl.int_WA.to_value(u.mas),
            np.full(tl.nStars, 100.0),
        )

        self.assertEqual(tl.int_tmin.shape, (tl.nStars,))
        self.assertEqual(tl.intCutoff_dMag.shape, (tl.nStars,))

        np.testing.assert_allclose(
            tl.int_tmin[0].to_value(u.s),
            times[1].to_value(u.s),
            rtol=1e-10,
        )

        self.assertGreater(
            tl.int_tmin[0],
            tl.OpticalSystem.intCutoff,
        )

        self.assertLess(tl.intCutoff_dMag[0], tl.int_dMag[0])

        cutoff_times = tl.OpticalSystem.calc_intTime(
            tl,
            np.arange(tl.nStars),
            None,
            None,
            tl.intCutoff_dMag,
            tl.int_WA,
            mode,
        )

        np.testing.assert_allclose(
            cutoff_times.to_value(u.s),
            np.full(
                tl.nStars,
                tl.OpticalSystem.intCutoff.to_value(u.s),
            ),
            rtol=1e-10,
        )

        self.assertTrue(np.isnan(tl.saturation_dMag).all())
        self.assertTrue(np.isnan(tl.saturation_comp).all())

        self.assertEqual(tl.intCutoff_comp.shape, (tl.nStars,))
        self.assertTrue(np.all(np.isfinite(tl.intCutoff_comp)))
        self.assertTrue(np.all(tl.intCutoff_comp >= 0))
        self.assertTrue(np.all(tl.intCutoff_comp <= 1))

        self.assertFalse(hasattr(tl, "int_comp"))

        for name in (
            "int_dMag",
            "int_WA",
            "saturation_dMag",
            "saturation_comp",
            "int_tmin",
            "intCutoff_dMag",
            "intCutoff_comp",
        ):
            self.assertIn(name, tl.catalog_atts)

        incomplete_specs = dict(specs)
        del incomplete_specs["nulling_baseline"]

        with self.assertRaisesRegex(ValueError, "explicit mission geometry"):
            tl.populate_target_list(**incomplete_specs)

    def test_catalog_attributes_do_not_require_optical_photometry(self):
        """Keep V-band fields optional and require physical LIFE inputs."""
        tl = self.make_list()
        tl.StarCatalog = SimpleNamespace(
            catalog_atts=[
                "Name",
                "L",
                "coords",
                "dist",
                "Binary_Cut",
                "Teff",
                "radius",
                "mass",
                "diameter",
                "Vmag",
                "BV",
                "MV",
                "BC",
            ]
        )
        tl.set_catalog_attributes()
        for name in ("Teff", "radius", "mass", "diameter"):
            self.assertIn(name, tl.required_catalog_atts)
        for name in ("Vmag", "BV", "MV", "BC"):
            self.assertNotIn(name, tl.required_catalog_atts)
            self.assertIn(name, tl.catalog_atts)

    def test_missing_physical_catalog_attribute_raises(self):
        """Reject a catalog missing essential LIFE physical properties."""
        tl = self.make_list()
        tl.StarCatalog = SimpleNamespace(
            catalog_atts=[
                "Name",
                "L",
                "coords",
                "dist",
                "Binary_Cut",
                "Teff",
                "radius",
                "mass",
            ]
        )
        with self.assertRaisesRegex(ValueError, "diameter"):
            tl.set_catalog_attributes()

    def test_photometry_is_not_synthesized(self):
        """Preserve missing optical magnitudes and source spectral labels."""
        tl = self.make_list()
        tl.fillPhotometry = False
        tl.fillMissingBandMags = False
        tl.Vmag = np.full(tl.nStars, np.nan)
        tl.BV = np.full(tl.nStars, np.nan)
        tl.Spec = np.array(["G2V", "M11", ""])
        tl.fillPhotometryVals()
        self.assertTrue(np.all(np.isnan(tl.Vmag)))
        self.assertTrue(np.all(np.isnan(tl.BV)))
        np.testing.assert_array_equal(tl.Spec, ["G2V", "M11", ""])

        tl.fillPhotometry = True
        with self.assertRaisesRegex(ValueError, "fillPhotometry=False"):
            tl.fillPhotometryVals()

    def test_catalog_stellar_mass_without_optical_magnitude(self):
        """Use supplied LTC4 masses without stochastic V-band inference."""
        tl = self.make_list()
        tl.mass = np.array([1.0, 0.3, 1.4]) * u.Msun
        tl.catalog_atts = ["mass"]
        tl.stellar_mass()
        np.testing.assert_allclose(tl.MsEst.to_value(u.Msun), [1.0, 0.3, 1.4])
        np.testing.assert_allclose(tl.MsTrue.to_value(u.Msun), [1.0, 0.3, 1.4])
        self.assertIn("MsEst", tl.catalog_atts)
        self.assertIn("MsTrue", tl.catalog_atts)

    def test_monochromatic_flux_matches_astropy_blackbody(self):
        """Reference calculation via an independent Astropy BlackBody model."""
        wavelengths = np.array([4.0, 10.0, 18.5, 20.0]) * u.um
        actual = LIFETargetList.blackbody_photon_flux_density(
            wavelengths,
            np.array([5772.0]) * u.K,
            np.array([1.0]) * u.Rsun,
            np.array([10.0]) * u.pc,
        )[0]

        bb = BlackBody(temperature=5772.0 * u.K)
        # BlackBody returns energy per area, frequency, time and steradian.
        energy_at_earth = (
            bb(wavelengths) * np.pi * u.sr * (1 * u.Rsun / (10 * u.pc)) ** 2
        ).to(u.W / (u.m**2 * u.um), equivalencies=u.spectral_density(wavelengths))
        expected = (energy_at_earth * wavelengths / (h * c) * u.photon).to(
            u.photon / (u.s * u.m**2 * u.um)
        )

        np.testing.assert_allclose(
            actual.to_value(expected.unit), expected.value, rtol=1e-10
        )

    def test_flux_scales_with_radius_squared(self):
        """Verify stellar photon flux scales with radius squared."""
        tl = self.make_list()
        flux = tl.starFlux(np.array([0, 1, 2]), self.flat_mode())
        self.assertTrue(flux.unit.is_equivalent(u.photon / (u.s * u.m**2)))
        self.assertTrue(np.all(np.isfinite(flux.value)))
        self.assertTrue(np.all(flux.value > 0))
        self.assertAlmostEqual((flux[1] / flux[0]).value, 4.0, places=10)

    def test_20um_extension_is_finite(self):
        """Verify finite flux when extending the bandpass to 20 um."""
        tl = self.make_list()
        flux_185 = tl.starFlux([0], self.flat_mode())
        flux_200 = tl.starFlux(
            [0], {**self.flat_mode(4000, 20000), "hex": "life-test-flat-20"}
        )
        self.assertTrue(np.isfinite(flux_200[0].value))
        self.assertGreater(flux_200[0].value, flux_185[0].value)

    def test_cache_and_indexing(self):
        """Verify flux caching and arbitrary target indexing."""
        tl = self.make_list()
        mode = self.flat_mode()
        flux = tl.starFlux([2, 0, 2], mode)
        self.assertEqual(flux.shape, (3,))
        self.assertEqual(len(tl.star_fluxes), 1)
        self.assertAlmostEqual(flux[0].value, flux[2].value)
        np.testing.assert_array_equal(flux.value, tl.starFlux([2, 0, 2], mode).value)

    def test_invalid_parameters_raise(self):
        """Reject invalid stellar parameters and wavelength ranges."""
        with self.assertRaises(ValueError):
            LIFETargetList.blackbody_photon_flux_density(
                [10] * u.um, [0] * u.K, [1] * u.Rsun, [10] * u.pc
            )
        tl = self.make_list()
        with self.assertRaises(ValueError):
            tl.starFlux([0], self.flat_mode(20000, 18000))
        with self.assertRaises(IndexError):
            tl.starFlux([tl.nStars], self.flat_mode())

    def test_thermal_exozodi_reference_initialization(self):
        """Initialize physical thermal references without optical photometry."""
        tl = self.make_list()
        tl.L = np.array([1.0, 4.0, 0.25])
        tl.JEZ0 = {}

        tl.ZodiacalLight = LIFEZodiacalLight(verbose=False)
        tl.OpticalSystem = LIFEOpticalSystem.__new__(LIFEOpticalSystem)

        modes = [
            {
                "hex": "life-full",
                "lam": 11.25 * u.um,
                "deltaLam": 14.5 * u.um,
                "inst": {
                    "name": "spectro",
                    "Rs": 100 / 3,
                },
            },
            {
                "hex": "life-narrow",
                "lam": 10.0 * u.um,
                "deltaLam": 4.0 * u.um,
                "inst": {
                    "name": "spectro",
                    "Rs": 100 / 3,
                },
            },
        ]

        tl.OpticalSystem.observingModes = modes

        with patch.object(
            tl.ZodiacalLight,
            "calc_JEZ0",
            side_effect=AssertionError("Legacy optical exozodi called."),
        ):
            tl.calc_all_JEZ0()

        self.assertEqual(set(tl.JEZ0), {"life-full", "life-narrow"})

        np.testing.assert_array_equal(
            tl.system_fbeta,
            np.ones(tl.nStars),
        )

        unit = u.photon / (u.s * u.m**2 * u.arcsec**2)

        for mode in modes:
            with self.subTest(mode=mode["hex"]):
                actual = tl.JEZ0[mode["hex"]]

                self.assertEqual(actual.shape, (tl.nStars,))
                self.assertTrue(actual.unit.is_equivalent(unit))
                self.assertTrue(np.all(np.isfinite(actual.value)))
                self.assertTrue(np.all(actual.value > 0))

                wavelengths, widths = tl.OpticalSystem.get_spectral_bins_from_mode(mode)

                for sInd in range(tl.nStars):
                    expected = tl.ZodiacalLight.get_exozodi_reference_intensity(
                        wavelengths=wavelengths,
                        bin_widths=widths,
                        star_distance=tl.dist[sInd],
                        star_luminosity=tl.L[sInd],
                    )

                    np.testing.assert_allclose(
                        actual[sInd].to_value(unit),
                        expected.to_value(unit),
                        rtol=1e-12,
                        atol=0,
                    )

        self.assertTrue(np.all(tl.JEZ0["life-full"] > tl.JEZ0["life-narrow"]))

    def test_reference_detection_limits_require_context(self):
        """Reject detection calculations without physical reference conditions."""
        tl = self.make_list()
        tl.OpticalSystem = object.__new__(LIFEOpticalSystem)

        with self.assertRaisesRegex(
            ValueError,
            "life_reference_observation",
        ):
            tl.calc_saturation_and_intCutoff_vals()

    def test_reference_detection_limits_require_explicit_inputs(self):
        """Reject missing or nonscalar reference sensitivity inputs."""
        for specs, message in (
            ({"int_WA": 0.1}, "explicit int_dMag"),
            ({"int_dMag": 20.0}, "explicit int_WA"),
            (
                {"int_dMag": [15.0, 20.0], "int_WA": 0.1},
                "int_dMag must be a scalar",
            ),
            (
                {"int_dMag": 20.0, "int_WA": [0.1, 0.2]},
                "int_WA must be a scalar",
            ),
        ):
            with self.subTest(specs=specs):
                with self.assertRaisesRegex(ValueError, message):
                    LIFETargetList(
                        life_reference_observation={},
                        **specs,
                    )

    def test_reference_detection_limits_reject_legacy_options(self):
        """Reject unsupported saturation and reflected-light scaling."""
        tl = self.make_list()
        tl.OpticalSystem = object.__new__(LIFEOpticalSystem)
        tl.life_reference_context = lambda *args: {}
        tl.OpticalSystem.life_rate_provider = lambda *args: None

        tl.skipSaturationCalcs = False
        tl.scaleWAdMag = False

        with self.assertRaisesRegex(
            NotImplementedError,
            "skipSaturationCalcs=True",
        ):
            tl.calc_saturation_and_intCutoff_vals()

        tl.skipSaturationCalcs = True
        tl.scaleWAdMag = True

        with self.assertRaisesRegex(
            NotImplementedError,
            "scaleWAdMag",
        ):
            tl.calc_saturation_and_intCutoff_vals()

    @unittest.skipUnless(
        os.environ.get("LIFE_LTC4_INTEGRATION") == "1",
        "Set LIFE_LTC4_INTEGRATION=1 for cached LTC4 integration check",
    )
    def test_ltc4_physical_catalog_filter(self):
        """Verify physical filtering does not require reconstructed V-band data."""

        class StopAfterPhysicalFilter(Exception):
            """Stop construction once the physical-property filter completes."""

        class CheckpointLIFETargetList(LIFETargetList):
            """Inspect TargetList immediately after the physical-quantity filter."""

            def nan_filter(self):
                """Record expected physically valid rows before filtering."""
                before = self.nStars
                valid = (
                    (self.Name != "")
                    & np.isfinite(self.L)
                    & np.isfinite(self.dist.to_value(u.pc))
                    & np.isfinite(self.Teff.to_value(u.K))
                    & np.isfinite(self.radius.to_value(u.Rsun))
                    & np.isfinite(self.mass.to_value(u.Msun))
                    & np.isfinite(self.diameter.to_value(u.mas))
                )
                expected_names = self.Name[valid].copy()
                super().nan_filter()
                raise StopAfterPhysicalFilter(
                    before,
                    expected_names,
                    self.Name.copy(),
                    np.isnan(self.Vmag).all(),
                    np.isnan(self.BV).all(),
                )

        root = Path(__file__).resolve().parents[2]
        template = (
            root / "tests" / "TestSupport" / "test-scripts" / "template_minimal.json"
        )
        specs = json.loads(template.read_text(encoding="utf-8"))
        specs["modules"]["StarCatalog"] = "LIFEStarCatalog"
        specs["modules"]["TargetList"] = "LIFETargetList"
        specs.update(
            fillPhotometry=False,
            fillMissingBandMags=False,
            filterBinaries=False,
            verbose=False,
            optional_filters={
                "binary_filter": {"enabled": False},
                "outside_IWA_filter": {"enabled": False},
                "completeness_filter": {"enabled": False},
            },
        )
        with self.assertRaises(StopAfterPhysicalFilter) as captured:
            CheckpointLIFETargetList(**specs)
        before, expected_names, actual_names, missing_v, missing_bv = (
            captured.exception.args
        )
        self.assertEqual(before, 3932)
        np.testing.assert_array_equal(actual_names, expected_names)
        self.assertTrue(missing_v)
        self.assertTrue(missing_bv)

    def test_life_disables_legacy_filters_by_default(self):
        """Disable inherited IWA and completeness filters, preserving others."""
        with patch.object(TargetList, "__init__", return_value=None) as parent:
            LIFETargetList(
                optional_filters={
                    "distance_filter": {
                        "enabled": True,
                        "params": {"max_distance": 20},
                    }
                }
            )

        filters = parent.call_args.kwargs["optional_filters"]

        self.assertFalse(filters["outside_IWA_filter"]["enabled"])
        self.assertFalse(filters["completeness_filter"]["enabled"])
        self.assertTrue(filters["distance_filter"]["enabled"])
        self.assertEqual(filters["distance_filter"]["params"]["max_distance"], 20)

    def test_life_rejects_legacy_detection_filters(self):
        """Reject the unsupported reflected-light outside-IWA filter."""
        with self.assertRaisesRegex(
            NotImplementedError,
            "outside_IWA_filter",
        ):
            LIFETargetList(
                optional_filters={
                    "outside_IWA_filter": {"enabled": True},
                }
            )

    def test_redundant_binary_filter_configuration(self):
        """Preserve binary filtering without redundant configuration."""
        for enabled in (True, False):
            with self.subTest(enabled=enabled):
                filters = {
                    "binary_filter": {"enabled": enabled},
                }

                with patch.object(
                    TargetList,
                    "__init__",
                    return_value=None,
                ) as parent:
                    LIFETargetList(
                        filterBinaries=enabled,
                        optional_filters=filters,
                    )

                forwarded = parent.call_args.kwargs

                self.assertEqual(
                    forwarded["filterBinaries"],
                    enabled,
                )

                self.assertNotIn(
                    "binary_filter",
                    forwarded["optional_filters"],
                )

                self.assertEqual(
                    filters,
                    {"binary_filter": {"enabled": enabled}},
                )

        # Preserve explicit configurations that differ from filterBinaries.
        with patch.object(
            TargetList,
            "__init__",
            return_value=None,
        ) as parent:
            LIFETargetList(
                filterBinaries=False,
                optional_filters={
                    "binary_filter": {"enabled": True},
                },
            )

        self.assertEqual(
            parent.call_args.kwargs["optional_filters"]["binary_filter"],
            {"enabled": True},
        )

    def test_life_allows_completeness_filter(self):
        """Permit explicit population-based completeness filtering."""
        with patch.object(TargetList, "__init__", return_value=None) as parent:
            LIFETargetList(
                optional_filters={
                    "completeness_filter": {"enabled": True},
                }
            )

        filters = parent.call_args.kwargs["optional_filters"]

        self.assertTrue(filters["completeness_filter"]["enabled"])
        self.assertFalse(filters["outside_IWA_filter"]["enabled"])

    def test_catalog_only_rejects_completeness_filter(self):
        """Require physical detection calculations for completeness filtering."""
        with self.assertRaisesRegex(
            ValueError,
            "catalog_only does not support active filters",
        ):
            LIFETargetList(
                catalog_only=True,
                filterBinaries=False,
                optional_filters={
                    "completeness_filter": {"enabled": True},
                },
            )

    @unittest.skipUnless(
        (
            Path(__file__).resolve().parents[2]
            / "EXOSIMS"
            / "Completeness"
            / "LIFECompleteness.py"
        ).is_file(),
        "Requires LIFECompleteness.py from feature/life-completeness",
    )
    @unittest.skipUnless(
        os.environ.get("LIFE_LTC4_INTEGRATION") == "1",
        "Set LIFE_LTC4_INTEGRATION=1 for cached LTC4 integration check",
    )
    def test_ltc4_reaches_exozodi_initialization(self):
        """Test real LIFE modules up to the first unsupported interface."""

        class ReachedExozodi(Exception):
            """Expected checkpoint before exozodi initialization."""

        class CheckpointTargetList(LIFETargetList):
            """Inspect the physically initialized LIFE TargetList."""

            def calc_all_JEZ0(self):
                """Stop before inherited optical exozodi calculations."""

                mode = self.filter_mode

                flux = self.starFlux(
                    np.arange(self.nStars),
                    mode,
                )

                raise ReachedExozodi(
                    self.nStars,
                    self.MsTrue.copy(),
                    flux.copy(),
                    type(self.OpticalSystem).__name__,
                    type(self.Completeness).__name__,
                    mode["lam"].to(u.um),
                )

        root = Path(__file__).resolve().parents[2]

        template = (
            root / "tests" / "TestSupport" / "test-scripts" / "template_minimal.json"
        )

        specs = json.loads(template.read_text(encoding="utf-8"))

        # Use the actual LIFE modules.
        specs["modules"]["StarCatalog"] = "LIFEStarCatalog"
        specs["modules"]["TargetList"] = "LIFETargetList"
        specs["modules"]["OpticalSystem"] = "LIFEOpticalSystem"
        specs["modules"]["Completeness"] = "LIFECompleteness"

        # Configure a LIFE mid-infrared spectrometer.
        specs["scienceInstruments"][0]["name"] = "LIFE-spectrometer"
        specs["scienceInstruments"][0]["Rs"] = 33.3

        specs["starlightSuppressionSystems"][0]["name"] = "nuller"

        specs["observingModes"] = [
            {
                "instName": "LIFE-spectrometer",
                "systName": "nuller",
                "LIFE_lambda_min": 4000,
                "LIFE_lambda_max": 18500,
                "bandpass_model": "box",
                "detectionMode": True,
                "SNR": 5,
            }
        ]

        specs.update(
            fillPhotometry=False,
            fillMissingBandMags=False,
            filterBinaries=False,
            verbose=False,
            optional_filters={
                "outside_IWA_filter": {"enabled": False},
                "completeness_filter": {"enabled": False},
            },
        )

        with self.assertRaises(ReachedExozodi) as captured:
            CheckpointTargetList(**specs)

        (
            n_stars,
            masses,
            fluxes,
            optical_name,
            completeness_name,
            central_wavelength,
        ) = captured.exception.args

        # Verify the actual LIFE implementations were loaded.
        self.assertEqual(optical_name, "LIFEOpticalSystem")
        self.assertEqual(completeness_name, "LIFECompleteness")

        # Verify stellar properties survived initialization.
        self.assertGreater(n_stars, 0)
        self.assertEqual(len(masses), n_stars)
        self.assertEqual(len(fluxes), n_stars)

        self.assertTrue(np.all(np.isfinite(masses.value)))
        self.assertTrue(np.all(np.isfinite(fluxes.value)))
        self.assertTrue(np.all(fluxes.value > 0))

        # Central wavelength: (4 + 18.5) / 2 = 11.25 um.
        self.assertAlmostEqual(
            central_wavelength.to_value(u.um),
            11.25,
        )

    def test_full_life_target_list_initialization(self):
        """Initialize a complete physical LIFE TargetList with separate populations."""
        specs = make_full_life_mission_specs(self)

        planning_path = Path(specs["completeness_specs"]["ppop_catalog"])
        mission_path = Path(specs["ppop_catalog"])

        # Execute the complete inherited EXOSIMS constructor.
        tl = LIFETargetList(**deepcopy(specs))

        self.assertEqual(tl.nStars, 2)
        self.assertEqual(tl._outspec["nStars"], 2)

        np.testing.assert_array_equal(
            tl.Name,
            ["STAR_B", "STAR_A"],
        )

        self.assertIsInstance(tl.OpticalSystem, LIFEOpticalSystem)
        self.assertIsInstance(tl.Completeness, LIFECompleteness)

        comp = tl.Completeness
        mode = tl.filter_mode

        # The planning and mission populations must remain independent.
        self.assertIsNot(
            comp.PlanetPopulation,
            tl.PlanetPopulation,
        )

        self.assertIsNot(
            comp.PlanetPhysicalModel,
            tl.PlanetPhysicalModel,
        )

        self.assertEqual(
            comp.PlanetPopulation.ppop_catalog,
            str(planning_path.resolve()),
        )

        self.assertEqual(
            tl.PlanetPopulation.ppop_catalog,
            str(mission_path.resolve()),
        )

        self.assertEqual(
            comp.PlanetPopulation.ppop_total_universes,
            3,
        )

        self.assertEqual(
            tl.PlanetPopulation.ppop_total_universes,
            1,
        )

        self.assertEqual(
            len(tl.PlanetPopulation.get_ppop_systems(1)[0]["Rp"]),
            1,
        )

        # All detection-related attributes must exist after initialization.
        for name in (
            "int_dMag",
            "int_WA",
            "int_tmin",
            "intCutoff_dMag",
            "intCutoff_comp",
            "int_comp",
            "saturation_dMag",
            "saturation_comp",
        ):
            with self.subTest(attribute=name):
                self.assertIn(name, tl.catalog_atts)
                self.assertEqual(
                    getattr(tl, name).shape,
                    (tl.nStars,),
                )

        self.assertTrue(np.all(np.isfinite(tl.int_tmin.value)))
        self.assertTrue(np.all(tl.int_tmin.value > 0))
        self.assertTrue(np.all(np.isfinite(tl.intCutoff_dMag)))

        self.assertTrue(np.all(np.isnan(tl.saturation_dMag)))
        self.assertTrue(np.all(np.isnan(tl.saturation_comp)))

        # No optical photometry should have been fabricated.
        self.assertTrue(np.all(np.isnan(tl.Vmag)))
        self.assertTrue(np.all(np.isnan(tl.BV)))

        # STAR_B is empty in the planning population, even though the
        # independent mission population contains a planet around it.
        self.assertEqual(tl.int_comp[0], 0.0)
        self.assertEqual(tl.intCutoff_comp[0], 0.0)

        self.assertAlmostEqual(
            tl.intCutoff_comp[1],
            2 / 3,
        )

        # Independently evaluate each target's completeness directly from
        # its physical detection-time matrix.
        for sInd in range(tl.nStars):
            times = comp.get_ppop_detection_times(
                tl,
                sInd,
                mode,
            )

            nominal = comp.detection_statistics(
                times,
                tl.int_tmin[sInd],
            )

            cutoff = comp.detection_statistics(
                times,
                tl.OpticalSystem.intCutoff,
            )

            self.assertAlmostEqual(
                tl.int_comp[sInd],
                nominal["probability_at_least_one"],
            )

            self.assertAlmostEqual(
                tl.intCutoff_comp[sInd],
                cutoff["probability_at_least_one"],
            )

        # Verify that both initialization calculations reused the same
        # detection-time matrix per target.
        self.assertEqual(
            len(comp._ppop_detection_cache),
            2,
        )

        self.assertEqual(
            comp.updates.shape[0],
            tl.nStars,
        )

        # Verify that system orbital angles participate in target filtering.
        self.assertIn("systemInclination", tl.catalog_atts)
        self.assertIn("systemOmega", tl.catalog_atts)

        self.assertEqual(tl.systemInclination.shape, (2,))
        self.assertEqual(tl.systemOmega.shape, (2,))

        # Distinct synthetic values make incorrect indexing observable.
        tl.systemInclination = np.array([10.0, 30.0]) * u.deg
        tl.systemOmega = np.array([17.0, 83.0]) * u.deg

        expected_nominal = tl.int_comp[1]
        expected_cutoff = tl.intCutoff_comp[1]

        tl.completeness_filter()

        self.assertEqual(tl.nStars, 1)

        np.testing.assert_array_equal(
            tl.systemInclination.to_value(u.deg),
            [30.0],
        )

        np.testing.assert_array_equal(
            tl.systemOmega.to_value(u.deg),
            [83.0],
        )

        np.testing.assert_array_equal(
            tl.Name,
            ["STAR_A"],
        )

        np.testing.assert_allclose(
            tl.int_comp,
            [expected_nominal],
        )

        np.testing.assert_allclose(
            tl.intCutoff_comp,
            [expected_cutoff],
        )

        self.assertEqual(comp.updates.shape[0], 1)

        self.assertEqual(
            tl.star_fluxes[mode["hex"]].shape,
            (1,),
        )

        self.assertEqual(
            tl.JEZ0[mode["hex"]].shape,
            (1,),
        )

        # Filtering changes TargetList indices but not P-Pop identity.
        statistics = comp.get_ppop_detection_statistics(
            tl.OpticalSystem.intCutoff,
            tl,
            [0],
            mode,
        )

        np.testing.assert_allclose(
            statistics["probability_at_least_one"],
            [expected_cutoff],
        )

        self.assertEqual(
            len(comp._ppop_detection_cache),
            2,
        )

        # Repeat full initialization with completeness filtering enabled.
        filtered_specs = deepcopy(specs)

        filtered_specs["optional_filters"] = {
            "completeness_filter": {"enabled": True},
        }

        filtered = LIFETargetList(**filtered_specs)

        self.assertEqual(filtered.nStars, 1)
        self.assertEqual(filtered._outspec["nStars"], 1)

        np.testing.assert_array_equal(
            filtered.Name,
            ["STAR_A"],
        )

        np.testing.assert_allclose(
            filtered.int_comp,
            [expected_nominal],
        )

        np.testing.assert_allclose(
            filtered.intCutoff_comp,
            [expected_cutoff],
        )

        self.assertEqual(filtered.systemInclination.shape, (1,))
        self.assertEqual(filtered.systemOmega.shape, (1,))

        self.assertEqual(
            filtered.Completeness.updates.shape[0],
            1,
        )

        self.assertTrue(filtered.optional_filters["completeness_filter"]["enabled"])

    @unittest.skipUnless(
        os.environ.get("LIFE_LTC4_INTEGRATION") == "1",
        "Requires cached LTC4 catalog",
    )
    def test_catalog_only_initialization(self):
        """Initialize physical stellar data without observation-dependent calculations."""
        root = Path(__file__).resolve().parents[2]
        template = (
            root / "tests" / "TestSupport" / "test-scripts" / "template_minimal.json"
        )
        specs = json.loads(template.read_text(encoding="utf-8"))

        specs["modules"]["StarCatalog"] = "LIFEStarCatalog"
        specs["modules"]["TargetList"] = "LIFETargetList"

        specs.update(
            catalog_only=True,
            fillPhotometry=False,
            fillMissingBandMags=False,
            filterBinaries=False,
            verbose=False,
            optional_filters={
                "binary_filter": {"enabled": False},
            },
        )

        tl = LIFETargetList(**specs)

        self.assertGreater(tl.nStars, 0)
        self.assertEqual(len(tl.Teff), tl.nStars)
        self.assertEqual(len(tl.MsTrue), tl.nStars)
        self.assertFalse(hasattr(tl, "int_comp"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
