"""Tests for original P-Pop universe import."""

import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import json
import pandas as pd

import astropy.constants as const
import astropy.units as u
import numpy as np

from EXOSIMS.Prototypes.SimulatedUniverse import SimulatedUniverse
from EXOSIMS.SimulatedUniverse.LIFESimulatedUniverse import (
    LIFESimulatedUniverse,
)
from types import SimpleNamespace
from copy import deepcopy
from EXOSIMS.Completeness.LIFECompleteness import LIFECompleteness
from EXOSIMS.OpticalSystem.LIFEOpticalSystem import LIFEOpticalSystem
from EXOSIMS.PlanetPhysicalModel.LIFEPlanetPhysicalModel import LIFEPlanetPhysicalModel
from EXOSIMS.TargetList.LIFETargetList import LIFETargetList
from tests.TestSupport.LIFE import make_full_life_mission_specs


class TestLIFESimulatedUniverse(unittest.TestCase):
    """Verify preservation of P-Pop planetary-system properties."""

    def setUp(self):
        """Construct a minimal two-header P-Pop catalog."""
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "population.txt"

        self.columns = (
            "Nuniverse Nstar name Rp Mp Porb ap ep ip Omegap "
            "omegap thetap rp AngSep Abond AgeomVIS AgeomMIR Tp Ds z"
        ).split()

        self.planets = [
            dict(
                Nuniverse=0,
                Nstar=5,
                name="HIP12345",
                Rp=1,
                Mp=1,
                Porb=365,
                ap=1,
                ep=0,
                ip=0,
                Omegap=0,
                omegap=0,
                thetap=0,
                rp=1,
                AngSep=0.1,
                Abond=0.3,
                AgeomVIS=0.2,
                AgeomMIR=0.05,
                Tp=288,
                Ds=10,
                z=3,
            ),
            dict(
                Nuniverse=1,
                Nstar=5,
                name="HIP12345",
                Rp=2,
                Mp=5,
                Porb=365,
                ap=1,
                ep=0,
                ip=0,
                Omegap=np.pi / 2,
                omegap=0,
                thetap=0,
                rp=1,
                AngSep=0.1,
                Abond=0.4,
                AgeomVIS=0.3,
                AgeomMIR=0.05,
                Tp=250,
                Ds=10,
                z=3,
            ),
        ]
        self.write_catalog(self.planets)

    def write_catalog(self, rows):
        """Write P-Pop's original two-line header structure."""
        with self.path.open("w", encoding="utf-8") as stream:
            stream.write("Original P-Pop header\n")
            stream.write("\t".join(self.columns) + "\n")
            for row in rows:
                stream.write(
                    "\t".join(str(row[column]) for column in self.columns) + "\n"
                )

    def test_inheritance(self):
        """Use the EXOSIMS SimulatedUniverse module interface."""
        self.assertTrue(issubclass(LIFESimulatedUniverse, SimulatedUniverse))
        self.assertEqual(LIFESimulatedUniverse._modtype, "SimulatedUniverse")

    def test_preserves_planet_properties(self):
        """Read original radius, mass, orbit, albedo and temperature."""
        data = LIFESimulatedUniverse.load_ppop_universe(self.path, 0)

        self.assertEqual(data["universe_id"], 0)
        self.assertEqual(data["Nstar"][0], 5)
        self.assertEqual(data["name"][0], "HIP12345")
        self.assertAlmostEqual(data["Rp"][0].to_value(u.earthRad), 1)
        self.assertAlmostEqual(data["Mp"][0].to_value(u.earthMass), 1)
        self.assertAlmostEqual(data["Tp"][0].to_value(u.K), 288)
        self.assertAlmostEqual(data["Abond"][0], 0.3)
        self.assertAlmostEqual(data["nEZ"][0], 3)

    def test_projected_position(self):
        """Reconstruct the orbital sky-plane coordinates."""
        first = LIFESimulatedUniverse.load_ppop_universe(self.path, 0)
        second = LIFESimulatedUniverse.load_ppop_universe(self.path, 1)

        np.testing.assert_allclose(
            first["planet_sky_positions"].to_value(u.arcsec),
            [[0.1, 0.0]],
            atol=1e-6,
        )
        np.testing.assert_allclose(
            second["planet_sky_positions"].to_value(u.arcsec),
            [[0.0, 0.1]],
            atol=1e-6,
        )

    def test_separate_universes(self):
        """Do not mix planets belonging to different universes."""
        first = LIFESimulatedUniverse.load_ppop_universe(self.path, 0)
        second = LIFESimulatedUniverse.load_ppop_universe(self.path, 1)

        self.assertEqual(len(first["Rp"]), 1)
        self.assertEqual(len(second["Rp"]), 1)
        self.assertNotEqual(first["Tp"][0], second["Tp"][0])

    def test_explicit_empty_universe(self):
        """Preserve universes containing zero planets."""
        data = LIFESimulatedUniverse.load_ppop_universe(self.path, 2, total_universes=3)
        self.assertEqual(len(data["Rp"]), 0)
        self.assertEqual(data["planet_sky_positions"].shape, (0, 2))

        with self.assertRaises(ValueError):
            LIFESimulatedUniverse.load_ppop_universe(self.path, 2)

    def test_missing_required_column(self):
        """Reject catalogs without essential orbital information."""
        self.columns.remove("Omegap")
        self.write_catalog(self.planets)

        with self.assertRaisesRegex(ValueError, "Missing P-Pop columns"):
            LIFESimulatedUniverse.load_ppop_universe(self.path, 0)

    def test_invalid_orbit(self):
        """Reject nonphysical P-Pop orbital parameters."""
        invalid = [dict(self.planets[0], ep=1.2)]
        self.write_catalog(invalid)

        with self.assertRaisesRegex(ValueError, "Nonphysical"):
            LIFESimulatedUniverse.load_ppop_universe(self.path, 0)

    def test_prototype_random_generation_blocked(self):
        """Require P-Pop inputs instead of generating random EXOSIMS planets."""
        universe = object.__new__(LIFESimulatedUniverse)

        with self.assertRaisesRegex(
            ValueError, "ppop_catalog and ppop_universe_id are required"
        ):
            universe.gen_physical_properties()

    def make_initialized_universe(
        self,
        universe_id=0,
        names=("HIP12345",),
        distances=(10.0,),
        masses=(1.0,),
        catalog_names=None,
        catalog_distances=None,
    ):
        """Build a LIFE orbital state with a lightweight physical TargetList."""
        universe = object.__new__(LIFESimulatedUniverse)

        universe.TargetList = SimpleNamespace(
            Name=np.asarray(names),
            dist=np.asarray(distances) * u.pc,
            MsTrue=np.asarray(masses) * u.Msun,
        )

        if catalog_names is not None:
            universe.TargetList.StarCatalog = SimpleNamespace(
                Name=np.asarray(catalog_names),
                dist=np.asarray(catalog_distances) * u.pc,
            )

        universe.Min = None
        universe.commonSystemPlane = False
        universe.fixedPlanPerStar = None
        universe.fixed_nEZ_val = None
        universe._outspec = {}
        universe.planet_atts = []

        universe.gen_physical_properties(
            ppop_catalog=self.path,
            ppop_universe_id=universe_id,
            ppop_total_universes=3,
        )
        universe.init_systems()

        return universe

    def test_exosims_planet_attributes(self):
        """Populate EXOSIMS properties using original P-Pop values."""
        su = self.make_initialized_universe()

        self.assertEqual(su.nPlans, 1)
        np.testing.assert_array_equal(su.plan2star, [0])
        np.testing.assert_array_equal(su.sInds, [0])

        self.assertAlmostEqual(su.Rp[0].to_value(u.earthRad), 1.0)
        self.assertAlmostEqual(su.Mp[0].to_value(u.earthMass), 1.0)
        self.assertAlmostEqual(su.a[0].to_value(u.AU), 1.0)
        self.assertAlmostEqual(su.Tp[0].to_value(u.K), 288.0)
        self.assertAlmostEqual(su.Abond[0], 0.3)
        self.assertAlmostEqual(su.nEZ[0], 3.0)
        self.assertAlmostEqual(su.M0[0].to_value(u.rad), 0.0)

        self.assertEqual(su.r.shape, (1, 3))
        self.assertEqual(su.v.shape, (1, 3))
        self.assertTrue(np.isnan(su.dMag).all())

        np.testing.assert_allclose(
            su.r[0].to_value(u.AU),
            [1.0, 0.0, 0.0],
            atol=1e-10,
        )

    def test_rewind_to_ppop_snapshot(self):
        """Restore the original P-Pop orbit after propagation."""
        for universe_id in (0, 1):
            with self.subTest(universe_id=universe_id):
                su = self.make_initialized_universe(
                    universe_id=universe_id,
                )

                initial_r = su.r.copy()
                initial_v = su.v.copy()
                initial_nu = su.nu.copy()
                source_nu = su.ppop_nu.copy()

                su.propag_system(0, 10 * u.day)

                self.assertFalse(np.allclose(su.r.value, initial_r.value))

                np.testing.assert_array_equal(
                    su.ppop_nu,
                    source_nu,
                )

                su.init_systems()

                np.testing.assert_array_equal(su.r, initial_r)
                np.testing.assert_array_equal(su.v, initial_v)
                np.testing.assert_array_equal(su.nu, initial_nu)

    def test_exosims_projected_position(self):
        """Preserve P-Pop orbital orientation and projected position."""
        su = self.make_initialized_universe(universe_id=1)

        np.testing.assert_allclose(
            su.planet_sky_positions.to_value(u.arcsec),
            [[0.0, 0.1]],
            atol=1e-6,
        )
        self.assertAlmostEqual(su.WA[0].to_value(u.arcsec), 0.1, places=5)

    def test_targetlist_mapping_uses_names(self):
        """Map stars by identifiers rather than original P-Pop indices."""
        su = self.make_initialized_universe(
            names=("OTHER", "HIP 12345"),
            distances=(30.0, 10.0),
            masses=(0.9, 1.0),
        )

        np.testing.assert_array_equal(su.plan2star, [1])
        np.testing.assert_array_equal(su.ppop_nstar, [5])

    def test_empty_exosims_universe(self):
        """Do not invent planets when one P-Pop universe is empty."""
        su = self.make_initialized_universe(universe_id=2)

        self.assertEqual(su.nPlans, 0)
        self.assertEqual(su.plan2star.size, 0)
        self.assertEqual(su.r.shape, (0, 3))
        self.assertEqual(su.v.shape, (0, 3))
        self.assertEqual(su.planet_sky_positions.shape, (0, 2))

        su.propag_system(0, 10 * u.day)
        self.assertEqual(su.nPlans, 0)

    def test_unmatched_star_is_rejected(self):
        """Reject missing target stars rather than silently dropping planets."""
        with self.assertRaisesRegex(ValueError, "absent from TargetList"):
            self.make_initialized_universe(names=("OTHER",))

    def test_filtered_host_planets_are_excluded(self):
        """Retain only planets around selected and verified target stars."""
        self.write_catalog(
            [
                self.planets[0],
                dict(
                    self.planets[0],
                    Nstar=8,
                    name="OTHER",
                    Rp=3.0,
                    Mp=8.0,
                    Tp=250.0,
                    z=7.0,
                ),
                dict(
                    self.planets[0],
                    Rp=2.0,
                    Mp=5.0,
                    Tp=300.0,
                ),
            ]
        )

        su = self.make_initialized_universe(
            names=("HIP 12345",),
            catalog_names=("OTHER", "HIP12345"),
            catalog_distances=(10.0, 10.0),
        )

        self.assertEqual(su.nPlans, 2)

        np.testing.assert_array_equal(su.plan2star, [0, 0])
        np.testing.assert_array_equal(su.sInds, [0])
        np.testing.assert_array_equal(su.ppop_nstar, [5, 5])

        np.testing.assert_allclose(
            su.Rp.to_value(u.earthRad),
            [1.0, 2.0],
        )

        np.testing.assert_allclose(
            su.Mp.to_value(u.earthMass),
            [1.0, 5.0],
        )

        np.testing.assert_allclose(
            su.Tp.to_value(u.K),
            [288.0, 300.0],
        )

        np.testing.assert_allclose(
            su.nEZ,
            [3.0, 3.0],
        )

        self.assertEqual(su.r.shape, (2, 3))
        self.assertEqual(su.v.shape, (2, 3))
        self.assertEqual(su.planet_sky_positions.shape, (2, 2))

        for name in su.planet_atts:
            with self.subTest(attribute=name):
                self.assertEqual(
                    getattr(su, name).shape[0],
                    su.nPlans,
                )

    def test_all_planets_removed_by_target_filtering(self):
        """Preserve an empty realization after excluding verified hosts."""
        su = self.make_initialized_universe(
            names=("OTHER",),
            catalog_names=("OTHER", "HIP12345"),
            catalog_distances=(10.0, 10.0),
        )

        self.assertEqual(su.nPlans, 0)
        self.assertEqual(su.plan2star.shape, (0,))
        self.assertEqual(su.sInds.shape, (0,))
        self.assertEqual(su.Rp.shape, (0,))
        self.assertEqual(su.Tp.shape, (0,))
        self.assertEqual(su.r.shape, (0, 3))
        self.assertEqual(su.v.shape, (0, 3))
        self.assertEqual(su.planet_sky_positions.shape, (0, 2))

        su.propag_system(0, 10 * u.day)

        self.assertEqual(su.nPlans, 0)

    def test_unknown_original_host_is_rejected(self):
        """Do not interpret an incompatible stellar identifier as filtering."""
        with self.assertRaisesRegex(
            ValueError,
            "absent from TargetList and original StarCatalog",
        ):
            self.make_initialized_universe(
                names=("OTHER",),
                catalog_names=("OTHER", "UNRELATED"),
                catalog_distances=(10.0, 10.0),
            )

    def test_filtered_host_distance_is_validated(self):
        """Reject incompatible stellar distances even for excluded hosts."""
        with self.assertRaisesRegex(
            ValueError,
            "StarCatalog stellar distances disagree",
        ):
            self.make_initialized_universe(
                names=("OTHER",),
                catalog_names=("OTHER", "HIP12345"),
                catalog_distances=(10.0, 20.0),
            )

    def test_ambiguous_original_catalog_is_rejected(self):
        """Reject duplicate normalized names in the original stellar catalog."""
        with self.assertRaisesRegex(
            ValueError,
            "StarCatalog contains ambiguous",
        ):
            self.make_initialized_universe(
                names=("HIP12345",),
                catalog_names=("HIP12345", "HIP 12345"),
                catalog_distances=(10.0, 10.0),
            )

    def test_stellar_distance_mismatch(self):
        """Reject mismatched stellar catalogs."""
        with self.assertRaisesRegex(ValueError, "distances disagree"):
            self.make_initialized_universe(distances=(20.0,))

    def test_original_separation_validation(self):
        """Check independent P-Pop angular-separation information."""
        invalid = [dict(self.planets[0], AngSep=0.2)]
        self.write_catalog(invalid)

        with self.assertRaisesRegex(ValueError, "orbital geometry"):
            self.make_initialized_universe()

    def test_keplerian_propagation(self):
        """Move a circular orbit approximately one quarter revolution."""
        su = self.make_initialized_universe()

        mu = su.mu_AU3_div_day2[0] * u.AU**3 / u.day**2
        period = (2 * np.pi * np.sqrt((1 * u.AU) ** 3 / mu)).to(u.day)

        su.propag_system(0, period / 4)

        np.testing.assert_allclose(
            su.r[0].to_value(u.AU),
            [0.0, 1.0, 0.0],
            atol=2e-3,
        )
        self.assertAlmostEqual(su.d[0].to_value(u.AU), 1.0, places=3)
        self.assertTrue(np.isnan(su.dMag[0]))

    def test_scalar_and_single_element_propagation_time(self):
        """Verify equivalent scalar and single-element time inputs."""
        scalar = self.make_initialized_universe()
        vector = self.make_initialized_universe()

        scalar.propag_system(0, 10 * u.day)
        vector.propag_system(0, np.array([10.0]) * u.day)

        np.testing.assert_array_equal(scalar.r, vector.r)
        np.testing.assert_array_equal(scalar.v, vector.v)

    def test_invalid_propagation_time(self):
        """Reject negative, nonfinite and ambiguous propagation times."""
        su = self.make_initialized_universe()

        for dt in (
            -1 * u.day,
            np.nan * u.day,
            np.array([-1.0]) * u.day,
            np.array([np.nan]) * u.day,
            np.array([1.0, 2.0]) * u.day,
        ):
            with self.subTest(dt=dt):
                with self.assertRaises(ValueError):
                    su.propag_system(0, dt)

    def test_full_catalog_only_initialization(self):
        """Initialize LIFE using actual EXOSIMS modules."""

        # Construct a minimal physical stellar catalog.
        catalogpath = Path(self.temp.name) / "LTC4.csv"

        pd.DataFrame(
            {
                "main_id": ["HIP12345"],
                "coo_ra": [10.0],
                "coo_dec": [-20.0],
                "plx_value": [100.0],
                "dist_st_value": [10.0],
                "sptype_string": ["G2V"],
                "teff": [5772.0],
                "mass_st_value": [1.0],
                "radius_st_value": [1.0],
                "binary_flag": [False],
            }
        ).to_csv(catalogpath, index=False)

        # Use consistent indices for the one-star test catalog.
        self.write_catalog([dict(planet, Nstar=0) for planet in self.planets])

        root = Path(__file__).resolve().parents[2]

        template = (
            root / "tests" / "TestSupport" / "test-scripts" / "template_minimal.json"
        )

        specs = json.loads(template.read_text(encoding="utf-8"))

        # P-Pop determines the population ranges.
        for key in ("arange", "erange", "prange", "Rprange"):
            specs.pop(key, None)

        specs["modules"].update(
            {
                "StarCatalog": "LIFEStarCatalog",
                "TargetList": "LIFETargetList",
                "PlanetPopulation": "LIFEPlanetPopulation",
                "PlanetPhysicalModel": "LIFEPlanetPhysicalModel",
                "SimulatedUniverse": "LIFESimulatedUniverse",
                "OpticalSystem": "LIFEOpticalSystem",
                "ZodiacalLight": "LIFEZodiacalLight",
                "Completeness": "LIFECompleteness",
            }
        )

        specs["scienceInstruments"] = [
            {
                "name": "LIFE-spectrometer",
                "Rs": 33.3,
            }
        ]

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
            catalogpath=str(catalogpath),
            ppop_catalog=str(self.path),
            ppop_universe_id=0,
            ppop_total_universes=3,
            ppop_nstars=1,
            catalog_only=True,
            fillPhotometry=False,
            fillMissingBandMags=False,
            filterBinaries=False,
            optional_filters={},
            cachedir=self.temp.name,
            verbose=False,
        )

        with patch.object(
            LIFESimulatedUniverse,
            "load_ppop_universe",
            side_effect=AssertionError("Standalone catalog reader called."),
        ):
            su = LIFESimulatedUniverse(**specs)

        self.assertEqual(su.TargetList.nStars, 1)
        self.assertEqual(su.nPlans, 1)

        np.testing.assert_array_equal(su.plan2star, [0])

        np.testing.assert_allclose(su.Rp.to_value(u.earthRad), [1.0])

        np.testing.assert_allclose(su.Tp.to_value(u.K), [288.0])

        np.testing.assert_allclose(su.WA.to_value(u.arcsec), [0.1])

        # Verify that EXOSIMS loaded the LIFE physical model.
        self.assertEqual(
            type(su.PlanetPhysicalModel).__name__,
            "LIFEPlanetPhysicalModel",
        )

        wavelengths = [5, 10, 15, 18.5] * u.um

        # Generate spectra directly from the simulated universe.
        spectra = su.get_planet_spectra(wavelengths)

        self.assertEqual(spectra.shape, (1, 4))

        flux_unit = u.photon / (u.s * u.m**2 * u.um)

        self.assertEqual(spectra.unit, flux_unit)

        # Compare against explicitly supplied physical parameters.
        reference = su.PlanetPhysicalModel.get_thermal_spectrum(
            wavelengths=wavelengths,
            temperatures=[288] * u.K,
            radii=[1] * u.earthRad,
            distances=[10] * u.pc,
        )

        np.testing.assert_allclose(
            spectra.to_value(flux_unit),
            reference.to_value(flux_unit),
            rtol=1e-12,
            atol=0,
        )

        # Verify the previously calculated Earth reference spectrum.
        np.testing.assert_allclose(
            spectra.to_value(flux_unit),
            [[0.05896116, 0.54828055, 0.58982084, 0.49479423]],
            rtol=1e-6,
            atol=0,
        )

        # Verify explicit planet selection.
        selected = su.get_planet_spectra(
            wavelengths,
            pInds=[0],
        )

        np.testing.assert_allclose(
            selected.value,
            spectra.value,
            rtol=1e-12,
            atol=0,
        )

        # Verify empty planet selection.
        empty = su.get_planet_spectra(
            wavelengths,
            pInds=[],
        )

        self.assertEqual(empty.shape, (0, 4))

        # Reject invalid planet indices.
        with self.assertRaises(IndexError):
            su.get_planet_spectra(wavelengths, pInds=[1])

        with self.assertRaises(IndexError):
            su.get_planet_spectra(wavelengths, pInds=[-1])

        with self.assertRaises(TypeError):
            su.get_planet_spectra(wavelengths, pInds=[0.5])


class TestLIFESimulatedUniverseIntegration(unittest.TestCase):
    """Validate full physical LIFE module integration."""

    def test_life_system_archive_roundtrip(self):
        """Restore archived LIFE populations without rereading P-Pop rows."""
        specs = make_full_life_mission_specs(
            self,
            multiple_mission_universes=True,
        )

        source = LIFESimulatedUniverse(**deepcopy(specs))
        restored = LIFESimulatedUniverse(**deepcopy(specs))

        wavelengths = [5, 10, 15] * u.um

        for universe_id, expected_count in ((0, 2), (1, 1), (2, 0)):
            with self.subTest(universe_id=universe_id):
                source.select_ppop_universe(universe_id)

                initial_r = source.r.copy()
                initial_v = source.v.copy()
                initial_spectra = source.get_planet_spectra(wavelengths)

                # Archive after orbital propagation.
                source.propag_system(0, 10 * u.day)

                systems = source.dump_systems()

                # Exercise the EXOSIMS pickle archive format.
                systems = pickle.loads(pickle.dumps(systems))

                with patch.object(
                    restored.PlanetPopulation,
                    "get_ppop_universe",
                    side_effect=AssertionError(
                        "Planetary catalog unexpectedly reloaded."
                    ),
                ):
                    restored.load_systems(systems)

                self.assertEqual(restored.nPlans, expected_count)

                self.assertEqual(
                    restored._outspec["ppop_universe_id"],
                    universe_id,
                )

                np.testing.assert_array_equal(
                    restored.sInds,
                    np.unique(restored.plan2star),
                )

                np.testing.assert_array_equal(restored.r, initial_r)
                np.testing.assert_array_equal(restored.v, initial_v)

                np.testing.assert_array_equal(
                    restored.get_planet_spectra(wavelengths),
                    initial_spectra,
                )

                archived_again = restored.dump_systems()

                for name, expected in systems.items():
                    with self.subTest(field=name):
                        np.testing.assert_array_equal(
                            archived_again[name],
                            expected,
                        )

                if expected_count:
                    original_temperature = restored.Tp[0].copy()

                    systems["Tp"][0] += 10 * u.K

                    self.assertEqual(
                        restored.Tp[0],
                        original_temperature,
                    )

                    exported = restored.dump_systems()
                    exported["Tp"][0] += 20 * u.K

                    self.assertEqual(
                        restored.Tp[0],
                        original_temperature,
                    )

    def test_invalid_life_system_archives(self):
        """Reject incompatible archives without altering active systems."""
        su = LIFESimulatedUniverse(**make_full_life_mission_specs(self))

        original = su.dump_systems()
        initial_r = su.r.copy()
        initial_v = su.v.copy()

        invalid_archives = []

        missing_temperature = deepcopy(original)
        del missing_temperature["Tp"]
        invalid_archives.append(missing_temperature)

        invalid_catalog = deepcopy(original)
        invalid_catalog["ppop_catalog_sha256"] = "invalid"
        invalid_archives.append(invalid_catalog)

        invalid_targets = deepcopy(original)
        invalid_targets["target_names"] = invalid_targets["target_names"][::-1]
        invalid_archives.append(invalid_targets)

        invalid_mapping = deepcopy(original)
        invalid_mapping["plan2star"][0] = su.TargetList.nStars
        invalid_archives.append(invalid_mapping)

        invalid_temperature = deepcopy(original)
        invalid_temperature["Tp"][0] = -1 * u.K
        invalid_archives.append(invalid_temperature)

        invalid_shape = deepcopy(original)
        invalid_shape["Rp"] = invalid_shape["Rp"][:1]
        invalid_archives.append(invalid_shape)

        invalid_geometry = deepcopy(original)
        invalid_geometry["ppop_ang_sep"] += 1 * u.arcsec
        invalid_archives.append(invalid_geometry)

        for index, systems in enumerate(invalid_archives):
            with self.subTest(archive=index):
                with self.assertRaises(ValueError):
                    su.load_systems(systems)

                np.testing.assert_array_equal(su.r, initial_r)
                np.testing.assert_array_equal(su.v, initial_v)

                current = su.dump_systems()

                for name, expected in original.items():
                    np.testing.assert_array_equal(
                        current[name],
                        expected,
                    )

    def test_physical_initialization_contract(self):
        """Validate generic initialization requirements for fixed LIFE planets."""
        su = LIFESimulatedUniverse(**make_full_life_mission_specs(self))

        required_attributes = [
            "plan2star",
            "a",
            "e",
            "I",
            "O",
            "w",
            "Min",
            "M0",
            "Rp",
            "Mp",
            "p",
            "r",
            "v",
            "d",
            "s",
            "phi",
            "nEZ",
            "dMag",
            "WA",
        ]

        for name in required_attributes:
            with self.subTest(attribute=name):
                self.assertTrue(hasattr(su, name))

                if name not in ("Min", "r", "v"):
                    self.assertEqual(len(getattr(su, name)), su.nPlans)

        self.assertEqual(su.r.shape, (su.nPlans, 3))
        self.assertEqual(su.v.shape, (su.nPlans, 3))

        np.testing.assert_array_equal(
            np.linalg.norm(su.r.to_value(u.AU), axis=1),
            su.d.to_value(u.AU),
        )

        self.assertTrue(np.all(su.s <= su.d))

        # Propagate the first planet through one complete orbital period.
        pInd = 0
        sInd = su.plan2star[pInd]

        Ms = su.TargetList.MsTrue[[sInd]]
        Mp = su.Mp[pInd]
        mu = (const.G * (Mp + Ms)).to("AU3/day2")

        period = np.sqrt(4 * np.pi**2 * su.a[pInd] ** 3 / mu).to(u.day)

        r0 = su.r[pInd].copy()
        v0 = su.v[pInd].copy()

        su.propag_system(sInd, period)

        np.testing.assert_allclose(r0, su.r[pInd])
        np.testing.assert_allclose(v0, su.v[pInd])

    def test_full_life_simulated_universe_initialization(self):
        """Initialize and propagate a fixed mission population through LIFE modules."""
        specs = make_full_life_mission_specs(self)

        # Initialize the complete mission universe without completeness filtering.
        su = LIFESimulatedUniverse(**deepcopy(specs))

        tl = su.TargetList

        self.assertIsInstance(tl, LIFETargetList)
        self.assertIsInstance(su.OpticalSystem, LIFEOpticalSystem)
        self.assertIsInstance(su.Completeness, LIFECompleteness)
        self.assertIsInstance(
            su.PlanetPhysicalModel,
            LIFEPlanetPhysicalModel,
        )

        self.assertFalse(tl._catalog_only)

        self.assertEqual(tl.nStars, 2)
        self.assertEqual(su.nPlans, 2)

        np.testing.assert_array_equal(
            tl.Name,
            ["STAR_B", "STAR_A"],
        )

        # The constructor must inherit the existing TargetList modules.
        for name in (
            "StarCatalog",
            "PlanetPopulation",
            "PlanetPhysicalModel",
            "OpticalSystem",
            "ZodiacalLight",
            "Completeness",
            "PostProcessing",
            "BackgroundSources",
        ):
            with self.subTest(module=name):
                self.assertIs(
                    getattr(su, name),
                    getattr(tl, name),
                )

        self.assertIsNot(
            su.PlanetPopulation,
            su.Completeness.PlanetPopulation,
        )

        self.assertIsNot(
            su.PlanetPhysicalModel,
            su.Completeness.PlanetPhysicalModel,
        )

        # STAR_C was removed by cherry-picking.
        # STAR_B and STAR_A retain their original mission planets.
        np.testing.assert_array_equal(
            su.plan2star,
            [0, 1],
        )

        np.testing.assert_array_equal(
            su.ppop_nstar,
            [1, 0],
        )

        np.testing.assert_array_equal(
            su.ppop_star_name,
            ["STAR_B", "STAR_A"],
        )

        np.testing.assert_allclose(
            su.Rp.to_value(u.earthRad),
            [3.0, 1.0],
        )

        np.testing.assert_allclose(
            su.Mp.to_value(u.earthMass),
            [27.0, 1.0],
        )

        np.testing.assert_allclose(
            su.Tp.to_value(u.K),
            [288.0, 288.0],
        )

        np.testing.assert_allclose(
            su.nEZ,
            [1.0, 1.0],
        )

        # Completeness must remain independent of the selected mission planets.
        np.testing.assert_allclose(
            tl.intCutoff_comp,
            [0.0, 2 / 3],
        )

        self.assertEqual(tl.int_comp[0], 0.0)

        # Verify initial orbital state and projected positions.
        np.testing.assert_allclose(
            su.r.to_value(u.AU),
            [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            atol=1e-10,
        )

        np.testing.assert_allclose(
            su.planet_sky_positions.to_value(u.arcsec),
            [[0.1, 0.0], [0.1, 0.0]],
            atol=1e-6,
        )

        self.assertEqual(su.v.shape, (2, 3))
        self.assertTrue(np.all(np.isfinite(su.v.value)))
        self.assertTrue(np.all(np.isnan(su.dMag)))

        # Check all registered per-planet attributes.
        # The inherited Min option is scalar or None, not a planet array.
        for name in su.planet_atts:
            if name == "Min":
                continue

            with self.subTest(attribute=name):
                self.assertEqual(
                    getattr(su, name).shape[0],
                    su.nPlans,
                )

        # Thermal spectra must come from actual mission planets.
        wavelengths = np.array([5.0, 10.0, 15.0, 18.5]) * u.um

        spectra = su.get_planet_spectra(wavelengths)

        flux_unit = u.photon / (u.s * u.m**2 * u.um)

        self.assertEqual(spectra.shape, (2, 4))
        self.assertEqual(spectra.unit, flux_unit)

        np.testing.assert_allclose(
            spectra[1].to_value(flux_unit),
            [0.05896116, 0.54828055, 0.58982084, 0.49479423],
            rtol=1e-6,
            atol=0,
        )

        # Equal temperature and distance imply flux proportional to radius squared.
        np.testing.assert_allclose(
            (spectra[0] / spectra[1]).decompose().value,
            np.full(4, 9.0),
            rtol=1e-12,
        )

        # Propagating STAR_A must not change the orbit of STAR_B.
        original_position = su.r[0].copy()
        original_velocity = su.v[0].copy()
        original_completeness = tl.intCutoff_comp.copy()

        mu = su.mu_AU3_div_day2[1] * u.AU**3 / u.day**2

        period = (2 * np.pi * np.sqrt(su.a[1] ** 3 / mu)).to(u.day)

        su.propag_system(1, period / 4)

        np.testing.assert_allclose(
            su.r[1].to_value(u.AU),
            [0.0, 1.0, 0.0],
            atol=2e-3,
        )

        np.testing.assert_array_equal(
            su.r[0].to_value(u.AU),
            original_position.to_value(u.AU),
        )

        np.testing.assert_array_equal(
            su.v[0].to_value(su.AU_div_day),
            original_velocity.to_value(su.AU_div_day),
        )

        np.testing.assert_array_equal(
            tl.intCutoff_comp,
            original_completeness,
        )

        # Initialize the same mission realization with completeness filtering.
        filtered_specs = deepcopy(specs)

        filtered_specs["optional_filters"] = {
            "completeness_filter": {"enabled": True},
        }

        filtered = LIFESimulatedUniverse(**filtered_specs)

        self.assertEqual(filtered.TargetList.nStars, 1)
        self.assertEqual(filtered.nPlans, 1)

        np.testing.assert_array_equal(
            filtered.TargetList.Name,
            ["STAR_A"],
        )

        np.testing.assert_array_equal(
            filtered.plan2star,
            [0],
        )

        np.testing.assert_array_equal(
            filtered.sInds,
            [0],
        )

        np.testing.assert_array_equal(
            filtered.ppop_nstar,
            [0],
        )

        np.testing.assert_array_equal(
            filtered.ppop_star_name,
            ["STAR_A"],
        )

        np.testing.assert_allclose(
            filtered.Rp.to_value(u.earthRad),
            [1.0],
        )

        np.testing.assert_allclose(
            filtered.TargetList.intCutoff_comp,
            [2 / 3],
        )

        filtered_spectra = filtered.get_planet_spectra(wavelengths)

        np.testing.assert_allclose(
            filtered_spectra.to_value(flux_unit),
            spectra[1:2].to_value(flux_unit),
            rtol=1e-12,
        )

        # Propagation must also work with the remapped target index.
        filtered.propag_system(0, period / 4)

        np.testing.assert_allclose(
            filtered.r[0].to_value(u.AU),
            [0.0, 1.0, 0.0],
            atol=2e-3,
        )

        np.testing.assert_allclose(
            filtered.planet_sky_positions.to_value(u.arcsec),
            [[0.0, 0.1]],
            atol=2e-4,
        )

        self.assertEqual(filtered.nPlans, 1)


if __name__ == "__main__":
    unittest.main()
