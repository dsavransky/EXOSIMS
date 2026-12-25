"""Tests for the catalog-backed LIFE PlanetPopulation interface."""

import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import astropy.units as u
import numpy as np

from EXOSIMS.PlanetPopulation.LIFEPlanetPopulation import LIFEPlanetPopulation
from EXOSIMS.Prototypes.PlanetPopulation import PlanetPopulation


class TestLIFEPlanetPopulation(unittest.TestCase):
    """Verify catalog statistics without replacing P-Pop's sampling."""

    def setUp(self):
        """Create a temporary P-Pop catalog and EXOSIMS configuration."""
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "ppop.txt"
        self.header = (
            "Nuniverse Nstar name ap ep ip Omegap omegap " "AgeomVIS Rp Mp"
        ).split()
        self.rows = [
            (0, 0, "STAR_A", 1.0, 0.0, 0.0, 0.0, 0.0, 0.2, 1.0, 1.0),
            (0, 0, "STAR_A", 2.0, 0.1, 0.2, 0.4, 0.6, 0.4, 2.0, 3.0),
            (2, 1, "STAR_B", 3.0, 0.2, 1.0, 1.5, 2.0, 0.3, 3.0, 5.0),
        ]
        self.write_catalog()
        self.specs = {
            "ppop_catalog": self.path,
            "ppop_total_universes": 3,
            "ppop_nstars": 2,
            "modules": {"PlanetPhysicalModel": "PlanetPhysicalModel"},
            "verbose": False,
        }

    def write_catalog(self):
        """Write a two-header P-Pop catalog containing the current test rows."""
        with self.path.open("w", encoding="utf-8") as stream:
            stream.write("P-Pop old header\n")
            stream.write("\t".join(self.header) + "\n")
            for row in self.rows:
                stream.write("\t".join(map(str, row)) + "\n")

    def test_exosims_module_contract(self):
        """Verify the adapter follows the EXOSIMS population interface."""
        pop = LIFEPlanetPopulation(**self.specs)
        self.assertIsInstance(pop, PlanetPopulation)
        self.assertEqual(pop._modtype, "PlanetPopulation")
        self.assertIsNotNone(pop.PlanetPhysicalModel)
        self.assertFalse(pop.scaleOrbits)
        self.assertFalse(pop.constrainOrbits)

    def test_str(self):
        """Verify the inherited string representation and ICD attributes."""
        pop = LIFEPlanetPopulation(**self.specs)

        required_attributes = [
            "PlanetPhysicalModel",
            "arange",
            "erange",
            "Irange",
            "Orange",
            "wrange",
            "prange",
            "Rprange",
            "Mprange",
            "rrange",
            "scaleOrbits",
            "constrainOrbits",
            "eta",
        ]

        output = StringIO()
        with redirect_stdout(output):
            result = pop.__str__()

        self.assertIsInstance(result, str)

        for attribute in required_attributes:
            with self.subTest(attribute=attribute):
                self.assertTrue(hasattr(pop, attribute))
                self.assertIn(f"{attribute}:", output.getvalue())

    def test_empirical_eta_counts_empty_universes(self):
        """Count all generated universes when calculating empirical occurrence."""
        pop = LIFEPlanetPopulation(**self.specs)
        self.assertEqual(pop.ppop_planet_count, 3)
        self.assertEqual(pop.ppop_nonempty_universes, 2)
        self.assertEqual(pop.ppop_total_universes, 3)
        self.assertEqual(pop.ppop_nstars, 2)
        self.assertAlmostEqual(pop.eta, 3 / (3 * 2))
        self.assertAlmostEqual(pop.ppop_empirical_eta, pop.eta)

    def test_empirical_ranges_and_units(self):
        """Check observed catalog parameter bounds and Astropy units."""
        pop = LIFEPlanetPopulation(**self.specs)
        np.testing.assert_allclose(pop.arange.to_value(u.AU), [1, 3])
        np.testing.assert_allclose(pop.Rprange.to_value(u.earthRad), [1, 3])
        np.testing.assert_allclose(pop.Mprange.to_value(u.earthMass), [1, 5])
        np.testing.assert_allclose(pop.erange, [0, 0.2])
        np.testing.assert_allclose(pop.prange, [0.2, 0.4])
        np.testing.assert_allclose(pop.Irange.to_value(u.deg), np.rad2deg([0, 1.0]))
        np.testing.assert_allclose(pop.Orange.to_value(u.deg), np.rad2deg([0, 1.5]))
        np.testing.assert_allclose(pop.wrange.to_value(u.deg), np.rad2deg([0, 2.0]))
        np.testing.assert_allclose(pop.rrange.to_value(u.AU), [0.8, 3.6])

        self.assertEqual(pop.Irange.unit, u.deg)
        self.assertEqual(pop.Orange.unit, u.deg)
        self.assertEqual(pop.wrange.unit, u.deg)

    def test_reproducibility_metadata(self):
        """Verify catalog provenance and empirical-range metadata."""
        pop = LIFEPlanetPopulation(**self.specs)
        self.assertEqual(len(pop.ppop_sha256), 64)
        self.assertEqual(pop._outspec["ppop_sha256"], pop.ppop_sha256)
        self.assertTrue(pop._outspec["ppop_ranges_are_empirical"])
        self.assertEqual(pop._outspec["ppop_catalog"], str(self.path.resolve()))

        empirical = pop._outspec["ppop_empirical_parameters"]

        for name in (
            "arange",
            "erange",
            "Irange",
            "Orange",
            "wrange",
            "prange",
            "Rprange",
            "Mprange",
            "scaleOrbits",
            "constrainOrbits",
            "eta",
        ):
            with self.subTest(parameter=name):
                self.assertNotIn(name, pop._outspec)
                self.assertIn(name, empirical)

                expected = getattr(pop, name)

                if isinstance(expected, u.Quantity):
                    expected = expected.value

                np.testing.assert_array_equal(
                    empirical[name],
                    expected,
                )

    def test_indexed_physical_population_access(self):
        """Preserve physical properties, identifiers and empty systems."""
        self.header.extend("Porb thetap rp AngSep Abond AgeomMIR Tp Ds z".split())

        physical_rows = []

        for row in self.rows:
            a = row[3]
            e = row[4]
            inclination = row[5]
            periapsis = row[7]

            orbital_radius = a * (1.0 - e)
            distance_pc = 10.0
            separation = (
                orbital_radius
                / distance_pc
                * np.hypot(
                    np.cos(periapsis),
                    np.sin(periapsis) * np.cos(inclination),
                )
            )

            physical_rows.append(
                (
                    *row,
                    365.25 * a**1.5,
                    0.0,
                    orbital_radius,
                    separation,
                    0.3,
                    0.05,
                    288.0,
                    distance_pc,
                    3.0,
                )
            )

        self.rows = physical_rows
        self.write_catalog()

        specs = dict(self.specs)
        specs["ppop_nstars"] = 3

        pop = LIFEPlanetPopulation(**specs)

        direct = LIFEPlanetPopulation.load_ppop_universe(
            self.path,
            0,
            total_universes=3,
        )

        indexed = pop.get_ppop_universe(0)

        self.assertEqual(set(indexed), set(direct))
        self.assertEqual(indexed["universe_id"], 0)

        for name in direct:
            with self.subTest(field=name):
                if isinstance(direct[name], u.Quantity):
                    np.testing.assert_array_equal(
                        indexed[name].to_value(direct[name].unit),
                        direct[name].value,
                    )
                else:
                    np.testing.assert_array_equal(
                        indexed[name],
                        direct[name],
                    )

        np.testing.assert_array_equal(indexed["Nstar"], [0, 0])

        np.testing.assert_allclose(
            indexed["Rp"].to_value(u.earthRad),
            [1.0, 2.0],
        )

        np.testing.assert_allclose(
            indexed["planet_sky_positions"][0].to_value(u.arcsec),
            [0.1, 0.0],
            atol=1e-12,
        )

        indexed["Rp"][0] = 99.0 * u.earthRad

        with patch.object(
            Path,
            "open",
            side_effect=AssertionError("P-Pop catalog reopened."),
        ):
            first = pop.get_ppop_universe(0)
            empty = pop.get_ppop_universe(1)
            second = pop.get_ppop_universe(2)

            systems_a = pop.get_ppop_systems(0)
            systems_b = pop.get_ppop_systems(1)
            systems_c = pop.get_ppop_systems(2)

        np.testing.assert_allclose(
            first["Rp"].to_value(u.earthRad),
            [1.0, 2.0],
        )

        self.assertEqual(empty["planet_sky_positions"].shape, (0, 2))
        np.testing.assert_array_equal(second["Nstar"], [1])

        for systems, counts in (
            (systems_a, [2, 0, 0]),
            (systems_b, [0, 0, 1]),
            (systems_c, [0, 0, 0]),
        ):
            with self.subTest(counts=counts):
                self.assertEqual(
                    [system["universe_id"] for system in systems],
                    [0, 1, 2],
                )
                self.assertEqual(
                    [len(system["Rp"]) for system in systems],
                    counts,
                )

        np.testing.assert_allclose(systems_a[0]["nEZ"], [3.0, 3.0])
        np.testing.assert_allclose(
            systems_b[2]["Tp"].to_value(u.K),
            [288.0],
        )

        with self.assertRaisesRegex(ValueError, "universe ID"):
            pop.get_ppop_universe(3)

        with self.assertRaisesRegex(ValueError, "star index"):
            pop.get_ppop_systems(3)

    def test_physical_access_requires_complete_catalog(self):
        """Allow metadata initialization but reject missing physical inputs."""
        pop = LIFEPlanetPopulation(**self.specs)

        self.assertEqual(pop.ppop_planet_count, 3)

        with self.assertRaisesRegex(ValueError, "Missing P-Pop columns"):
            pop.get_ppop_universe(0)

    def test_stellar_identifier_lookup(self):
        """Resolve original P-Pop identifiers independently of target ordering."""
        pop = LIFEPlanetPopulation(**self.specs)

        self.assertEqual(pop.get_ppop_star_id("STAR_A"), 0)
        self.assertEqual(pop.get_ppop_star_id("star_a"), 0)
        self.assertEqual(pop.get_ppop_star_id(" STAR_ A "), 0)
        self.assertEqual(pop.get_ppop_star_id("STAR_B"), 1)

        names = ["STAR_B", "STAR_A"]

        np.testing.assert_array_equal(
            [pop.get_ppop_star_id(name) for name in names],
            [1, 0],
        )

        with self.assertRaisesRegex(ValueError, "Unverified P-Pop"):
            pop.get_ppop_star_id("UNKNOWN")

        self.assertEqual(pop._outspec["ppop_verified_star_count"], 2)

    def test_explicit_generating_star_mapping(self):
        """Identify generating stars without any planetary records."""
        specs = dict(self.specs)
        specs["ppop_nstars"] = 3

        pop = LIFEPlanetPopulation(**specs)

        with self.assertRaisesRegex(ValueError, "Unverified P-Pop"):
            pop.get_ppop_star_id("STAR_C")

        pop = LIFEPlanetPopulation(
            **specs,
            ppop_star_names=["STAR_A", "STAR_B", "STAR_C"],
        )

        self.assertEqual(pop.get_ppop_star_id("STAR_C"), 2)
        self.assertEqual(pop._outspec["ppop_verified_star_count"], 3)

        self.assertEqual(
            pop._outspec["ppop_star_names"],
            ["STAR_A", "STAR_B", "STAR_C"],
        )

        self.assertAlmostEqual(pop.eta, 3 / (3 * 3))

    def test_invalid_generating_star_mapping(self):
        """Reject incomplete, ambiguous or inconsistent stellar mappings."""
        for names, message in (
            (["STAR_A"], "one name per generating star"),
            (["STAR_A", "star_a"], "Duplicate normalized"),
            (["STAR_B", "STAR_A"], "mapping disagrees"),
            (["STAR_A", "UNKNOWN"], "mapping disagrees"),
            (["STAR_A", ""], "Empty P-Pop"),
        ):
            with self.subTest(names=names):
                with self.assertRaisesRegex(ValueError, message):
                    LIFEPlanetPopulation(
                        **self.specs,
                        ppop_star_names=names,
                    )

    def test_ambiguous_catalog_star_names(self):
        """Reject one normalized stellar name assigned to different Nstar IDs."""
        self.rows[2] = (2, 1, "star_a", 3, 0.2, 1, 1.5, 2, 0.3, 3, 5)

        self.write_catalog()

        with self.assertRaisesRegex(ValueError, "multiple Nstar identifiers"):
            LIFEPlanetPopulation(**self.specs)

    def test_no_fallback_random_generator(self):
        """Ensure generation methods cannot silently draw new planets."""
        pop = LIFEPlanetPopulation(**self.specs)
        for call in (
            lambda: pop.gen_plan_params(1),
            lambda: pop.gen_mass(1),
            lambda: pop.gen_angles(1),
        ):
            with self.subTest(call=call):
                with self.assertRaises(NotImplementedError):
                    call()

    def test_no_fake_analytic_density(self):
        """Ensure unsupported density evaluations explicitly fail."""
        pop = LIFEPlanetPopulation(**self.specs)
        for call in (
            lambda: pop.dist_sma(np.array([1.0])),
            lambda: pop.dist_eccen(np.array([0.1])),
            lambda: pop.dist_eccen_from_sma(np.array([0.1]), np.array([1.0])),
            lambda: pop.dist_albedo(np.array([0.3])),
            lambda: pop.dist_radius(np.array([1.0])),
            lambda: pop.dist_mass(np.array([1.0])),
        ):
            with self.subTest(call=call):
                with self.assertRaises(NotImplementedError):
                    call()

    def test_missing_metadata_rejected(self):
        """Require catalog path, universe count, and generating star count."""
        for key in ("ppop_catalog", "ppop_total_universes", "ppop_nstars"):
            specs = self.specs.copy()
            del specs[key]
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    LIFEPlanetPopulation(**specs)

    def test_sampling_override_rejected(self):
        """Reject configuration that would change the catalog population."""
        overrides = {
            "eta": 0.05,
            "arange": [0.1, 10.0],
            "erange": [0.0, 0.5],
            "Irange": [0.0, 90.0],
            "Orange": [0.0, 180.0],
            "wrange": [0.0, 180.0],
            "prange": [0.1, 0.6],
            "Rprange": [0.5, 5.0],
            "Mprange": [0.1, 10.0],
            "scaleOrbits": True,
            "constrainOrbits": True,
        }

        for name, value in overrides.items():
            with self.subTest(parameter=name):
                with self.assertRaisesRegex(ValueError, "sampling overrides"):
                    LIFEPlanetPopulation(**self.specs, **{name: value})

    def test_invalid_star_index_rejected(self):
        """Reject host indices beyond the configured generating-star count."""
        self.rows[2] = (2, 2, "STAR_B", 3, 0.2, 1, 1.5, 2, 0.3, 3, 5)
        self.write_catalog()
        with self.assertRaisesRegex(ValueError, "star index"):
            LIFEPlanetPopulation(**self.specs)

    def test_invalid_universe_index_rejected(self):
        """Reject universe indices beyond the configured universe count."""
        self.rows[2] = (3, 1, "STAR_B", 3, 0.2, 1, 1.5, 2, 0.3, 3, 5)
        self.write_catalog()
        with self.assertRaisesRegex(ValueError, "universe ID"):
            LIFEPlanetPopulation(**self.specs)

    def test_inconsistent_star_identifier_rejected(self):
        """Reject inconsistent host names for one original P-Pop star index."""
        self.rows[1] = (0, 0, "OTHER", 2, 0.1, 0.2, 0.4, 0.6, 0.4, 2, 3)
        self.write_catalog()
        with self.assertRaisesRegex(ValueError, "Nstar-to-name"):
            LIFEPlanetPopulation(**self.specs)

    def test_zero_planet_catalog_rejected(self):
        """Reject an empty catalog because empirical ranges are undefined."""
        self.rows = []
        self.write_catalog()
        with self.assertRaisesRegex(ValueError, "no planets"):
            LIFEPlanetPopulation(**self.specs)


if __name__ == "__main__":
    unittest.main()
