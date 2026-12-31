"""Tests for the LIFE zodiacal-light source model."""

import unittest
from types import SimpleNamespace

import astropy.units as u
import numpy as np
from astropy.constants import c, h, k_B
from astropy.time import Time

from EXOSIMS.ZodiacalLight.LIFEZodiacalLight import LIFEZodiacalLight
from EXOSIMS.ZodiacalLight.Mennesson import Mennesson


def sky_at_radius(radius_au, distance=10 * u.pc):
    """Return one sky position corresponding to a physical radius."""
    theta = (radius_au * u.au / distance).decompose().value
    return np.array([[theta, 0.0]]) * u.rad


class TestLIFEZodiacalLight(unittest.TestCase):
    """Test the LIFE zodiacal-light source model."""

    def setUp(self):
        """Create a fresh LIFE zodiacal-light model for each test."""
        self.zodi = LIFEZodiacalLight(verbose=False)

    def test_inherits_mennesson(self):
        """Verify inheritance from the Mennesson model."""
        self.assertIsInstance(self.zodi, Mennesson)
        self.assertTrue(callable(self.zodi.gen_systemnEZ))
        self.assertTrue(callable(self.zodi.zodi_intensity_at_location))

    def test_life_local_zodi_coordinates(self):
        """Verify signed solar-relative coordinates in all quadrants."""
        time = Time(60634.0, format="mjd", scale="tai")

        observer_position = np.array([[1.0, 0.0, 0.0]]) * u.AU

        obs = SimpleNamespace(
            orbit=lambda currentTime, eclip: observer_position,
        )

        cases = (
            (0.0, 0.0),
            (90.0, 0.0),
            (-90.0, 0.0),
            (-180.0, 0.0),
            (135.0, 30.0),
            (-135.0, -30.0),
        )

        for longitude, latitude in cases:
            with self.subTest(
                longitude=longitude,
                latitude=latitude,
            ):
                lon = np.deg2rad(longitude + 180.0)
                lat = np.deg2rad(latitude)

                direction = np.array(
                    [
                        np.cos(lat) * np.cos(lon),
                        np.cos(lat) * np.sin(lon),
                        np.sin(lat),
                    ]
                )

                target_position = (
                    observer_position + direction[None, :] * 10.0 * u.pc
                ).to(u.pc)

                tl = SimpleNamespace(
                    nStars=1,
                    starprop=lambda sInds, currentTime, eclip: (target_position),
                )

                actual_lon, actual_lat = self.zodi.get_life_local_zodi_coordinates(
                    obs,
                    tl,
                    0,
                    time,
                )

                longitude_error = (
                    actual_lon.to_value(u.deg) - longitude + 180
                ) % 360 - 180

                self.assertAlmostEqual(
                    longitude_error,
                    0.0,
                    places=10,
                )

                self.assertAlmostEqual(
                    actual_lat.to_value(u.deg),
                    latitude,
                    places=10,
                )

    def test_life_local_zodi_coordinates_invalid_inputs(self):
        """Reject invalid target indices and observation times."""
        obs = SimpleNamespace()

        tl = SimpleNamespace(nStars=1)

        time = Time(60634.0, format="mjd", scale="tai")

        for invalid_index in (-1, 1, True, 0.5):
            with self.subTest(sInd=invalid_index):
                with self.assertRaises(ValueError):
                    self.zodi.get_life_local_zodi_coordinates(
                        obs,
                        tl,
                        invalid_index,
                        time,
                    )

        with self.assertRaises(TypeError):
            self.zodi.get_life_local_zodi_coordinates(
                obs,
                tl,
                0,
                60634.0,
            )

        with self.assertRaises(ValueError):
            self.zodi.get_life_local_zodi_coordinates(
                obs,
                tl,
                0,
                Time([60634.0, 60635.0], format="mjd"),
            )

    def test_exozodi_radiance_units_and_shape(self):
        """Verify spectral radiance units, shape, and positivity."""
        sky = np.array([[0.0, 0.0], [1e-6, 0.0]]) * u.rad
        wavelengths = np.array([5.0, 10.0, 15.0]) * u.um

        radiance = self.zodi.get_exozodi_spectral_radiance(
            sky_positions=sky,
            wavelengths=wavelengths,
            nEZ=1.0,
            star_distance=10 * u.pc,
            star_luminosity=1.0,
        )

        expected_unit = u.photon / (u.s * u.m**2 * u.um * u.sr)

        self.assertEqual(radiance.shape, (2, 3))
        self.assertTrue(radiance.unit.is_equivalent(expected_unit))
        self.assertTrue(np.all(np.isfinite(radiance.value)))
        self.assertTrue(np.all(radiance.value >= 0))

    def test_exozodi_reference_at_one_au(self):
        """Check the Kennedy model independently at 1 AU around the Sun."""
        wavelength = 10.0 * u.um

        radiance = self.zodi.get_exozodi_spectral_radiance(
            sky_positions=sky_at_radius(1.0),
            wavelengths=np.array([10.0]) * u.um,
            nEZ=1.0,
            star_distance=10 * u.pc,
            star_luminosity=1.0,
        )

        exponent = (h * c / (wavelength * k_B * (278.3 * u.K))).decompose().value

        expected = (
            7.11889e-8
            * 2.0
            * c
            * u.photon
            / (wavelength**4 * u.sr * np.expm1(exponent))
        ).to(u.photon / (u.s * u.m**2 * u.um * u.sr))

        np.testing.assert_allclose(
            radiance[0, 0].to_value(expected.unit),
            expected.value,
            rtol=1e-10,
        )

    def test_exozodi_reference_intensity(self):
        """Verify band integration and distance-independent surface brightness."""
        wavelengths = np.array([8.0, 12.0]) * u.um
        widths = np.array([0.24, 0.36]) * u.um

        unit = u.photon / (u.s * u.m**2 * u.arcsec**2)

        radiance = self.zodi.get_exozodi_spectral_radiance(
            sky_positions=sky_at_radius(1.0),
            wavelengths=wavelengths,
            nEZ=1.0,
            star_distance=10 * u.pc,
            star_luminosity=1.0,
        )

        expected = np.sum(radiance[0] * widths).to(unit)

        for distance in (5, 10, 20):
            with self.subTest(distance=distance):
                actual = self.zodi.get_exozodi_reference_intensity(
                    wavelengths=wavelengths,
                    bin_widths=widths,
                    star_distance=distance * u.pc,
                    star_luminosity=1.0,
                )

                self.assertTrue(actual.unit.is_equivalent(unit))

                np.testing.assert_allclose(
                    actual.to_value(unit),
                    expected.value,
                    rtol=1e-12,
                    atol=0,
                )

    def test_exozodi_reference_inside_inner_edge(self):
        """Return zero when 1 AU lies inside the dust sublimation radius."""
        actual = self.zodi.get_exozodi_reference_intensity(
            wavelengths=np.array([8.0, 12.0]) * u.um,
            bin_widths=np.array([0.24, 0.36]) * u.um,
            star_distance=10 * u.pc,
            star_luminosity=1e6,
        )

        self.assertEqual(actual.value, 0.0)

    def test_exozodi_scales_linearly_with_nez(self):
        """Verify linear scaling with exozodiacal dust level."""
        arguments = dict(
            sky_positions=sky_at_radius(1.0),
            wavelengths=np.array([8.0, 12.0]) * u.um,
            star_distance=10 * u.pc,
            star_luminosity=1.0,
        )

        one_zodi = self.zodi.get_exozodi_spectral_radiance(nEZ=1.0, **arguments)
        three_zodis = self.zodi.get_exozodi_spectral_radiance(nEZ=3.0, **arguments)

        np.testing.assert_allclose(
            three_zodis.value,
            3.0 * one_zodi.value,
            rtol=1e-12,
        )

    def test_exozodi_inner_edge(self):
        """Emission must vanish inside the Kennedy inner edge."""
        sky = (
            np.array(
                [
                    [0.0, 0.0],
                    sky_at_radius(0.01)[0].to_value(u.rad),
                    sky_at_radius(0.1)[0].to_value(u.rad),
                ]
            )
            * u.rad
        )

        radiance = self.zodi.get_exozodi_spectral_radiance(
            sky_positions=sky,
            wavelengths=np.array([10.0]) * u.um,
            nEZ=1.0,
            star_distance=10 * u.pc,
            star_luminosity=1.0,
        )

        self.assertEqual(radiance.value[0, 0], 0)
        self.assertEqual(radiance.value[1, 0], 0)
        self.assertGreater(radiance.value[2, 0], 0)

    def test_no_additional_outer_temperature_cutoff(self):
        """Cold outer dust remains present in the source model."""
        radiance = self.zodi.get_exozodi_spectral_radiance(
            sky_positions=sky_at_radius(20.0),
            wavelengths=np.array([15.0]) * u.um,
            nEZ=1.0,
            star_distance=10 * u.pc,
            star_luminosity=1.0,
        )

        self.assertGreater(radiance.value[0, 0], 0)

    def test_local_zodi_mennesson_preserves_existing_model(self):
        """The new default must reproduce the inherited EXOSIMS spectrum."""
        wavelengths = np.array([8.0, 10.0, 15.0]) * u.um
        reference = self.zodi.zodi_intensity_at_location(
            np.array([135.0]) * u.deg,
            np.array([45.0]) * u.deg,
            photon_units=True,
        )[0] * self.zodi.zodi_color_correction_factor(wavelengths, photon_units=True)
        actual = self.zodi.get_local_zodi_spectral_radiance(
            wavelengths, 135 * u.deg, 45 * u.deg
        )
        np.testing.assert_allclose(actual.to_value(reference.unit), reference.value)

    def test_local_zodi_darwinsim_independent_reference(self):
        """Check LIFEsim's 265 K dust and scattered sunlight analytically."""
        from scipy.constants import c as c_si, h as h_si, k as k_si

        wavelength = 10.0e-6
        lon, lat = np.deg2rad([135.0, 45.0])
        thermal = lambda temp: (
            2
            * c_si
            / wavelength**4
            / np.expm1(h_si * c_si / (wavelength * k_si * temp))
            * 1.0e-6  # per metre -> per micrometre
        )
        geometry = np.sqrt(
            np.pi
            / np.arccos(np.cos(lon) * np.cos(lat))
            / (np.sin(lat) ** 2 + (0.6 * (10.0 / 11.0) ** (-0.4) * np.cos(lat)) ** 2)
        )
        expected = (
            4.0e-8
            * geometry
            * (thermal(265) + 0.22 * (0.00465047 / 1.5) ** 2 * thermal(5777))
        )
        actual = self.zodi.get_local_zodi_spectral_radiance(
            np.array([10.0]) * u.um,
            135 * u.deg,
            45 * u.deg,
            model="darwinsim",
        )
        self.assertEqual(actual.shape, (1,))
        np.testing.assert_allclose(
            actual.to_value(u.photon / (u.s * u.m**2 * u.um * u.sr))[0],
            expected,
            rtol=1e-12,
        )

    def test_local_zodi_invalid_model_and_solar_singularity(self):
        """Reject invalid model selections and undefined solar geometry."""
        with self.assertRaisesRegex(ValueError, "model"):
            self.zodi.get_local_zodi_spectral_radiance(
                10.0 * u.um, 135 * u.deg, 45 * u.deg, model="unknown"
            )
        with self.assertRaisesRegex(ValueError, "singular"):
            self.zodi.get_local_zodi_spectral_radiance(
                10.0 * u.um, 0 * u.deg, 0 * u.deg, model="darwinsim"
            )

    def test_invalid_exozodi_level(self):
        """Reject negative exozodiacal dust levels."""
        with self.assertRaises(ValueError):
            self.zodi.get_exozodi_spectral_radiance(
                sky_positions=sky_at_radius(1.0),
                wavelengths=np.array([10.0]) * u.um,
                nEZ=-1.0,
                star_distance=10 * u.pc,
                star_luminosity=1.0,
            )

    def test_inner_radius_scaling(self):
        """Verify the Kennedy inner dust radius scaling."""
        for luminosity in (0.01, 1.0, 4.0, 100.0):
            with self.subTest(luminosity=luminosity):
                expected = 0.034422617777777775 * np.sqrt(luminosity)

                for value in (luminosity, luminosity * u.Lsun):
                    actual = self.zodi.get_exozodi_inner_radius(value)
                    self.assertAlmostEqual(actual.to_value(u.au), expected, places=14)

    def test_exact_dust_boundary(self):
        """Verify the dust-side limit at the inner boundary."""
        distance = 10.0 * u.pc

        for luminosity in (0.01, 1.0, 4.0, 100.0):
            with self.subTest(luminosity=luminosity):
                edge = self.zodi.get_exozodi_inner_radius(luminosity).to_value(
                    u.m
                ) / distance.to_value(u.m)

                radii = edge * np.array([1.0 - 1e-8, 1.0, 1.0 + 1e-8])
                sky = np.column_stack((radii, np.zeros_like(radii))) * u.rad

                rates = self.zodi.get_exozodi_spectral_radiance(
                    sky_positions=sky,
                    wavelengths=np.array([10.0, 12.0]) * u.um,
                    nEZ=1.0,
                    star_distance=distance,
                    star_luminosity=luminosity,
                ).value

                np.testing.assert_array_equal(rates[0], 0.0)
                self.assertTrue(np.all(rates[1:] > 0))
                np.testing.assert_allclose(rates[1], rates[2], rtol=1e-6)

    def test_exozodi_radial_sampling_methods(self):
        """Both grids must preserve the physical dust boundary."""
        arguments = dict(
            wavelengths=np.array([8.0, 12.0]) * u.um,
            nEZ=1.0,
            star_distance=10.0 * u.pc,
            star_luminosity=1.0,
            outer_radius=3e-6 * u.rad,
            n_samples=256,
        )

        inner = self.zodi.get_exozodi_inner_angle(10.0 * u.pc, 1.0)

        for spacing in ("linear", "log"):
            with self.subTest(spacing=spacing):
                radii, intensity = self.zodi.get_exozodi_radial_profile(
                    **arguments, spacing=spacing
                )

                self.assertEqual(intensity.shape, (256, 2))
                self.assertEqual(radii[0], inner)
                self.assertEqual(radii[-1], arguments["outer_radius"])
                self.assertTrue(np.all(intensity.value > 0))

                if spacing == "linear":
                    steps = np.diff(radii.value)
                    np.testing.assert_allclose(steps, steps[0])
                else:
                    ratios = radii.value[1:] / radii.value[:-1]
                    np.testing.assert_allclose(ratios, ratios[0])

    def test_thin_ring_flux_and_fov(self):
        """Check ring units, dust scaling and wavelength-dependent clipping."""
        inner = self.zodi.get_exozodi_inner_angle(10.0 * u.pc, 1.0)

        fov = inner * np.array([0.5, 100.0])

        arguments = dict(
            wavelengths=np.array([8.0, 12.0]) * u.um,
            star_distance=10.0 * u.pc,
            star_luminosity=1.0,
            fov_radii=fov,
            n_rings=256,
        )

        radii, flux = self.zodi.get_exozodi_thin_rings(**arguments, nEZ=1.0)

        _, triple = self.zodi.get_exozodi_thin_rings(**arguments, nEZ=3.0)

        self.assertEqual(radii.shape, (256, 2))
        self.assertEqual(flux.shape, (256, 2))

        self.assertTrue(flux.unit.is_equivalent(u.photon / (u.s * u.m**2 * u.um)))

        np.testing.assert_array_equal(flux[:, 0].value, 0.0)
        self.assertTrue(np.all(flux[:, 1].value > 0))

        np.testing.assert_allclose(triple.value, 3.0 * flux.value, rtol=1e-12)

        self.assertTrue(np.all(radii[:, 1] <= fov[1]))

    def test_mennesson_coordinate_symmetry(self):
        """Mennesson must support signed latitudes and periodic longitudes."""
        wavelengths = np.array([4.0, 10.0, 18.5]) * u.um

        expected = self.zodi.get_local_zodi_spectral_radiance(
            wavelengths, 135 * u.deg, 45 * u.deg, model="mennesson"
        )

        for lon, lat in (
            (135, -45),
            (225, 45),
            (-135, -45),
            (495, 45),
            (585, -45),
        ):
            with self.subTest(lon=lon, lat=lat):
                actual = self.zodi.get_local_zodi_spectral_radiance(
                    wavelengths,
                    lon * u.deg,
                    lat * u.deg,
                    model="mennesson",
                )

                self.assertTrue(np.all(np.isfinite(actual.value)))

                np.testing.assert_allclose(actual.value, expected.value, rtol=1e-12)

    def test_jwst_lookup_and_interpolation(self):
        """Check absolute coordinates, interpolation and cached loading."""
        import tempfile
        from pathlib import Path

        table = (
            np.arange(3, 21)[:, None, None] * 1000.0
            + np.arange(300)[None, :, None] * 2.0
            + np.arange(300)[None, None, :]
        )

        with tempfile.TemporaryDirectory() as folder:

            path = Path(folder) / "jwst.npy"
            np.save(path, table)

            zodi = LIFEZodiacalLight(jwst_local_zodi_path=path, verbose=False)

            args = dict(
                wavelengths=np.array([10, 10.5, 11]) * u.um,
                longitude=135 * u.deg,
                latitude=45 * u.deg,
                model="jwst",
                absolute_longitude=120 * u.deg,
            )

            result = zodi.get_local_zodi_spectral_radiance(**args)

            self.assertTrue(
                result.unit.is_equivalent(u.photon / (u.s * u.m**2 * u.um * u.sr))
            )

            np.testing.assert_allclose(result.value, [10275, 10775, 11275])

            cached = zodi._jwst_local_zodi_table

            args["absolute_longitude"] = 480 * u.deg
            periodic = zodi.get_local_zodi_spectral_radiance(**args)

            np.testing.assert_array_equal(periodic.value, result.value)
            self.assertIs(cached, zodi._jwst_local_zodi_table)

            args["latitude"] = -45 * u.deg
            southern = zodi.get_local_zodi_spectral_radiance(**args)

            np.testing.assert_allclose(southern.value, [10425, 10925, 11425])

            for latitude in (-90, 90):
                args["latitude"] = latitude * u.deg
                pole = zodi.get_local_zodi_spectral_radiance(**args)
                self.assertTrue(np.all(np.isfinite(pole.value)))

    def test_jwst_rejects_unsupported_inputs(self):
        """No silent spectral or observing-geometry extrapolation."""
        args = dict(
            wavelengths=10 * u.um,
            longitude=135 * u.deg,
            latitude=45 * u.deg,
            model="jwst",
            absolute_longitude=120 * u.deg,
        )

        with self.assertRaisesRegex(ValueError, "path"):
            self.zodi.get_local_zodi_spectral_radiance(**args)

        for changes in (
            {"wavelengths": 2 * u.um},
            {"wavelengths": 21 * u.um},
            {"longitude": 90 * u.deg},
            {"absolute_longitude": None},
        ):
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    self.zodi.get_local_zodi_spectral_radiance(**{**args, **changes})
