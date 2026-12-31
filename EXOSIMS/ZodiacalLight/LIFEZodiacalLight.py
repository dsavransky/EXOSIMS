"""Zodiacal-light source models for the LIFE mid-infrared interferometer."""

from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.constants import c, h, k_B
from astropy.time import Time

from EXOSIMS.ZodiacalLight.Mennesson import Mennesson

KENNEDY_TEMPERATURE_1AU_K = 278.3
KENNEDY_SUBLIMATION_TEMPERATURE_K = 1500.0


def _positive_distance(star_distance):
    """Require a finite positive scalar stellar distance.

    Args:
        star_distance (astropy.units.Quantity): Stellar distance.

    Returns:
        float: Distance in metres.
    """
    distance = star_distance.to_value(u.m)
    if np.ndim(distance) != 0 or not np.isfinite(distance) or distance <= 0:
        raise ValueError("star_distance must be finite and positive.")
    return distance


def _positive_wavelengths(wavelengths):
    """Validate spectral-bin centres after the caller checks their type.

    Args:
        wavelengths (astropy.units.Quantity): Scalar or 1D wavelengths.

    Returns:
        astropy.units.Quantity: Nonempty 1D positive wavelengths in metres.
    """
    wavelength = np.atleast_1d(wavelengths.to(u.m))
    if (
        wavelength.ndim != 1
        or wavelength.size == 0
        or not np.all(np.isfinite(wavelength.value))
        or np.any(wavelength.value <= 0)
    ):
        raise ValueError("wavelengths must be finite and positive.")
    return wavelength


def _planck_photons(wavelength, temperature):
    """Evaluate Planck photon spectral radiance with broadcast-compatible inputs.

    Args:
        wavelength (astropy.units.Quantity): Wavelengths in length units.
        temperature (astropy.units.Quantity): Blackbody temperatures in K.

    Returns:
        astropy.units.Quantity: Photon spectral radiance per unit wavelength.
    """
    exponent = (h * c / (wavelength * k_B * temperature)).decompose().value
    with np.errstate(over="ignore"):
        return 2.0 * c * u.photon / (wavelength**4 * u.sr * np.expm1(exponent))


class LIFEZodiacalLight(Mennesson):
    """LIFE zodiacal-light model extending Mennesson.

    Inherits the local-zodiacal-light methods and exozodi-level
    distribution from Mennesson.

    Adds the face-on, axisymmetric thermal exozodi prescription
    of Kennedy et al. (2015).

    Inherited constructor options and attributes are documented in the parent class.

    Args:
        *args (tuple):
            Positional arguments passed to the inherited constructor.
        jwst_local_zodi_path (str or pathlib.Path or None):
            Optional offline JWST radiance-table file.
        **specs (dict):
            Configuration passed to the inherited EXOSIMS module.

    Attributes:
        jwst_local_zodi_path (str or None):
            Expanded lookup-table path.
        _jwst_local_zodi_table (numpy.ndarray or None):
            Lazily loaded, read-only spectral radiance table.
    """

    def __init__(self, *args, jwst_local_zodi_path=None, **specs):
        """Initialize the optional, offline JWST lookup table.

        Args:
            *args (tuple):
                Positional arguments passed to the inherited constructor.
            jwst_local_zodi_path (str or pathlib.Path or None):
                Optional offline JWST radiance-table file.
            **specs (dict):
                Configuration passed to the inherited EXOSIMS module.
        """
        super().__init__(*args, **specs)

        self.jwst_local_zodi_path = (
            None
            if jwst_local_zodi_path is None
            else str(Path(jwst_local_zodi_path).expanduser())
        )

        self._jwst_local_zodi_table = None
        self._outspec["jwst_local_zodi_path"] = self.jwst_local_zodi_path

    def _load_jwst_local_zodi_table(self):
        """Load and cache a canonical wavelength/longitude/latitude table.

        Returns:
            numpy.ndarray:
                Read-only radiance table of shape (18, 300, 300).
        """
        if self._jwst_local_zodi_table is None:

            if self.jwst_local_zodi_path is None:
                raise ValueError("JWST requires jwst_local_zodi_path.")

            data = np.load(self.jwst_local_zodi_path, allow_pickle=False)

            if (
                data.shape != (18, 300, 300)
                or not np.issubdtype(data.dtype, np.floating)
                or not np.all(np.isfinite(data))
                or np.any(data < 0)
            ):
                raise ValueError("Invalid JWST local-zodi lookup table.")

            data.setflags(write=False)
            self._jwst_local_zodi_table = data

        return self._jwst_local_zodi_table

    @staticmethod
    def get_life_local_zodi_coordinates(
        Obs,
        TL,
        sInd: int,
        currentTimeAbs: Time,
    ) -> tuple[u.Quantity, u.Quantity]:
        """Calculate local-zodi coordinates at a specified mission time.

        Args:
            Obs (Observatory):
                Initialized observatory providing heliocentric positions.
            TL (TargetList):
                Initialized target list providing propagated stellar positions.
            sInd (int):
                Index of the observed target star.
            currentTimeAbs (astropy.time.Time):
                Single absolute observation time.

        Returns:
            tuple[astropy.units.Quantity, astropy.units.Quantity]:
                Signed solar-relative ecliptic longitude in [-180, 180)
                degrees and signed ecliptic latitude in [-90, 90] degrees.

        Notes:
            Uses the same heliocentric position interfaces as Stark.fZ.
            Coordinates remain signed; individual radiance models apply
            their own symmetry conventions.
        """
        if (
            not isinstance(sInd, (int, np.integer))
            or isinstance(sInd, (bool, np.bool_))
            or sInd < 0
            or sInd >= TL.nStars
        ):
            raise ValueError("sInd must identify a valid target star.")

        if not isinstance(currentTimeAbs, Time):
            raise TypeError("currentTimeAbs must be an Astropy Time.")

        if currentTimeAbs.size != 1 or not np.all(np.isfinite(currentTimeAbs.mjd)):
            raise ValueError("Specify one finite observation time.")

        time = currentTimeAbs.reshape(1)

        r_obs = Obs.orbit(time, eclip=True).to_value(u.AU)

        r_star = TL.starprop(
            np.array([sInd], dtype=int),
            time,
            eclip=True,
        ).to_value(u.AU)

        if (
            r_obs.shape != (1, 3)
            or r_star.shape != (1, 3)
            or not np.all(np.isfinite(r_obs))
            or not np.all(np.isfinite(r_star))
        ):
            raise ValueError("Expected finite heliocentric position vectors.")

        r_obs = r_obs[0]
        r_los = r_star[0] - r_obs

        if np.hypot(r_obs[0], r_obs[1]) == 0:
            raise ValueError("Solar-relative longitude is undefined.")

        if np.linalg.norm(r_los) == 0:
            raise ValueError("Target line of sight is undefined.")

        sun_longitude = np.arctan2(-r_obs[1], -r_obs[0])

        target_longitude = np.arctan2(r_los[1], r_los[0])

        relative_longitude = (target_longitude - sun_longitude + np.pi) % (
            2.0 * np.pi
        ) - np.pi

        latitude = np.arctan2(
            r_los[2],
            np.hypot(r_los[0], r_los[1]),
        )

        return (
            (relative_longitude * u.rad).to(u.deg),
            (latitude * u.rad).to(u.deg),
        )

    def get_local_zodi_spectral_radiance(
        self,
        wavelengths: u.Quantity,
        longitude: u.Quantity,
        latitude: u.Quantity,
        model: str = "mennesson",
        *,
        absolute_longitude: u.Quantity | None = None,
    ) -> u.Quantity:
        """Local-zodiacal photon spectral radiance at the observer.

        The default reproduces the inherited EXOSIMS Mennesson/Leinert
        model. The optional ``darwinsim`` model reproduces LIFEsim's
        265 K dust + scattered-sunlight prescription, including its
        wavelength-dependent ecliptic geometry factor. Unlike the
        reference LIFEsim code, longitude is passed explicitly.

        The optional JWST model uses a canonical offline table of
        photon spectral radiance per micrometre. Its absolute
        ecliptic longitude must be supplied separately from the
        solar-relative longitude. The table represents the static
        minimum-background +/-135 degree observing strategy.
        Spatial lookup follows the original nearest-pixel convention.

        Args:
            wavelengths (astropy.units.Quantity):
                Spectral-bin centers in length units.
            longitude (astropy.units.Quantity):
                Solar-relative ecliptic longitude.
            latitude (astropy.units.Quantity):
                Ecliptic latitude.
            model (str):
                Mennesson, darwinsim or jwst model selector (lower-case names).
            absolute_longitude (astropy.units.Quantity or None):
                Absolute ecliptic longitude required for the JWST table.

        Returns:
            astropy.units.Quantity:
                Local foreground Photon spectral radiance in photon / (s m2 um sr).
        """
        if model not in ("mennesson", "darwinsim", "jwst"):
            raise ValueError("Unknown local-zodi model.")
        if not all(
            isinstance(value, u.Quantity)
            for value in (wavelengths, longitude, latitude)
        ):
            raise TypeError("wavelengths, longitude, and latitude need units.")

        wavelength = _positive_wavelengths(wavelengths)

        lon = np.asarray(longitude.to_value(u.rad))
        lat = np.asarray(latitude.to_value(u.rad))
        if lon.ndim != 0 or lat.ndim != 0:
            raise ValueError("Local-zodi longitude and latitude must be scalar.")
        if not np.isfinite(lon) or not np.isfinite(lat):
            raise ValueError("Local-zodi coordinates must be finite.")

        radiance_unit = u.photon / (u.s * u.m**2 * u.um * u.sr)
        if abs(lat) > np.pi / 2:
            raise ValueError("ecliptic latitude must be within [-90, 90] deg.")

        if model == "jwst":
            # The static JWST table represents the lower-background
            # observing opportunity at relative longitude +/-135 deg.
            relative_lon = abs((longitude.to_value(u.deg) + 180) % 360 - 180)

            if not np.isclose(relative_lon, 135, rtol=0, atol=1e-8):
                raise ValueError(
                    "The JWST table supports only the +/-135 deg strategy."
                )

            if not isinstance(absolute_longitude, u.Quantity):
                raise ValueError("JWST requires absolute ecliptic longitude.")

            absolute_lon = np.asarray(absolute_longitude.to_value(u.deg))

            if absolute_lon.ndim != 0 or not np.isfinite(absolute_lon):
                raise ValueError("Invalid absolute ecliptic longitude.")

            wl_um = np.atleast_1d(wavelengths.to_value(u.um))

            if np.any(wl_um < 3 - 1e-12) or np.any(wl_um > 20 + 1e-12):
                raise ValueError("JWST lookup wavelengths must be between 3 and 20 um.")

            ilon = int(np.rint(299 * (absolute_lon % 360) / 360))

            ilat = int(
                np.clip(
                    np.rint(150 - 299 * latitude.to_value(u.deg) / 180),
                    0,
                    299,
                )
            )

            table = self._load_jwst_local_zodi_table()

            # Canonical table values are already expressed per um.
            values = np.interp(
                np.clip(wl_um, 3, 20),
                np.arange(3, 21),
                table[:, ilon, ilat],
            )

            return values * radiance_unit

        if model == "mennesson":
            # Leinert Table 17 covers solar-relative longitude
            # 0--180 degrees and absolute latitude 0--90 degrees.
            folded_lon = abs((longitude.to_value(u.deg) + 180.0) % 360.0 - 180.0)
            folded_lat = abs(latitude.to_value(u.deg))

            reference = self.zodi_intensity_at_location(
                np.atleast_1d(folded_lon) * u.deg,
                np.atleast_1d(folded_lat) * u.deg,
                photon_units=True,
            )
            color = self.zodi_color_correction_factor(wavelength, photon_units=True)
            return (reference[0] * color).to(radiance_unit)

        # LIFEsim pn_localzodi.py: elongation angle and dust scale height.
        cos_elongation = np.clip(np.cos(lon) * np.cos(lat), -1.0, 1.0)
        elongation = np.arccos(cos_elongation)
        if elongation <= 0:
            raise ValueError("Darwinsim is singular toward the Sun.")

        lambda_ratio = wavelength.to_value(u.um) / 11.0
        geometry_denominator = (
            np.sin(lat) ** 2 + (0.6 * lambda_ratio ** (-0.4) * np.cos(lat)) ** 2
        )
        geometry = np.sqrt(np.pi / elongation / geometry_denominator)

        thermal = _planck_photons(wavelength, 265.0 * u.K).to(radiance_unit)
        scattered = (
            0.22
            * (0.00465047 / 1.5) ** 2
            * _planck_photons(wavelength, 5777.0 * u.K).to(radiance_unit)
        )
        return (4.0e-8 * geometry * (thermal + scattered)).to(radiance_unit)

    @staticmethod
    def get_exozodi_inner_radius(
        star_luminosity: float | u.Quantity,
    ) -> u.Quantity:
        """Return the Kennedy model's inner dust radius in AU.

        Args:
            star_luminosity (float or astropy.units.Quantity):
                Stellar luminosity in solar luminosities.

        Returns:
            astropy.units.Quantity:
                Inner dust radius in AU.
        """
        luminosity = (
            float(star_luminosity.to_value(u.Lsun))
            if isinstance(star_luminosity, u.Quantity)
            else float(star_luminosity)
        )

        if not np.isfinite(luminosity) or luminosity <= 0:
            raise ValueError("star_luminosity must be positive.")

        return (
            (KENNEDY_TEMPERATURE_1AU_K / KENNEDY_SUBLIMATION_TEMPERATURE_K) ** 2
            * np.sqrt(luminosity)
            * u.au
        )

    def get_exozodi_inner_angle(self, star_distance, star_luminosity):
        """Return the angular dust sublimation radius.

        Args:
            star_distance (astropy.units.Quantity):
                Distance to the target star.
            star_luminosity (float or astropy.units.Quantity):
                Stellar luminosity in solar luminosities.

        Returns:
            astropy.units.Quantity:
                Inner angular dust radius in radians.
        """
        distance = _positive_distance(star_distance)

        radius = self.get_exozodi_inner_radius(star_luminosity)

        return radius.to_value(u.m) / distance * u.rad

    def get_exozodi_reference_intensity(
        self,
        wavelengths,
        bin_widths,
        star_distance,
        star_luminosity,
    ):
        """Calculate the band-integrated thermal exozodi reference intensity.

        The reference is evaluated at 1 AU for a face-on, one-zodi
        disk using the existing Kennedy thermal emission model.

        Args:
            wavelengths (astropy.units.Quantity):
                One-dimensional spectral-bin centers.
            bin_widths (astropy.units.Quantity):
                Positive spectral-bin widths.
            star_distance (astropy.units.Quantity):
                Distance to the host star.
            star_luminosity (float or astropy.units.Quantity):
                Stellar luminosity in solar luminosities.

        Returns:
            astropy.units.Quantity:
                Reference photon surface brightness in photon / (s m2 arcsec2).

        Notes:
            This reference preserves the conventional EXOSIMS JEZ0
            interface. It is not a normalization of the full LIFE dust
            disk and must not be scaled by inverse-square orbital distance.
        """
        if not isinstance(wavelengths, u.Quantity):
            raise TypeError("wavelengths must be an Astropy Quantity.")

        if not isinstance(bin_widths, u.Quantity):
            raise TypeError("bin_widths must be an Astropy Quantity.")

        widths = bin_widths.to(u.um)

        if (
            wavelengths.ndim != 1
            or wavelengths.size == 0
            or widths.shape != wavelengths.shape
            or not np.all(np.isfinite(widths.value))
            or np.any(widths.value <= 0)
        ):
            raise ValueError("Invalid spectral bins or bin widths.")

        theta = (1 * u.au / star_distance).decompose().value
        sky_positions = np.array([[theta, 0.0]]) * u.rad

        radiance = self.get_exozodi_spectral_radiance(
            sky_positions=sky_positions,
            wavelengths=wavelengths,
            nEZ=1.0,
            star_distance=star_distance,
            star_luminosity=star_luminosity,
        )

        return np.sum(radiance[0] * widths).to(u.photon / (u.s * u.m**2 * u.arcsec**2))

    def get_exozodi_radial_profile(
        self,
        wavelengths,
        nEZ,
        star_distance,
        star_luminosity,
        outer_radius,
        n_samples,
        spacing="linear",
    ):
        """Return a boundary-aligned Kennedy radial brightness profile.

        Args:
            wavelengths (astropy.units.Quantity):
                Spectral-bin centers in length units.
            nEZ (float):
                Exozodiacal dust level in zodis.
            star_distance (astropy.units.Quantity):
                Distance to the target star.
            star_luminosity (float or astropy.units.Quantity):
                Stellar luminosity in solar luminosities.
            outer_radius (astropy.units.Quantity):
                Outer angular integration radius.
            n_samples (int):
                Number of radial samples, at least three.
            spacing (str):
                Linear or logarithmic spacing (linear or log).

        Returns:
            tuple[astropy.units.Quantity, astropy.units.Quantity]:
                Radial angles in radians and radial spectral radiance in photon / (s m2
                um sr); empty arrays if outside the dust disk.
        """
        if spacing not in ("linear", "log"):
            raise ValueError("Invalid radial spacing.")

        if (
            not isinstance(n_samples, (int, np.integer))
            or isinstance(n_samples, (bool, np.bool_))
            or n_samples < 3
        ):
            raise ValueError("n_samples must be an integer >= 3.")

        inner = self.get_exozodi_inner_angle(star_distance, star_luminosity).to_value(
            u.rad
        )

        outer = outer_radius.to_value(u.rad)

        if np.ndim(outer) != 0 or not np.isfinite(outer) or outer <= 0:
            raise ValueError("Invalid outer_radius.")

        empty = inner >= outer

        if empty:
            radii = np.array([0.0])
        elif spacing == "linear":
            radii = np.linspace(inner, outer, n_samples)
        else:
            radii = np.geomspace(inner, outer, n_samples)

        sky = np.column_stack((radii, np.zeros_like(radii))) * u.rad

        intensity = self.get_exozodi_spectral_radiance(
            sky_positions=sky,
            wavelengths=wavelengths,
            nEZ=nEZ,
            star_distance=star_distance,
            star_luminosity=star_luminosity,
        )

        if empty:
            return radii[:0] * u.rad, intensity[:0]

        return radii * u.rad, intensity

    def get_exozodi_thin_rings(
        self,
        wavelengths,
        nEZ,
        star_distance,
        star_luminosity,
        fov_radii,
        n_rings,
    ):
        """Approximate Kennedy emission with logarithmic thin rings.

        Args:
            wavelengths (astropy.units.Quantity):
                Spectral-bin centers in length units.
            nEZ (float):
                Exozodiacal dust level in zodis.
            star_distance (astropy.units.Quantity):
                Distance to the target star.
            star_luminosity (float or astropy.units.Quantity):
                Stellar luminosity in solar luminosities.
            fov_radii (astropy.units.Quantity):
                Angular field-of-view radii, one per wavelength.
            n_rings (int):
                Number of logarithmic radial rings, at least three.

        Returns:
            tuple[astropy.units.Quantity, astropy.units.Quantity]:
                Angular radii and integrated ring flux densities in photon / (s m2 um),
                both shape (n_rings, n_wavelengths), or empty when no dust is visible.
        """
        if (
            not isinstance(n_rings, (int, np.integer))
            or isinstance(n_rings, (bool, np.bool_))
            or n_rings < 3
        ):
            raise ValueError("n_rings must be an integer >= 3.")

        fov = np.atleast_1d(fov_radii.to_value(u.rad))

        if (
            fov.shape != np.atleast_1d(wavelengths.value).shape
            or not np.all(np.isfinite(fov))
            or np.any(fov <= 0)
        ):
            raise ValueError("Invalid FoV radii.")

        inner = self.get_exozodi_inner_angle(star_distance, star_luminosity).to_value(
            u.rad
        )

        flux_unit = u.photon / (u.s * u.m**2 * u.um)

        def radiance(radii):
            """Evaluate the dust radiance at radial positions.

            Args:
                radii (numpy.ndarray):
                    Numerical radial angular positions in radians.

            Returns:
                numpy.ndarray:
                    Spectral radiance values in photon / (s m2 um sr).
            """
            sky = np.column_stack((radii, np.zeros_like(radii))) * u.rad

            return self.get_exozodi_spectral_radiance(
                sky_positions=sky,
                wavelengths=wavelengths,
                nEZ=nEZ,
                star_distance=star_distance,
                star_luminosity=star_luminosity,
            ).to_value(flux_unit / u.sr)

        if inner >= fov.max():
            radiance(np.array([0.0]))

            return (
                np.empty((0, fov.size)) * u.rad,
                np.empty((0, fov.size)) * flux_unit,
            )

        edges = np.geomspace(inner, fov.max(), n_rings + 1)
        centres = np.sqrt(edges[:-1] * edges[1:])
        intensity = radiance(centres)

        lo = edges[:-1, None]
        hi = np.maximum(lo, np.minimum(edges[1:, None], fov[None, :]))

        radii = np.sqrt(lo * hi)

        index = np.clip(
            np.searchsorted(edges, fov, side="left") - 1,
            0,
            n_rings - 1,
        )

        column = np.arange(fov.size)

        intensity[index, column] = np.diag(radiance(radii[index, column]))

        fluxes = np.pi * (hi**2 - lo**2) * intensity

        radii = np.where(hi > lo, radii, 0.0)

        return radii * u.rad, fluxes * flux_unit

    def get_exozodi_spectral_radiance(
        self,
        sky_positions: u.Quantity,
        wavelengths: u.Quantity,
        nEZ: float,
        star_distance: u.Quantity,
        star_luminosity: float | u.Quantity,
    ) -> u.Quantity:
        """Calculate the thermal radiance of a face-on exozodiacal disk.

        Args:
            sky_positions (astropy.units.Quantity):
                Sky-plane angular offsets, shape (n_sky, 2).
            wavelengths (astropy.units.Quantity):
                Spectral-bin centers in length units.
            nEZ (float):
                Exozodiacal dust level in zodis.
            star_distance (astropy.units.Quantity):
                Distance to the target star.
            star_luminosity (float or astropy.units.Quantity):
                Stellar luminosity in solar luminosities.

        Returns:
            astropy.units.Quantity:
                Thermal spectral radiance, shape (n_sky, n_wavelengths), in photon / (s
                m2 um sr).

        Notes:
            The disk is assumed to be face-on and axisymmetric.
            The model includes the Kennedy et al. inner dust edge.
            There is no additional outer-temperature cutoff.
            Field-of-view attenuation is handled by OpticalSystem.
        """
        radiance_unit = u.photon / (u.s * u.m**2 * u.um * u.sr)

        if not isinstance(sky_positions, u.Quantity):
            raise TypeError("sky_positions must be an Astropy Quantity.")

        if not isinstance(wavelengths, u.Quantity):
            raise TypeError("wavelengths must be an Astropy Quantity.")

        if not isinstance(star_distance, u.Quantity):
            raise TypeError("star_distance must be an Astropy Quantity.")

        theta = np.asarray(sky_positions.to_value(u.rad))
        if theta.ndim == 1:
            theta = theta[None, :]

        if (
            theta.ndim != 2
            or theta.shape[1] != 2
            or theta.shape[0] == 0
            or not np.all(np.isfinite(theta))
        ):
            raise ValueError("sky_positions must have shape (n_sky, 2).")

        wavelength_m = _positive_wavelengths(wavelengths)

        distance_m = _positive_distance(star_distance)

        if isinstance(star_luminosity, u.Quantity):
            luminosity = float(star_luminosity.to_value(u.Lsun))
        else:
            luminosity = float(star_luminosity)

        zodi_level = float(nEZ)

        if not np.isfinite(luminosity) or luminosity <= 0:
            raise ValueError("star_luminosity must be positive.")

        if not np.isfinite(zodi_level) or zodi_level < 0:
            raise ValueError("nEZ must be non-negative.")

        # Projected physical distance from the star in AU.
        angular_radius = np.linalg.norm(theta, axis=1)
        radius_au = angular_radius * distance_m / u.au.to(u.m)

        # Kennedy et al. (2015) radial model.
        alpha = 0.34
        sigma_zero = 7.11889e-8
        reference_radius_au = np.sqrt(luminosity)
        inner_radius = self.get_exozodi_inner_radius(luminosity)
        inner_radius_au = inner_radius.to_value(u.au)

        # Compare angular radii directly to evaluate the dust-side
        # limit consistently at the integration boundary.
        inner_angle = inner_radius.to_value(u.m) / distance_m
        valid = angular_radius >= inner_angle

        # Avoid division by zero at the star's position.
        safe_radius_au = np.maximum(radius_au, inner_radius_au)

        # Dust temperature in K.
        temperature = (
            KENNEDY_TEMPERATURE_1AU_K * luminosity**0.25 / np.sqrt(safe_radius_au)
        ) * u.K

        # Dimensionless dust surface density / optical depth.
        sigma = (
            sigma_zero * zodi_level * (safe_radius_au / reference_radius_au) ** (-alpha)
        )

        blackbody = _planck_photons(wavelength_m[None, :], temperature[:, None])

        radiance = np.where(valid, sigma, 0.0)[:, None] * blackbody

        return radiance.to(radiance_unit)
