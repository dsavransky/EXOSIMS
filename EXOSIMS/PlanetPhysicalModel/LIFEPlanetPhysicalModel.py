"""Thermal emission model for LIFE planets."""

import astropy.units as u
import numpy as np
from astropy.constants import c, h, k_B

from EXOSIMS.Prototypes.PlanetPhysicalModel import PlanetPhysicalModel


def blackbody_photons_si(wavelength_m, temperature_k, radius_m, distance_m, **errors):
    """Evaluate the Planck photon flux for prevalidated SI arrays.

    Args:
        wavelength_m (numpy.ndarray): Wavelengths in metres.
        temperature_k (numpy.ndarray): Temperatures in kelvin.
        radius_m (numpy.ndarray): Emitter radii in metres.
        distance_m (numpy.ndarray): Observer distances in metres.
        **errors (str): Additional NumPy floating-point error policies.

    Returns:
        numpy.ndarray: Photon flux density in photon / (s m3).
    """
    hc_over_k = (h * c / k_B).to_value(u.m * u.K)
    speed_of_light = c.to_value(u.m / u.s)

    exponent = hc_over_k / (temperature_k[:, None] * wavelength_m[None, :])

    with np.errstate(over="ignore", **errors):
        return (
            2.0
            * np.pi
            * speed_of_light
            / wavelength_m[None, :] ** 4
            / np.expm1(exponent)
            * (radius_m / distance_m)[:, None] ** 2
        )


class LIFEPlanetPhysicalModel(PlanetPhysicalModel):
    """Planet physical model providing thermal photon spectra.

    Inherited constructor options and attributes are documented in the parent class.

    Args:
        cachedir (str or None):
            Optional cache directory; None selects the EXOSIMS default.
        whichPlanetPhaseFunction (str):
            Inherited reflected-light phase-function selector.
        **specs (dict):
            Configuration passed to the inherited EXOSIMS module.
    """

    @staticmethod
    def get_thermal_spectrum(
        wavelengths,
        temperatures,
        radii,
        distances,
    ):
        """Calculate blackbody photon flux densities at the observer.

        Args:
            wavelengths (astropy.units.Quantity):
                Wavelengths with length units.
            temperatures (astropy.units.Quantity):
                Planet temperatures in K.
            radii (astropy.units.Quantity):
                Planet radii.
            distances (astropy.units.Quantity):
                Observer-to-planet distances.

        Returns:
            astropy.units.Quantity:
                Photon flux densities, shape (n_planets, n_wavelengths), in photon / (s
                m2 um).
        """
        wavelength_m = np.atleast_1d(wavelengths.to_value(u.m))
        temperature_k = np.atleast_1d(temperatures.to_value(u.K))
        radius_m = np.atleast_1d(radii.to_value(u.m))
        distance_m = np.atleast_1d(distances.to_value(u.m))

        for name, values in (
            ("wavelengths", wavelength_m),
            ("temperatures", temperature_k),
            ("radii", radius_m),
            ("distances", distance_m),
        ):
            if values.ndim != 1:
                raise ValueError(f"{name} must be one-dimensional.")

            if not np.all(np.isfinite(values) & (values > 0)):
                raise ValueError(f"{name} must be finite and positive.")

        if wavelength_m.size == 0:
            raise ValueError("At least one wavelength is required.")

        if not (temperature_k.shape == radius_m.shape == distance_m.shape):
            raise ValueError(
                "Temperatures, radii, and distances must " "have matching shapes."
            )

        photons = blackbody_photons_si(
            wavelength_m, temperature_k, radius_m, distance_m
        )

        flux = photons * u.photon / (u.s * u.m**3)

        return flux.to(u.photon / (u.s * u.m**2 * u.um))

    def get_spectrum_from_dmag(
        self,
        wavelengths,
        bin_widths,
        stellar_spectra,
        dMag,
        temperatures,
    ):
        """Generate thermal spectra for hypothetical planets.

        dMag is defined using the band-integrated planet/star
        photon flux ratio, before instrument transmission.

        Temperatures determine the spectral shape. The absolute
        normalization is determined by dMag.

        Returns photon flux densities with shape
        (n_candidates, n_wavelengths).

        Args:
            wavelengths (astropy.units.Quantity):
                Spectral-bin centers in length units.
            bin_widths (astropy.units.Quantity):
                Positive spectral-bin widths in length units.
            stellar_spectra (astropy.units.Quantity):
                Stellar photon spectra, one row per candidate, in photon / (s m2 um).
            dMag (float or array-like):
                Band-integrated planet/star photon-flux contrast in magnitudes.
            temperatures (astropy.units.Quantity):
                Blackbody temperatures in K, scalar or one per candidate.

        Returns:
            astropy.units.Quantity:
                Planetary photon flux densities, shape (n_candidates, n_wavelengths), in
                photon / (s m2 um).
        """
        flux_unit = u.photon / (u.s * u.m**2 * u.um)

        wavelengths = np.atleast_1d(wavelengths.to(u.um))
        widths = np.atleast_1d(bin_widths.to_value(u.um))

        if (
            wavelengths.ndim != 1
            or wavelengths.size == 0
            or widths.shape != wavelengths.shape
            or not np.all(np.isfinite(widths) & (widths > 0))
        ):
            raise ValueError("Invalid spectral bins.")

        stellar_flux = np.atleast_2d(stellar_spectra.to_value(flux_unit))

        if (
            stellar_flux.ndim != 2
            or stellar_flux.shape[1] != wavelengths.size
            or not np.all(np.isfinite(stellar_flux))
            or np.any(stellar_flux < 0)
        ):
            raise ValueError("Invalid stellar spectra.")

        n_candidates = stellar_flux.shape[0]

        contrasts = np.asarray(dMag, dtype=float)
        temperature_k = np.asarray(
            temperatures.to_value(u.K),
            dtype=float,
        )

        if contrasts.ndim == 0:
            contrasts = np.full(n_candidates, contrasts)

        if temperature_k.ndim == 0:
            temperature_k = np.full(
                n_candidates,
                temperature_k,
            )

        if (
            contrasts.shape != (n_candidates,)
            or temperature_k.shape != (n_candidates,)
            or not np.all(np.isfinite(contrasts))
        ):
            raise ValueError("dMag and temperatures must match candidate count.")

        # Arbitrary reference radius and distance.
        # Both cancel during spectral normalization.
        template = self.get_thermal_spectrum(
            wavelengths,
            temperature_k * u.K,
            np.ones(n_candidates) * u.earthRad,
            np.ones(n_candidates) * u.pc,
        ).to_value(flux_unit)

        stellar_band_flux = np.sum(
            stellar_flux * widths[None, :],
            axis=1,
        )

        template_band_flux = np.sum(
            template * widths[None, :],
            axis=1,
        )

        if (
            not np.all(np.isfinite(stellar_band_flux))
            or not np.all(np.isfinite(template_band_flux))
            or np.any(stellar_band_flux <= 0)
            or np.any(template_band_flux <= 0)
        ):
            raise ValueError("Band-integrated flux must be positive.")

        planet_band_flux = stellar_band_flux * 10.0 ** (-0.4 * contrasts)

        if not np.all(np.isfinite(planet_band_flux)):
            raise ValueError("Invalid planetary band flux.")

        normalized_template = template / template_band_flux[:, None]

        return normalized_template * planet_band_flux[:, None] * flux_unit
