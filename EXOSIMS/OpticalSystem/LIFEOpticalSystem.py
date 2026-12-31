"""Optical system model for the LIFE nulling interferometer."""

import astropy.units as u
import numpy as np
from astropy.coordinates import BarycentricMeanEcliptic
from scipy.optimize import brentq
from scipy.special import j0, j1
from synphot import Observation, SpectralElement
from synphot.models import Box1D, Gaussian1D

from EXOSIMS.Prototypes.OpticalSystem import OpticalSystem

_COMBINER_PHASES = (
    (0.0, np.pi / 2, np.pi, 3 * np.pi / 2),
    (0.0, 3 * np.pi / 2, np.pi, np.pi / 2),
)


class LIFEOpticalSystem(OpticalSystem):
    """LIFE mid-infrared nulling interferometer optical system.

    Inherited constructor options and attributes are documented in the parent class.

    Args:
        obscurFac (float):
            Fraction of the primary aperture obscured.
        shapeFac (float):
            Primary aperture shape factor.
        pupilDiam (float):
            Single collector pupil diameter in metres.
        intCutoff (float):
            Maximum integration time in days.
        scienceInstruments (list[dict]):
            Science instrument definitions.
        QE (float):
            Default detector quantum efficiency.
        optics (float):
            Default science-instrument optical transmission.
        FoV (float):
            Inherited instrument half field of view in arcseconds.
        pixelNumber (float):
            Default detector pixels across one axis.
        pixelSize (float):
            Detector pixel pitch in metres.
        pixelScale (float):
            Pixel angular scale in arcseconds.
        sread (float):
            Default inherited read-noise parameter.
        idark (float):
            Default dark current in electrons per pixel per second.
        texp (float):
            Default exposure duration in seconds.
        Rs (float):
            Default nominal spectral resolving power.
        lenslSamp (float):
            Default lenslet sampling.
        starlightSuppressionSystems (list[dict]):
            Starlight suppression system definitions.
        lam (float):
            Default central wavelength in nm.
        BW (float):
            Default fractional bandwidth.
        occ_trans (float):
            Inherited default starlight-suppression transmission.
        core_thruput (float):
            Inherited default core throughput.
        core_contrast (float):
            Inherited default core contrast.
        contrast_floor (float or None):
            Inherited optional absolute contrast floor.
        core_platescale (float or None):
            Inherited default core plate scale.
        core_platescale_units (str or None):
            Inherited optional core plate-scale units.
        input_angle_units (str or None):
            Default units for angular input tables.
        ohTime (float):
            Default observation overhead in days.
        observingModes (list[dict] or None):
            Observing-mode definitions including LIFE options.
        SNR (float):
            Default required signal-to-noise ratio.
        timeMultiplier (float):
            Inherited observing-mode time multiplier.
        IWA (float):
            Inherited default inner working angle.
        OWA (float):
            Inherited default outer working angle.
        stabilityFact (float):
            Inherited stability factor.
        cachedir (str or None):
            Optional cache directory; None selects the EXOSIMS default.
        koAngles_Sun (list[float]):
            Sun keepout angle bounds in degrees.
        koAngles_Earth (list[float]):
            Earth keepout angle bounds in degrees.
        koAngles_Moon (list[float]):
            Moon keepout angle bounds in degrees.
        koAngles_Small (list[float]):
            Other-body keepout angle bounds in degrees.
        binaryleakfilepath (str or None):
            Optional inherited binary leakage file.
        texp_flag (bool):
            Inherited exposure-time calculation option.
        bandpass_model (str):
            Default instrument bandpass model.
        bandpass_step (float):
            Default box-bandpass sample step in nm.
        use_core_thruput_for_ez (bool):
            Inherited exozodi throughput option.
        csv_angsep_colname (str):
            Default angular separation column in CSV inputs.
        **specs (dict):
            Configuration passed to the inherited EXOSIMS module.

    Attributes:
        life_rate_provider (callable):
            Externally attached provider of candidate-by-channel signal, variance
            and optional systematic rates.
        observingModes (list):
            Parsed observing modes including LIFE spectral and background options.
        allowed_observingMode_kws (list):
            Recognized observing-mode configuration keys.
    """

    @property
    def total_collecting_area(self) -> u.Quantity:
        """Return the combined collecting area of four LIFE collectors.

        Returns:
            astropy.units.Quantity:
                Combined collecting area of four collectors.
        """
        return 4.0 * self.pupilArea

    # ================================================================
    # Stage 0 — Initialization
    # ================================================================
    # Configure the LIFE instrument and initialize EXOSIMS interfaces.

    @staticmethod
    def get_life_local_zodi_method(mode, background):
        """Resolve local-zodi integration independently of exozodi.

        Args:
            mode (dict):
                EXOSIMS observing-mode configuration.
            background (str):
                Configured background integration family.

        Returns:
            str:
                Local-zodi method: grid, hankel_linear or analytic.
        """
        method = mode.get(
            "LIFE_local_zodi_method",
            "grid" if background == "grid" else "hankel_linear",
        )

        if method not in ("grid", "hankel_linear", "analytic"):
            raise ValueError("Invalid LIFE_local_zodi_method.")

        if method != "grid" and (
            mode.get("LIFE_fov_boundary", "square") != "circle"
            or mode.get("LIFE_fov_taper", "none") != "none"
        ):
            raise ValueError(
                "Hankel and analytical local zodi require " "an untapered circular FoV."
            )

        return method

    @staticmethod
    def get_life_background_configuration(mode):
        """Resolve integration settings while preserving legacy defaults.

        Args:
            mode (dict):
                EXOSIMS observing-mode configuration.

        Returns:
            tuple[str, str, int, int]:
                Background family, exozodi method, local radial sample count and exozodi
                sample count.
        """
        method = mode.get("LIFE_exozodi_method")

        background = mode.get(
            "LIFE_background_method",
            "grid" if method in (None, "grid") else "fourier",
        )

        if background not in ("grid", "fourier"):
            raise ValueError("Invalid LIFE_background_method.")

        if method is None:
            method = "grid" if background == "grid" else "hankel_linear"

        if method not in (
            "grid",
            "hankel_linear",
            "hankel_log",
            "thin_rings",
        ):
            raise ValueError("Invalid LIFE_exozodi_method.")

        if (background == "grid") != (method == "grid"):
            raise ValueError("Incompatible background and exozodi methods.")

        if background == "fourier" and (
            mode.get("LIFE_fov_boundary", "square") != "circle"
            or mode.get("LIFE_fov_taper", "none") != "none"
        ):
            raise ValueError("Fourier integration requires an untapered circular FoV.")

        local_samples = mode.get("LIFE_radial_samples", 8193)

        ez_samples = mode.get(
            "LIFE_exozodi_samples",
            256 if method in ("hankel_log", "thin_rings") else local_samples,
        )

        for name, value in (
            ("LIFE_radial_samples", local_samples),
            ("LIFE_exozodi_samples", ez_samples),
        ):
            if (
                not isinstance(value, (int, np.integer))
                or isinstance(value, (bool, np.bool_))
                or value < 3
            ):
                raise ValueError(f"{name} must be an integer >= 3.")

        LIFEOpticalSystem.get_life_local_zodi_method(mode, background)

        return background, method, int(local_samples), int(ez_samples)

    def populate_observingModes(self, observingModes):
        """Helper method to parse input observingMode dictionaries and assign default
        values, as needed. Also creates the allowed_observingMode_kws attribute.

        Args:
            observingModes (list):
                List of observingMode dicts.

        """

        self.observingModes = observingModes
        self._outspec["observingModes"] = []
        for nmode, mode in enumerate(self.observingModes):
            assert isinstance(mode, dict), "Observing modes must be defined as dicts."
            assert (
                "instName" in mode and "systName" in mode
            ), "All observing modes must have keys 'instName' and 'systName'."
            assert np.any(
                [mode["instName"] == inst["name"] for inst in self.scienceInstruments]
            ), f"The mode's instrument name {mode['instName']} does not exist."
            assert np.any(
                [
                    mode["systName"] == syst["name"]
                    for syst in self.starlightSuppressionSystems
                ]
            ), f"The mode's system name {mode['systName']} does not exist."
            self._outspec["observingModes"].append(mode.copy())

            # loading mode specifications
            mode["SNR"] = float(mode.get("SNR", self.default_vals["SNR"]))
            mode["timeMultiplier"] = float(
                mode.get("timeMultiplier", self.default_vals["timeMultiplier"])
            )
            mode["detectionMode"] = mode.get("detectionMode", False)
            mode["inst"] = [
                inst
                for inst in self.scienceInstruments
                if inst["name"] == mode["instName"]
            ][0]
            mode["syst"] = [
                syst
                for syst in self.starlightSuppressionSystems
                if syst["name"] == mode["systName"]
            ][0]
            # LIFE-specific field-of-view model.
            mode["LIFE_fov_taper"] = mode.get("LIFE_fov_taper", "none")

            if mode["LIFE_fov_taper"] not in ("none", "gaussian"):
                raise ValueError("LIFE_fov_taper must be 'none' or 'gaussian'.")

            # Domain for integrating diffuse emission; distinct from the
            # single-collector Gaussian transmission taper.
            mode["LIFE_fov_boundary"] = mode.get("LIFE_fov_boundary", "square")
            if mode["LIFE_fov_boundary"] not in ("square", "circle"):
                raise ValueError("LIFE_fov_boundary must be 'square' or 'circle'.")

            # Source selection belongs to ZodiacalLight; recording it here
            # makes this optional keyword valid in EXOSIMS observing modes.
            mode["LIFE_local_zodi_model"] = mode.get(
                "LIFE_local_zodi_model", "mennesson"
            )
            if mode["LIFE_local_zodi_model"] not in ("mennesson", "darwinsim", "jwst"):
                raise ValueError(
                    "LIFE_local_zodi_model must be 'mennesson', 'darwinsim', or 'jwst'."
                )

            self.get_life_background_configuration(mode)

            # start tracking allowed keywords

            self.allowed_observingMode_kws = [
                "instName",
                "systName",
                "SNR",
                "timeMultiplier",
                "detectionMode",
                "lam",
                "deltaLam",
                "BW",
                "LIFE_lambda_min",
                "LIFE_lambda_max",
                "LIFE_fov_taper",
                "LIFE_fov_boundary",
                "LIFE_local_zodi_model",
                "LIFE_local_zodi_method",
                "LIFE_background_method",
                "LIFE_radial_samples",
                "LIFE_exozodi_method",
                "LIFE_exozodi_samples",
                "bandpass_model",
                "bandpass_step",
            ]

            # Configure wavelength range.
            # LIFE-specific limits take precedence over standard EXOSIMS
            # central wavelength and bandwidth parameters.
            has_life_min = "LIFE_lambda_min" in mode
            has_life_max = "LIFE_lambda_max" in mode

            if has_life_min != has_life_max:
                raise ValueError(
                    "LIFE_lambda_min and LIFE_lambda_max " "must be specified together."
                )

            if has_life_min:
                # JSON wavelength limits are specified in nanometres.
                try:
                    lam_min = float(mode["LIFE_lambda_min"])
                    lam_max = float(mode["LIFE_lambda_max"])
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        "LIFE wavelength limits must be numeric "
                        "values in nanometres."
                    ) from exc

                if (
                    not np.isfinite(lam_min)
                    or not np.isfinite(lam_max)
                    or lam_min <= 0
                    or lam_max <= lam_min
                ):
                    raise ValueError(
                        "LIFE wavelength limits must be finite, "
                        "positive, and satisfy min < max."
                    )

                # Derive standard EXOSIMS parameters.
                mode["lam"] = 0.5 * (lam_min + lam_max) * u.nm
                mode["deltaLam"] = (lam_max - lam_min) * u.nm

            else:
                # Original EXOSIMS behavior.
                syst_lam = mode["syst"]["lam"].to_value(u.nm)
                syst_BW = mode["syst"]["BW"]

                mode["lam"] = float(mode.get("lam", syst_lam)) * u.nm

                mode["deltaLam"] = (
                    float(
                        mode.get(
                            "deltaLam",
                            mode["lam"].value * mode.get("BW", syst_BW),
                        )
                    )
                    * u.nm
                )

            mode["BW"] = float(mode["deltaLam"] / mode["lam"])

            # get mode IWA and OWA: rescale if the mode wavelength is different from
            # the wavelength at which the system is defined
            mode["IWA"] = mode["syst"]["IWA"]
            mode["OWA"] = mode["syst"]["OWA"]
            if mode["lam"] != mode["syst"]["lam"]:
                mode["IWA"] = mode["IWA"] * mode["lam"] / mode["syst"]["lam"]
                mode["OWA"] = mode["OWA"] * mode["lam"] / mode["syst"]["lam"]

            # OWA must be bounded by FOV:
            if mode["OWA"] > mode["inst"]["FoV"]:
                mode["OWA"] = mode["inst"]["FoV"]

            # generate the mode's bandpass
            # TODO: Add support for custom filter profiles
            mode["bandpass_model"] = mode.get(
                "bandpass_model", self.default_vals["bandpass_model"]
            ).lower()
            assert mode["bandpass_model"] in [
                "gaussian",
                "box",
            ], "bandpass_model must be one of ['gaussian', 'box']"
            mode["bandpass_step"] = (
                float(mode.get("bandpass_step", self.default_vals["bandpass_step"]))
                * u.nm
            )
            if mode["bandpass_model"] == "box":
                mode["bandpass"] = SpectralElement(
                    Box1D,
                    x_0=mode["lam"],
                    width=mode["deltaLam"],
                    step=mode["bandpass_step"].to(u.AA).value,
                )
            else:
                mode["bandpass"] = SpectralElement(
                    Gaussian1D,
                    mean=mode["lam"],
                    stddev=mode["deltaLam"] / np.sqrt(2 * np.pi),
                )

            # evaluate zero-magnitude flux for this band from vega spectrum
            # NB: This is flux, not flux density! The bandpass is already factored in.
            mode["F0"] = Observation(
                self.vega_spectrum, mode["bandpass"], force="taper"
            ).integrate()

            # Evaluate the V-band zero magnitude flux density

            # populate system specifications to outspec
            for att in mode:
                if att not in [
                    "inst",
                    "syst",
                    "F0",
                    "bandpass",
                ]:
                    dat = mode[att]
                    self._outspec["observingModes"][nmode][att] = (
                        dat.value if isinstance(dat, u.Quantity) else dat
                    )

            # Working angles are derived from the suppression system,
            # observing wavelength and instrument field of view.
            # They are not independent observing-mode inputs.
            self._outspec["observingModes"][nmode].pop("IWA", None)
            self._outspec["observingModes"][nmode].pop("OWA", None)

            # populate some final mode attributes (computed from the others)
            # define total mode attenution
            mode["attenuation"] = mode["inst"]["optics"] * mode["syst"]["optics"]

            # effective mode bandwidth (including any IFS spectral resolving power)
            mode["deltaLam_eff"] = (
                mode["lam"] / mode["inst"]["Rs"]
                if "spec" in mode["inst"]["name"].lower()
                else mode["deltaLam"]
            )

            # total attenuation due to non-coronagraphic optics:
            mode["losses"] = (
                self.pupilArea
                * mode["inst"]["QE"](mode["lam"])
                * mode["attenuation"]
                * mode["deltaLam_eff"]
                / mode["deltaLam"]
            )

        # check for only one detection mode
        allModes = self.observingModes
        detModes = list(filter(lambda mode: mode["detectionMode"], allModes))
        assert len(detModes) <= 1, "More than one detection mode specified."

        # if not specified, default detection mode is first imager mode
        if len(detModes) == 0:
            imagerModes = list(
                filter(lambda mode: "imag" in mode["inst"]["name"], allModes)
            )
            if imagerModes:
                imagerModes[0]["detectionMode"] = True
            # if no imager mode, default detection mode is first observing mode
            else:
                allModes[0]["detectionMode"] = True

        self.populate_observingModes_extra()

    # ================================================================
    # Stage 1 —  Spectral configuration
    # ================================================================

    # ----------------------------------------------------------------
    # Spectral configuration
    # ----------------------------------------------------------------

    def get_spectral_bins(
        self,
        wavelength_min: u.Quantity,
        wavelength_max: u.Quantity,
        resolving_power: float,
    ) -> tuple[u.Quantity, u.Quantity]:
        """Calculate LIFE wavelength bins at constant nominal resolution.

        Wavelength bins are geometrically spaced to maintain constant
        nominal resolving power R = lambda / delta_lambda.
        The final bin is truncated at wavelength_max.

        Args:
            wavelength_min (astropy.units.Quantity):
                Minimum wavelength.
            wavelength_max (astropy.units.Quantity):
                Maximum wavelength.
            resolving_power (float):
                Nominal spectral resolving power R = lambda / delta_lambda.

        Returns:
            tuple[astropy.units.Quantity, astropy.units.Quantity]:
                Wavelength bin centers and widths, both in metres.

        Raises:
            TypeError:
                If wavelength inputs are not Astropy Quantities.
            ValueError:
                If wavelengths or resolving power are invalid.
        """
        if not isinstance(wavelength_min, u.Quantity):
            raise TypeError("wavelength_min must be an Astropy Quantity.")

        if not isinstance(wavelength_max, u.Quantity):
            raise TypeError("wavelength_max must be an Astropy Quantity.")

        try:
            lam_min = wavelength_min.to_value(u.m)
            lam_max = wavelength_max.to_value(u.m)
        except u.UnitConversionError as exc:
            raise ValueError("Wavelengths must have length units.") from exc

        if (
            np.ndim(lam_min) != 0
            or np.ndim(lam_max) != 0
            or not np.isfinite(lam_min)
            or not np.isfinite(lam_max)
            or lam_min <= 0
            or lam_max <= lam_min
        ):
            raise ValueError("Wavelength limits must be finite and ordered.")

        resolving_power = float(resolving_power)

        if not np.isfinite(resolving_power) or resolving_power <= 0.5:
            raise ValueError("resolving_power must be finite and greater than 0.5.")

        # Exact resolving power at the arithmetic bin center:
        #
        # R = lambda_center / delta_lambda
        #
        # For a bin beginning at lambda_left:
        # delta_lambda = lambda_left / (R - 0.5)
        #
        # Therefore, consecutive bin edges have this ratio:
        relative_width = 1.0 / (resolving_power - 0.5)
        step = 1.0 + relative_width

        n_bins = int(np.ceil(np.log(lam_max / lam_min) / np.log1p(relative_width)))

        edges = lam_min * step ** np.arange(n_bins + 1)
        edges[-1] = lam_max

        centers = (edges[:-1] + edges[1:]) / 2
        widths = edges[1:] - edges[:-1]

        return centers * u.m, widths * u.m

    def get_spectral_bins_from_mode(self, mode: dict) -> tuple[u.Quantity, u.Quantity]:
        """Calculate wavelength bins from an EXOSIMS observing mode.

        Args:
            mode (dict):
                EXOSIMS observing-mode configuration.

        Returns:
            tuple[astropy.units.Quantity, astropy.units.Quantity]:
                Spectral-bin centers and widths in metres.
        """
        if "spec" not in mode["inst"]["name"].lower():
            raise ValueError("Spectral binning requires a spectrometer.")

        half_width = mode["deltaLam"] / 2

        return self.get_spectral_bins(
            mode["lam"] - half_width,
            mode["lam"] + half_width,
            mode["inst"]["Rs"],
        )

    # ================================================================
    # Stage 2 — Interferometry
    # ================================================================

    def get_fov_attenuation(
        self,
        wavelengths: u.Quantity,
        sky_positions: u.Quantity,
        fov_taper: str = "none",
    ) -> np.ndarray:
        """Calculate the single-collector field-of-view intensity response.

        The Gaussian model follows the LIFEsim convention:

            hfov = wavelength / (2 * collector_diameter)
            G = exp(-(pi * theta / (4 * hfov))**2)

        Here theta is the radial angular separation from the pointing
        center. The result is an intensity attenuation factor, not a
        complex field-amplitude factor.

        Args:
            wavelengths (astropy.units.Quantity):
                Scalar or 1D array of positive wavelengths.
            sky_positions (astropy.units.Quantity):
                Angular sky offsets, shape (2,) or (n_sky, 2).
            fov_taper (str):
                Either "none" or "gaussian".

        Returns:
            numpy.ndarray:
                Dimensionless intensity factors, shape
                (n_sky, n_wavelengths).
        """
        if fov_taper not in ("none", "gaussian"):
            raise ValueError("fov_taper must be 'none' or 'gaussian'.")

        if not isinstance(wavelengths, u.Quantity):
            raise TypeError("wavelengths must be an Astropy Quantity.")

        if not isinstance(sky_positions, u.Quantity):
            raise TypeError("sky_positions must be an Astropy Quantity.")

        try:
            wavelength_m = np.atleast_1d(wavelengths.to_value(u.m))
        except u.UnitConversionError as exc:
            raise ValueError("wavelengths must have length units.") from exc

        if (
            wavelength_m.ndim != 1
            or wavelength_m.size == 0
            or not np.all(np.isfinite(wavelength_m))
            or np.any(wavelength_m <= 0)
        ):
            raise ValueError("wavelengths must be finite, positive, and 1D.")

        try:
            theta = np.asarray(sky_positions.to_value(u.rad))
        except u.UnitConversionError as exc:
            raise ValueError("sky_positions must have angular units.") from exc

        if theta.ndim == 1:
            theta = theta[np.newaxis, :]

        if (
            theta.ndim != 2
            or theta.shape[1] != 2
            or theta.shape[0] == 0
            or not np.all(np.isfinite(theta))
        ):
            raise ValueError("sky_positions must have shape (2,) " "or (n_sky, 2).")

        n_sky = theta.shape[0]
        n_wavelengths = wavelength_m.size

        if fov_taper == "none":
            return np.ones((n_sky, n_wavelengths))

        # Diameter of ONE collector, not the interferometer baseline.
        diameter_m = self.pupilDiam.to_value(u.m)

        if np.ndim(diameter_m) != 0 or not np.isfinite(diameter_m) or diameter_m <= 0:
            raise ValueError("pupilDiam must be finite and positive.")

        # Radial angular distance from the pointing center.
        theta_rad = np.linalg.norm(theta, axis=1)

        # LIFEsim convention: wavelength-dependent half field of view.
        hfov = wavelength_m[None, :] / (2.0 * diameter_m)

        exponent = (np.pi * theta_rad[:, None] / (4.0 * hfov)) ** 2

        return np.exp(-exponent)

    def get_transmission(
        self,
        collector_positions: u.Quantity,
        wavelengths: u.Quantity,
        sky_positions: u.Quantity,
        *,
        fov_taper: str = "none",
    ) -> tuple[u.Quantity, u.Quantity, u.Quantity]:
        """Calculate LIFE double-Bracewell transmission.

        The ideal interferometric transmission is calculated from the
        complex electric fields of the four collectors.

        Optionally, the wavelength-dependent Gaussian single-collector
        field-of-view intensity response is applied to both outputs.

        Args:
            collector_positions (astropy.units.Quantity):
                Collector coordinates, shape (4, 2) or
                (n_configurations, 4, 2).
            wavelengths (astropy.units.Quantity):
                Scalar or 1D array of wavelengths.
            sky_positions (astropy.units.Quantity):
                Angular offsets, shape (2,) or (n_sky, 2).
            fov_taper (str):
                "none" for ideal transmission or "gaussian"
                for the LIFEsim-style field-of-view response.

        Returns:
            tuple[astropy.units.Quantity, ...]:
                Left, right, and chopped-difference transmission.
                Each has shape
                (n_configurations, n_sky, n_wavelengths).
        """
        if not isinstance(wavelengths, u.Quantity):
            raise TypeError("wavelengths must be an Astropy Quantity.")

        if not isinstance(sky_positions, u.Quantity):
            raise TypeError("sky_positions must be an Astropy Quantity.")

        try:
            wavelength_m = np.atleast_1d(wavelengths.to_value(u.m))
        except u.UnitConversionError as exc:
            raise ValueError("wavelengths must have length units.") from exc

        if (
            wavelength_m.ndim != 1
            or wavelength_m.size == 0
            or not np.all(np.isfinite(wavelength_m))
            or np.any(wavelength_m <= 0)
        ):
            raise ValueError("wavelengths must be finite, positive, and 1D.")

        try:
            theta = np.asarray(sky_positions.to_value(u.rad))
        except u.UnitConversionError as exc:
            raise ValueError("sky_positions must have angular units.") from exc

        if theta.ndim == 1:
            theta = theta[np.newaxis, :]

        if (
            theta.ndim != 2
            or theta.shape[1] != 2
            or theta.shape[0] == 0
            or not np.all(np.isfinite(theta))
        ):
            raise ValueError("sky_positions must have shape (2,) or (n_sky, 2).")

        if not isinstance(collector_positions, u.Quantity):
            raise TypeError("collector_positions must be an Astropy Quantity.")

        try:
            positions_m = np.asarray(collector_positions.to_value(u.m))
        except u.UnitConversionError as exc:
            raise ValueError("collector_positions must have length units.") from exc

        if positions_m.ndim == 2:
            positions_m = positions_m[np.newaxis, :, :]

        if (
            positions_m.ndim != 3
            or positions_m.shape[0] == 0
            or positions_m.shape[1:] != (4, 2)
            or not np.all(np.isfinite(positions_m))
        ):
            raise ValueError(
                "collector_positions must have shape (4, 2) "
                "or (n_configurations, 4, 2), with finite values."
            )

        # Remove the common optical phase using collector 0.
        relative_positions = positions_m - positions_m[:, :1, :]

        delays_m = np.einsum(
            "rjc,sc->rsj",
            relative_positions,
            theta,
        )

        geometric_phase = (
            2.0 * np.pi * delays_m[:, :, None, :] / wavelength_m[None, None, :, None]
        )

        # Double-Bracewell beam-combiner phase conventions.
        phase_left, phase_right = np.array(_COMBINER_PHASES)

        field_left = np.exp(1j * (geometric_phase + phase_left)).sum(axis=-1)

        field_right = np.exp(1j * (geometric_phase + phase_right)).sum(axis=-1)

        # Ideal intensity transmission, normalized to four collectors.
        left = np.abs(field_left) ** 2 / 16.0
        right = np.abs(field_right) ** 2 / 16.0

        # Single-collector field-of-view intensity attenuation.
        attenuation = self.get_fov_attenuation(
            wavelengths,
            sky_positions,
            fov_taper=fov_taper,
        )

        # Broadcast (n_sky, n_wavelengths) over configurations.
        left *= attenuation[None, :, :]
        right *= attenuation[None, :, :]

        # Chopped response is calculated AFTER attenuation.
        chopped = left - right

        unit = u.dimensionless_unscaled

        return (
            left * unit,
            right * unit,
            chopped * unit,
        )

    # ================================================================
    # Stage 3 — Photon rates
    # ================================================================
    @staticmethod
    def _combiner_weights():
        """Return unnormalized pairwise cosine weights for both outputs.

        Returns:
            numpy.ndarray: Dimensionless weights of shape (2, 4, 4).
        """
        phases = np.array(_COMBINER_PHASES)
        return np.cos(phases[:, :, None] - phases[:, None, :])

    @staticmethod
    def _baseline_lengths(positions):
        """Calculate projected collector separations.

        Args:
            positions (numpy.ndarray): Collector positions in metres, with
                shape (..., 4, 2).

        Returns:
            numpy.ndarray: Baseline lengths in metres, shape (..., 4, 4).
        """
        return np.linalg.norm(
            positions[..., :, None, :] - positions[..., None, :, :], axis=-1
        )

    def _background_photon_factor(self, wavelengths, widths, mode):
        """Return the throughput factor for integrated background flux.

        Args:
            wavelengths (astropy.units.Quantity): Spectral-bin centers.
            widths (numpy.ndarray): Spectral-bin widths in micrometres.
            mode (dict): EXOSIMS observing mode.

        Returns:
            astropy.units.Quantity: Area times bin width and throughput.
        """
        return (
            self.total_collecting_area
            * (widths * u.um)
            * mode["attenuation"]
            * mode["inst"]["QE"](np.atleast_1d(wavelengths))
        )

    def get_incident_photon_rates(
        self,
        wavelengths: u.Quantity,
        bin_widths: u.Quantity,
        spectral_flux: u.Quantity,
        mode: dict,
    ) -> u.Quantity:
        """Calculate photon rates before interferometric transmission.

        Args:
            wavelengths (astropy.units.Quantity): Spectral-bin centers.
            bin_widths (astropy.units.Quantity): Spectral-bin widths.
            spectral_flux (astropy.units.Quantity): Photon flux density
                with wavelength along the final axis.
            mode (dict): EXOSIMS observing mode.

        Returns:
            astropy.units.Quantity: Incident photon rates in 1/s.
        """
        qe = mode["inst"]["QE"](np.atleast_1d(wavelengths))
        return (
            spectral_flux
            * bin_widths
            * self.total_collecting_area
            * mode["attenuation"]
            * qe
        ).to(1 / u.s)

    def get_planet_photon_rates(
        self,
        collector_positions: u.Quantity,
        wavelengths: u.Quantity,
        bin_widths: u.Quantity,
        sky_positions: u.Quantity,
        planet_spectral_flux: u.Quantity,
        mode: dict,
    ) -> tuple[u.Quantity, u.Quantity]:
        """Calculate planet count rates in the two chopped outputs.

        Args:
            collector_positions (astropy.units.Quantity):
                Collector coordinates in metres.
            wavelengths (astropy.units.Quantity):
                Wavelength-bin centers.
            bin_widths (astropy.units.Quantity):
                Width of each spectral bin.
            sky_positions (astropy.units.Quantity):
                Planet angular offsets from the star.
            planet_spectral_flux (astropy.units.Quantity):
                Planet photon flux density at the observer, with one
                value per wavelength bin, in ph / (s m2 um).
            mode (dict):
                EXOSIMS observing mode.

        Returns:
            tuple[astropy.units.Quantity, astropy.units.Quantity]:
                Left and right planet count rates in 1/s.
                Shape: (n_configurations, n_sky, n_wavelengths).
        """
        left, right, _ = self.get_transmission(
            collector_positions,
            wavelengths,
            sky_positions,
            fov_taper=mode.get("LIFE_fov_taper", "none"),
        )

        flux = np.atleast_1d(planet_spectral_flux.to(u.photon / (u.s * u.m**2 * u.um)))
        widths = np.atleast_1d(bin_widths.to(u.um))
        n_wavelengths = left.shape[-1]

        if flux.shape != (n_wavelengths,):
            raise ValueError("planet_spectral_flux must have one value per wavelength.")

        if widths.shape != (n_wavelengths,):
            raise ValueError("bin_widths must have one value per wavelength.")

        if (
            not np.all(np.isfinite(flux.value))
            or np.any(flux.value < 0)
            or not np.all(np.isfinite(widths.value))
            or np.any(widths.value <= 0)
        ):
            raise ValueError("Fluxes and bin widths must be physically valid.")

        incident_rate = self.get_incident_photon_rates(wavelengths, widths, flux, mode)

        return (
            (left * incident_rate).to(1 / u.s),
            (right * incident_rate).to(1 / u.s),
        )

    def get_stellar_leakage_rates(
        self,
        collector_positions: u.Quantity,
        wavelengths: u.Quantity,
        bin_widths: u.Quantity,
        stellar_angular_radius: u.Quantity,
        stellar_spectral_flux: u.Quantity,
        mode: dict,
    ) -> tuple[u.Quantity, u.Quantity]:
        """Calculate stellar leakage rates for a uniform stellar disk.

        The star is centered on the optical axis and has uniform surface
        brightness. Disk-averaged transmission is evaluated analytically
        using the uniform-disk visibility function.

        Args:
            collector_positions (astropy.units.Quantity):
                Collector coordinates, shape (4, 2) or
                (n_configurations, 4, 2).
            wavelengths (astropy.units.Quantity):
                Wavelength-bin centers.
            bin_widths (astropy.units.Quantity):
                Widths of the spectral bins.
            stellar_angular_radius (astropy.units.Quantity):
                Apparent stellar angular radius.
            stellar_spectral_flux (astropy.units.Quantity):
                Total stellar photon flux density at the observer,
                in ph / (s m2 um), one value per wavelength bin.
            mode (dict):
                EXOSIMS observing mode.

        Returns:
            tuple[astropy.units.Quantity, astropy.units.Quantity]:
                Leakage count rates in the left and right outputs,
                in 1/s, shape (n_configurations, n_wavelengths).
        """
        quantities = (
            collector_positions,
            wavelengths,
            bin_widths,
            stellar_angular_radius,
            stellar_spectral_flux,
        )
        if not all(isinstance(q, u.Quantity) for q in quantities):
            raise TypeError("All physical inputs must be Astropy Quantities.")

        positions = np.asarray(collector_positions.to_value(u.m))
        if positions.ndim == 2:
            positions = positions[np.newaxis, :, :]

        if (
            positions.ndim != 3
            or positions.shape[0] == 0
            or positions.shape[1:] != (4, 2)
            or not np.all(np.isfinite(positions))
        ):
            raise ValueError("Invalid collector_positions shape or values.")

        lam = np.atleast_1d(wavelengths.to_value(u.m))
        widths = np.atleast_1d(bin_widths.to(u.um))
        flux = np.atleast_1d(stellar_spectral_flux.to(u.photon / (u.s * u.m**2 * u.um)))
        radius = np.asarray(stellar_angular_radius.to_value(u.rad))

        if (
            lam.ndim != 1
            or lam.size == 0
            or not np.all(np.isfinite(lam))
            or np.any(lam <= 0)
            or widths.shape != lam.shape
            or flux.shape != lam.shape
            or not np.all(np.isfinite(widths.value))
            or not np.all(np.isfinite(flux.value))
            or np.any(widths.value <= 0)
            or np.any(flux.value < 0)
        ):
            raise ValueError("Invalid spectral inputs.")

        if radius.ndim != 0 or not np.isfinite(radius) or radius < 0:
            raise ValueError("stellar_angular_radius must be nonnegative.")

        # Pairwise projected collector separations.
        baseline_lengths = self._baseline_lengths(positions)

        # Uniform-disk coherence: 2*J1(x)/x, with limit 1 at x=0.
        x = (
            2.0
            * np.pi
            * radius
            * baseline_lengths[:, None, :, :]
            / lam[None, :, None, None]
        )

        coherence = np.ones_like(x)
        np.divide(
            2.0 * j1(x),
            x,
            out=coherence,
            where=x != 0,
        )

        # Same beam-combiner phases as get_transmission().
        weights_left, weights_right = self._combiner_weights()

        transmission_left = np.einsum("ij,cwij->cw", weights_left, coherence) / 16.0
        transmission_right = np.einsum("ij,cwij->cw", weights_right, coherence) / 16.0

        # Remove possible negative values from floating-point roundoff.
        transmission_left = np.maximum(transmission_left, 0.0)
        transmission_right = np.maximum(transmission_right, 0.0)

        incident_rate = self.get_incident_photon_rates(wavelengths, widths, flux, mode)

        return (
            (transmission_left * incident_rate).to(1 / u.s),
            (transmission_right * incident_rate).to(1 / u.s),
        )

    def get_thin_ring_background_rates(
        self,
        collector_positions,
        wavelengths,
        bin_widths,
        ring_radii,
        ring_fluxes,
        mode,
    ):
        """Analytical photon rates for FoV-truncated circular thin rings.

        Args:
            collector_positions (astropy.units.Quantity):
                Projected collector coordinates (4, 2) in metres.
            wavelengths (astropy.units.Quantity):
                Spectral-bin centers in length units.
            bin_widths (astropy.units.Quantity):
                Positive spectral-bin widths in length units.
            ring_radii (astropy.units.Quantity):
                Angular ring radii, shape (n_rings, n_wavelengths).
            ring_fluxes (astropy.units.Quantity):
                Integrated ring photon flux densities, same shape, in photon / (s m2
                um).
            mode (dict):
                EXOSIMS observing-mode configuration.

        Returns:
            tuple[astropy.units.Quantity, astropy.units.Quantity]:
                Left and right count rates in 1/s, shape (1, n_wavelengths).
        """
        if (
            mode.get("LIFE_fov_boundary", "square") != "circle"
            or mode.get("LIFE_fov_taper", "none") != "none"
        ):
            raise ValueError("Thin rings require an untapered circular FoV.")

        positions = np.asarray(collector_positions.to_value(u.m), dtype=float)

        lam = np.atleast_1d(wavelengths.to_value(u.m))
        widths = np.atleast_1d(bin_widths.to_value(u.um))

        radii = ring_radii.to_value(u.rad)
        flux_unit = u.photon / (u.s * u.m**2 * u.um)
        fluxes = ring_fluxes.to_value(flux_unit)

        if (
            positions.shape != (4, 2)
            or not np.all(np.isfinite(positions))
            or lam.ndim != 1
            or lam.size == 0
            or not np.all(np.isfinite(lam))
            or np.any(lam <= 0)
            or widths.shape != lam.shape
            or not np.all(np.isfinite(widths))
            or np.any(widths <= 0)
            or radii.ndim != 2
            or radii.shape != fluxes.shape
            or radii.shape[1] != lam.size
            or not np.all(np.isfinite(radii))
            or not np.all(np.isfinite(fluxes))
            or np.any(radii < 0)
            or np.any(fluxes < 0)
        ):
            raise ValueError("Invalid thin-ring input.")

        diameter = self.pupilDiam.to_value(u.m)
        fov = lam / (2.0 * diameter)

        if np.any((radii > fov[None, :] * (1.0 + 1e-12)) & (fluxes > 0)):
            raise ValueError("Nonzero ring flux outside the FoV.")

        baselines = self._baseline_lengths(positions)

        weights = self._combiner_weights() / 16.0

        arguments = (
            2.0
            * np.pi
            * baselines[None, :, :, None]
            * radii.T[:, None, None, :]
            / lam[:, None, None, None]
        )

        visibility = np.sum(
            j0(arguments) * fluxes.T[:, None, None, :],
            axis=-1,
        )

        integrated = np.einsum("wab,oab->ow", visibility, weights)

        integrated = np.maximum(integrated, 0.0)

        factor = self._background_photon_factor(wavelengths, widths, mode)

        rates = (integrated * flux_unit * factor).to(1 / u.s)

        return rates[0:1], rates[1:2]

    def get_uniform_disk_background_rates(
        self,
        collector_positions,
        wavelengths,
        bin_widths,
        spectral_radiance,
        mode,
    ):
        """Exact photon rates for uniform circular background emission.

        The field-of-view radius is lambda / (2 D).
        The normalized disk visibility is 2 J1(x) / x,
        with x = pi b / D and the limiting value 1 at b = 0.

        No radial or angular numerical integration is required.

        Args:
            collector_positions (astropy.units.Quantity):
                Projected collector coordinates (4, 2) in metres.
            wavelengths (astropy.units.Quantity):
                Spectral-bin centers in length units.
            bin_widths (astropy.units.Quantity):
                Positive spectral-bin widths in length units.
            spectral_radiance (astropy.units.Quantity):
                Uniform background Photon spectral radiance in photon / (s m2 um sr).
            mode (dict):
                EXOSIMS observing-mode configuration.

        Returns:
            tuple[astropy.units.Quantity, astropy.units.Quantity]:
                Left and right count rates in 1/s, shape (1, n_wavelengths).
        """
        if (
            mode.get("LIFE_fov_boundary", "square") != "circle"
            or mode.get("LIFE_fov_taper", "none") != "none"
        ):
            raise ValueError(
                "Uniform-disk integration requires an untapered circular FoV."
            )

        positions = np.asarray(collector_positions.to_value(u.m), dtype=float)

        lam = np.atleast_1d(wavelengths.to_value(u.m))
        widths = np.atleast_1d(bin_widths.to_value(u.um))

        radiance_unit = u.photon / (u.s * u.m**2 * u.um * u.sr)

        spectrum = np.atleast_1d(spectral_radiance.to_value(radiance_unit))

        diameter = self.pupilDiam.to_value(u.m)

        if (
            positions.shape != (4, 2)
            or not np.all(np.isfinite(positions))
            or lam.ndim != 1
            or lam.size == 0
            or not np.all(np.isfinite(lam))
            or np.any(lam <= 0)
            or widths.shape != lam.shape
            or not np.all(np.isfinite(widths))
            or np.any(widths <= 0)
            or spectrum.shape != lam.shape
            or not np.all(np.isfinite(spectrum))
            or np.any(spectrum < 0)
            or not np.isfinite(diameter)
            or diameter <= 0
        ):
            raise ValueError("Invalid uniform-disk background input.")

        baselines = self._baseline_lengths(positions)

        x = np.pi * baselines / diameter

        visibility = np.divide(
            2.0 * j1(x),
            x,
            out=np.ones_like(x),
            where=x != 0,
        )

        weights = self._combiner_weights() / 16.0

        transmission = np.einsum("oij,ij->o", weights, visibility)

        transmission = np.maximum(transmission, 0.0)

        fov_radius = lam / (2.0 * diameter)

        flux = spectrum * radiance_unit * np.pi * fov_radius**2 * u.sr

        factor = self._background_photon_factor(wavelengths, widths, mode)

        rates = (transmission[:, None] * flux[None, :] * factor).to(1 / u.s)

        return rates[0:1], rates[1:2]

    def get_axisymmetric_background_rates(
        self,
        collector_positions: u.Quantity,
        wavelengths: u.Quantity,
        bin_widths: u.Quantity,
        radial_angles: u.Quantity,
        radial_radiance: u.Quantity,
        mode: dict,
    ) -> tuple[u.Quantity, u.Quantity]:
        """Fourier/Hankel photon rates for a circularly symmetric background.

        Uses the existing LIFE collector geometry, combiner phases,
        collecting area, throughput and QE.

        The source radiance is supplied by LIFEZodiacalLight.
        Requires a circular field of view without Gaussian taper.

        The first radial sample may be nonzero. In that case,
        the source is assumed to have zero radiance inside that
        radius, with the first sample giving the outer-side limit.

        Args:
            collector_positions (astropy.units.Quantity):
                Projected collector coordinates (4, 2) in metres.
            wavelengths (astropy.units.Quantity):
                Spectral-bin centers in length units.
            bin_widths (astropy.units.Quantity):
                Positive spectral-bin widths in length units.
            radial_angles (astropy.units.Quantity):
                One-dimensional radial angular samples.
            radial_radiance (astropy.units.Quantity):
                Radial photon spectral radiance, shape (n_radial, n_wavelengths), in
                photon / (s m2 um sr).
            mode (dict):
                EXOSIMS observing-mode configuration.

        Returns:
            tuple[astropy.units.Quantity, astropy.units.Quantity]:
                Left and right count rates in 1/s, shape (1, n_wavelengths).
        """
        if (
            mode.get("LIFE_fov_taper", "none") != "none"
            or mode.get("LIFE_fov_boundary", "square") != "circle"
        ):
            raise ValueError(
                "Axisymmetric Fourier integration requires "
                "an untapered circular field of view."
            )

        positions = np.asarray(collector_positions.to_value(u.m), dtype=float)
        lam = np.atleast_1d(wavelengths.to_value(u.m))
        widths = np.atleast_1d(bin_widths.to_value(u.um))
        theta = np.atleast_1d(radial_angles.to_value(u.rad))
        intensity = np.asarray(
            radial_radiance.to_value(u.photon / (u.s * u.m**2 * u.um * u.sr))
        )

        if positions.shape != (4, 2):
            raise ValueError("Expected four collector positions (4, 2).")
        if intensity.shape != (theta.size, lam.size):
            raise ValueError("Invalid radial radiance dimensions.")
        if widths.shape != lam.shape:
            raise ValueError("Wavelength widths do not match.")
        if (
            theta.size < 3
            or theta[0] < 0
            or not np.all(np.isfinite(theta))
            or not np.all(np.diff(theta) > 0)
            or not np.all(np.isfinite(intensity))
            or np.any(intensity < 0)
        ):
            raise ValueError("Invalid radial source sampling.")

        diameter = self.pupilDiam.to_value(u.m)
        max_radius = np.max(lam) / (2.0 * diameter)
        if theta[-1] < max_radius * (1.0 - 1e-12):
            raise ValueError("Radial grid does not cover the field of view.")

        baseline_lengths = self._baseline_lengths(positions)

        weights = self._combiner_weights() / 16.0

        integrated = np.zeros((2, lam.size))

        for k, wavelength in enumerate(lam):
            fov_radius = wavelength / (2.0 * diameter)

            # The field of view may end inside the source cavity.
            if fov_radius <= theta[0]:
                continue

            # Include the exact field-of-view boundary.
            end = np.searchsorted(theta, fov_radius, side="left")
            radius = np.r_[theta[:end], fov_radius]
            profile = np.r_[
                intensity[:end, k],
                np.interp(fov_radius, theta, intensity[:, k]),
            ]

            # Fourier transform of an axisymmetric source:
            # I_tilde(q) = 2 pi integral I(r) J0(2 pi q r) r dr.
            arguments = (
                2.0
                * np.pi
                * baseline_lengths[:, :, None]
                * radius[None, None, :]
                / wavelength
            )

            visibility = np.trapezoid(
                j0(arguments) * (2.0 * np.pi * radius * profile)[None, None, :],
                x=radius,
                axis=-1,
            )

            for output, weight in enumerate(weights):
                integrated[output, k] = np.sum(weight * visibility)

        factor = self._background_photon_factor(wavelengths, widths, mode)

        flux_unit = u.photon / (u.s * u.m**2 * u.um)
        left = (integrated[0] * flux_unit * factor).to(1 / u.s)
        right = (integrated[1] * flux_unit * factor).to(1 / u.s)

        return left[None, :], right[None, :]

    def get_extended_background_rates(
        self,
        collector_positions: u.Quantity,
        wavelengths: u.Quantity,
        bin_widths: u.Quantity,
        sky_positions: u.Quantity,
        spectral_radiance: u.Quantity,
        pixel_solid_angles: u.Quantity,
        mode: dict,
    ) -> tuple[u.Quantity, u.Quantity]:
        """Calculate photon rates from a spatially extended background.

        Args:
            collector_positions (astropy.units.Quantity):
                Collector coordinates in length units.
            wavelengths (astropy.units.Quantity):
                Wavelength-bin centers.
            bin_widths (astropy.units.Quantity):
                Width of each spectral bin.
            sky_positions (astropy.units.Quantity):
                Angular coordinates of sky pixels, shape (n_sky, 2).
            spectral_radiance (astropy.units.Quantity):
                Background photon radiance, shape (n_sky, n_wavelengths),
                in ph / (s m2 um sr).
            pixel_solid_angles (astropy.units.Quantity):
                Solid angle of each sky pixel, shape (n_sky,).
            mode (dict):
                EXOSIMS observing mode.

        Returns:
            tuple[astropy.units.Quantity, astropy.units.Quantity]:
                Left and right background count rates in 1/s,
                shape (n_configurations, n_wavelengths).
        """
        left, right, _ = self.get_transmission(
            collector_positions,
            wavelengths,
            sky_positions,
            fov_taper=mode.get("LIFE_fov_taper", "none"),
        )

        n_sky = left.shape[1]
        n_wavelengths = left.shape[2]

        radiance = spectral_radiance.to(u.photon / (u.s * u.m**2 * u.um * u.sr))
        solid_angles = np.atleast_1d(pixel_solid_angles.to(u.sr))
        widths = np.atleast_1d(bin_widths.to(u.um))

        if radiance.shape != (n_sky, n_wavelengths):
            raise ValueError(
                "spectral_radiance must have shape " "(n_sky, n_wavelengths)."
            )

        if solid_angles.shape != (n_sky,):
            raise ValueError("pixel_solid_angles must have shape (n_sky,).")

        if widths.shape != (n_wavelengths,):
            raise ValueError("bin_widths must have one value per wavelength.")

        if (
            not np.all(np.isfinite(radiance.value))
            or np.any(radiance.value < 0)
            or not np.all(np.isfinite(solid_angles.value))
            or np.any(solid_angles.value <= 0)
            or not np.all(np.isfinite(widths.value))
            or np.any(widths.value <= 0)
        ):
            raise ValueError(
                "Background radiance, pixel areas, and bin widths "
                "must be finite and physically valid."
            )

        # Photon rate contributed by each sky pixel before transmission.
        patch_rates = self.get_incident_photon_rates(
            wavelengths, widths[None, :], radiance * solid_angles[:, None], mode
        )

        # An optional, wavelength-dependent *integration domain* for
        # spatially extended backgrounds. This is not a hard stop for
        # point-source planets (LIFEsim applies its disk mask only when
        # integrating diffuse emission with fov_taper='none').
        boundary = mode.get("LIFE_fov_boundary", "square")
        if boundary not in ("square", "circle"):
            raise ValueError("LIFE_fov_boundary must be 'square' or 'circle'.")
        if boundary == "circle":
            # The caller must supply a grid wide enough to contain the
            # largest circle, i.e. half_width >= max(lambda)/(2*D).
            diameter = self.pupilDiam.to_value(u.m)
            if not np.isfinite(diameter) or diameter <= 0:
                raise ValueError("pupilDiam must be finite and positive.")
            offsets = np.atleast_2d(sky_positions.to_value(u.rad))
            theta = np.linalg.norm(offsets, axis=1)
            radius = np.atleast_1d(wavelengths.to_value(u.m)) / (2.0 * diameter)
            inside_circle = theta[:, None] <= radius[None, :]
            patch_rates = patch_rates * inside_circle

        # Sum incoherent emission from all sky pixels.
        rate_left = (left * patch_rates[None, :, :]).sum(axis=1)

        rate_right = (right * patch_rates[None, :, :]).sum(axis=1)

        return rate_left.to(1 / u.s), rate_right.to(1 / u.s)

    def get_detector_noise_rates(
        self,
        wavelengths: u.Quantity,
        n_pixels_per_output: float | np.ndarray,
        mode: dict,
    ) -> tuple[u.Quantity, u.Quantity]:
        """Calculate detector noise contributions per spectral channel.

        Uses the EXOSIMS convention that sread represents the
        effective read-noise variance per pixel per exposure.

        Args:
            wavelengths (astropy.units.Quantity):
                Spectral-bin centers, used to determine output shape.
            n_pixels_per_output (float or numpy.ndarray):
                Effective number of detector pixels contributing
                to each spectral channel of one chopped output.
                May be a scalar or one value per wavelength.
            mode (dict):
                EXOSIMS observing mode.

        Returns:
            tuple[astropy.units.Quantity, astropy.units.Quantity]:
                Dark-current count rate and read-noise-equivalent
                variance rate per spectral channel, both expressed
                in EXOSIMS count-rate-equivalent units (1/s).
                Each has shape (n_wavelengths,).

        Notes:
            The returned quantities are for one chopped output.
            Both outputs are assumed to have identical detector
            properties and independent noise.

            Read noise is not a photon count rate. Its equivalent
            rate is used to compute accumulated noise variance.
        """
        if not isinstance(wavelengths, u.Quantity):
            raise TypeError("wavelengths must be an Astropy Quantity.")

        lam = np.atleast_1d(wavelengths.to_value(u.um))

        if (
            lam.ndim != 1
            or lam.size == 0
            or not np.all(np.isfinite(lam))
            or np.any(lam <= 0)
        ):
            raise ValueError("wavelengths must be finite and positive.")

        pixels = np.asarray(n_pixels_per_output, dtype=float)

        if pixels.ndim == 0:
            pixels = np.full(lam.shape, pixels.item())

        if pixels.shape != lam.shape:
            raise ValueError(
                "n_pixels_per_output must be a scalar or have "
                "one value per wavelength."
            )

        if not np.all(np.isfinite(pixels)) or np.any(pixels <= 0):
            raise ValueError("n_pixels_per_output must be finite and positive.")

        inst = mode["inst"]

        dark_current = inst["idark"].to(1 / u.s)
        exposure_time = inst["texp"].to(u.s)
        read_variance = float(inst["sread"])

        if (
            np.ndim(dark_current.value) != 0
            or not np.isfinite(dark_current.value)
            or dark_current.value < 0
        ):
            raise ValueError("idark must be finite and nonnegative.")

        if (
            np.ndim(exposure_time.value) != 0
            or not np.isfinite(exposure_time.value)
            or exposure_time.value <= 0
        ):
            raise ValueError("texp must be finite and positive.")

        if not np.isfinite(read_variance) or read_variance < 0:
            raise ValueError("sread must be finite and nonnegative.")

        dark_rate = pixels * dark_current
        read_rate = pixels * read_variance / exposure_time

        return dark_rate.to(1 / u.s), read_rate.to(1 / u.s)

    # ================================================================
    # Stage 4 — Detection
    # ================================================================
    @staticmethod
    def validate_rotation_fractions(n_rotations, rotation_fractions=None):
        """Validate exposure fractions assigned to array rotations.

        Args:
            n_rotations (int): Number of array rotations.
            rotation_fractions (numpy.ndarray or None): Exposure fractions.
                None assigns equal exposure to every rotation.

        Returns:
            numpy.ndarray: Validated rotation fractions.
        """
        if rotation_fractions is None:
            return np.full(n_rotations, 1.0 / n_rotations)

        fractions = np.asarray(rotation_fractions, dtype=float)

        if (
            fractions.shape != (n_rotations,)
            or not np.all(np.isfinite(fractions))
            or np.any(fractions < 0)
            or not np.isclose(fractions.sum(), 1.0, rtol=0.0, atol=1e-12)
        ):
            raise ValueError(
                "rotation_fractions must be nonnegative, "
                "have one entry per rotation, and sum to one."
            )

        return fractions

    @staticmethod
    def assemble_life_signal_noise(
        planet_left: u.Quantity,
        planet_right: u.Quantity,
        stellar_left: u.Quantity,
        stellar_right: u.Quantity,
        background_rates: list[tuple[u.Quantity, u.Quantity]] | None = None,
        detector_dark_rate: u.Quantity | None = None,
        detector_read_variance_rate: u.Quantity | None = None,
        rotation_fractions: np.ndarray | None = None,
    ) -> tuple[u.Quantity, u.Quantity]:
        """Assemble phase-chopped signal and noise-variance rates.

        Args:
            planet_left (astropy.units.Quantity):
                Planet rates with shape (n_rotations, n_planets, n_wavelengths).
            planet_right (astropy.units.Quantity):
                Planet rates in the right output, same shape.
            stellar_left (astropy.units.Quantity):
                Stellar leakage with shape (n_rotations, n_wavelengths).
            stellar_right (astropy.units.Quantity):
                Stellar leakage in the right output.
            background_rates (list, optional):
                Left/right pairs of extended-background rates.
                Each component has shape (n_rotations, n_wavelengths).
            detector_dark_rate (astropy.units.Quantity, optional):
                Dark-current rate per output, shape (n_wavelengths,).
            detector_read_variance_rate (astropy.units.Quantity, optional):
                Read-noise-equivalent variance rate per output.
            rotation_fractions (numpy.ndarray, optional):
                Fraction of total integration time per rotation.
                Defaults to equal exposure fractions.

        Returns:
            tuple[astropy.units.Quantity, astropy.units.Quantity]:
                Signal and variance rates in 1/s.
                Shape: (n_planets, n_rotations * n_wavelengths).

        Notes:
            Planet signal is the left-minus-right difference.
            Independent photon-noise variances from both outputs add.

            Rotation fractions weight both signal and variance rates.
            Each rotation-wavelength pair is treated as an
            independent measurement channel.

            Correlated noise and systematic residuals are excluded.
        """
        if not isinstance(planet_left, u.Quantity):
            raise TypeError("planet_left must be a Quantity.")

        shape = planet_left.shape

        if len(shape) != 3 or any(size == 0 for size in shape):
            raise ValueError(
                "planet_left must have shape "
                "(n_rotations, n_planets, n_wavelengths)."
            )

        n_rotations, n_planets, n_wavelengths = shape
        spectral_shape = (n_rotations, n_wavelengths)

        def check_rate(name, rate, expected_shape):
            """Validate a rate array and return its numerical values.

            Args:
                name (str):
                    Rate name for error messages.
                rate (astropy.units.Quantity):
                    Rate to validate.
                expected_shape (tuple):
                    Required shape.

            Returns:
                numpy.ndarray:
                    Validated numerical rate values in inverse seconds.
            """
            if not isinstance(rate, u.Quantity):
                raise TypeError(f"{name} must be a Quantity.")

            values = np.asarray(rate.to_value(1 / u.s), dtype=float)

            if values.shape != expected_shape:
                raise ValueError(f"{name} must have shape {expected_shape}.")

            if not np.all(np.isfinite(values)) or np.any(values < 0):
                raise ValueError(f"{name} must be finite and nonnegative.")

            return values

        pl = check_rate("planet_left", planet_left, shape)
        pr = check_rate("planet_right", planet_right, shape)
        sl = check_rate("stellar_left", stellar_left, spectral_shape)
        sr = check_rate("stellar_right", stellar_right, spectral_shape)

        # Photon noise from the stellar leakage.
        background = sl + sr

        # Add each independent extended-background component.
        if background_rates is not None:
            for index, pair in enumerate(background_rates):
                if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                    raise ValueError("Background components must be left/right pairs.")

                bl = check_rate(
                    f"background[{index}].left",
                    pair[0],
                    spectral_shape,
                )
                br = check_rate(
                    f"background[{index}].right",
                    pair[1],
                    spectral_shape,
                )

                background += bl + br

        # Detector variance for one output.
        detector = np.zeros(n_wavelengths)

        if detector_dark_rate is not None:
            detector += check_rate(
                "detector_dark_rate",
                detector_dark_rate,
                (n_wavelengths,),
            )

        if detector_read_variance_rate is not None:
            detector += check_rate(
                "detector_read_variance_rate",
                detector_read_variance_rate,
                (n_wavelengths,),
            )

        # Left and right outputs have independent detector noise.
        background += 2.0 * detector[None, :]

        fractions = LIFEOpticalSystem.validate_rotation_fractions(
            n_rotations, rotation_fractions
        )

        # Differential planet signal.
        signal = (pl - pr) * fractions[:, None, None]

        # Independent Poisson variances add, not subtract.
        variance = (pl + pr + background[:, None, :]) * fractions[:, None, None]

        # Merge rotation and wavelength into one channel axis.
        signal = signal.transpose(1, 0, 2).reshape(
            n_planets, n_rotations * n_wavelengths
        )

        variance = variance.transpose(1, 0, 2).reshape(
            n_planets, n_rotations * n_wavelengths
        )

        return signal / u.s, variance / u.s

    @staticmethod
    def calc_life_channel_snr_squared(numerator, denominator, *, out=None):
        """Evaluate squared SNR contributions for independent channels.

        Args:
            numerator (numpy.ndarray): Squared signal counts, or squared
                signal rates for the photon-noise-only information rate.
            denominator (numpy.ndarray): Noise variance counts or rates,
                broadcastable to numerator, in matching numerical units.
            out (numpy.ndarray or None): Optional output buffer. Entries
                where denominator is zero must initially be zero.

        Returns:
            numpy.ndarray: Dimensionless squared SNR contributions or
                squared SNR rates in inverse seconds, respectively.

        Notes:
            Callers validate finite signals and finite, nonnegative noise
            rates before computing the numerator and denominator. Zero
            signal and zero noise contribute zero information. A nonzero
            signal without variance is invalid.
        """
        if np.any((denominator == 0) & (numerator > 0)):
            raise ValueError(
                "Noise variance must be positive wherever the signal is nonzero."
            )
        if out is None:
            out = np.zeros_like(numerator)
        return np.divide(numerator, denominator, out=out, where=denominator > 0)

    @staticmethod
    def calc_life_snr(
        signal_rates: u.Quantity,
        noise_variance_rates: u.Quantity,
        integration_time: u.Quantity,
        systematic_rates: u.Quantity | None = None,
    ) -> float | np.ndarray:
        """Calculate spectral matched-filter detection SNR.

        Assumes statistically independent spectral channels and
        a fixed signal template.

        Args:
            signal_rates (astropy.units.Quantity):
                Phase-chopped planet signal rates in 1/s.
                The final axis represents independent measurement channels.
            noise_variance_rates (astropy.units.Quantity):
                Photon and detector noise-variance rates in 1/s,
                with the same shape as signal_rates.
            integration_time (astropy.units.Quantity):
                Positive scalar integration time.
            systematic_rates (astropy.units.Quantity, optional):
                Systematic noise amplitude rates in 1/s, with the
                same shape as signal_rates. Defaults to zero.

        Returns:
            float or numpy.ndarray:
                Dimensionless SNR, summed over the channel axis.
                Leading dimensions are preserved.

        Notes:
            SNR**2 = sum((S*t)**2 / (V*t + (Csp*t)**2)).

            Systematic noise is assumed independent between
            spectral channels. Correlated systematics require
            a covariance-matrix formulation.
        """
        if not isinstance(signal_rates, u.Quantity):
            raise TypeError("signal_rates must be a Quantity.")

        if not isinstance(noise_variance_rates, u.Quantity):
            raise TypeError("noise_variance_rates must be a Quantity.")

        if not isinstance(integration_time, u.Quantity):
            raise TypeError("integration_time must be a Quantity.")

        signal = np.asarray(signal_rates.to_value(1 / u.s), dtype=float)
        variance = np.asarray(noise_variance_rates.to_value(1 / u.s), dtype=float)
        time = np.asarray(integration_time.to_value(u.s), dtype=float)

        if signal.ndim == 0 or signal.shape[-1] == 0:
            raise ValueError("signal_rates must have a spectral axis.")

        if variance.shape != signal.shape:
            raise ValueError("noise_variance_rates must match signal_rates shape.")

        if time.ndim != 0 or not np.isfinite(time) or time <= 0:
            raise ValueError("integration_time must be finite and positive.")

        if systematic_rates is None:
            systematic = np.zeros_like(signal)
        else:
            if not isinstance(systematic_rates, u.Quantity):
                raise TypeError("systematic_rates must be a Quantity.")

            systematic = np.asarray(
                systematic_rates.to_value(1 / u.s),
                dtype=float,
            )

            if systematic.shape != signal.shape:
                raise ValueError("systematic_rates must match signal_rates shape.")

        if (
            not np.all(np.isfinite(signal))
            or not np.all(np.isfinite(variance))
            or np.any(variance < 0)
            or not np.all(np.isfinite(systematic))
            or np.any(systematic < 0)
        ):
            raise ValueError("Rates must be finite, and noise rates nonnegative.")

        numerator = (signal * time) ** 2
        denominator = variance * time + (systematic * time) ** 2

        channel_snr_squared = LIFEOpticalSystem.calc_life_channel_snr_squared(
            numerator, denominator
        )

        snr_squared = np.sum(channel_snr_squared, axis=-1)

        result = np.sqrt(snr_squared)

        return float(result) if result.ndim == 0 else result

    @staticmethod
    def calc_life_int_time(
        signal_rates: u.Quantity,
        noise_variance_rates: u.Quantity,
        snr_threshold: float,
        systematic_rates: u.Quantity | None = None,
    ) -> u.Quantity:
        """Calculate integration time required for a spectral detection.

        Uses the same independent-channel noise model as calc_life_snr.

        Args:
            signal_rates (astropy.units.Quantity):
                Phase-chopped planet signal rates in 1/s.
                The final axis represents independent measurement channels.
            noise_variance_rates (astropy.units.Quantity):
                Photon and detector noise-variance rates in 1/s.
                Must be positive wherever the signal is nonzero.
            snr_threshold (float):
                Required positive detection SNR.
            systematic_rates (astropy.units.Quantity, optional):
                Systematic noise amplitude rates in 1/s.
                Defaults to zero.

        Returns:
            astropy.units.Quantity:
                Required integration time in seconds.
                Leading input dimensions are preserved.
                Returns NaN for unreachable detection thresholds.

        Notes:
            SNR**2 = sum(S**2 * t / (V + Csp**2 * t)).

            Assumes independent spectral channels and time-independent
            signal and noise rates.
        """
        if not isinstance(signal_rates, u.Quantity):
            raise TypeError("signal_rates must be a Quantity.")

        if not isinstance(noise_variance_rates, u.Quantity):
            raise TypeError("noise_variance_rates must be a Quantity.")

        signal = np.asarray(signal_rates.to_value(1 / u.s), dtype=float)
        variance = np.asarray(noise_variance_rates.to_value(1 / u.s), dtype=float)

        if signal.ndim == 0 or signal.shape[-1] == 0:
            raise ValueError("signal_rates must have a spectral axis.")

        if variance.shape != signal.shape:
            raise ValueError("noise_variance_rates must match signal_rates shape.")

        if systematic_rates is None:
            systematic = np.zeros_like(signal)
        else:
            if not isinstance(systematic_rates, u.Quantity):
                raise TypeError("systematic_rates must be a Quantity.")

            systematic = np.asarray(
                systematic_rates.to_value(1 / u.s),
                dtype=float,
            )

            if systematic.shape != signal.shape:
                raise ValueError("systematic_rates must match signal_rates shape.")

        threshold = np.asarray(snr_threshold, dtype=float)

        if threshold.ndim != 0 or not np.isfinite(threshold) or threshold <= 0:
            raise ValueError("snr_threshold must be finite and positive.")

        if (
            not np.all(np.isfinite(signal))
            or not np.all(np.isfinite(variance))
            or np.any(variance < 0)
            or not np.all(np.isfinite(systematic))
            or np.any(systematic < 0)
        ):
            raise ValueError("Rates must be finite, and noise rates nonnegative.")

        if np.any((signal != 0) & (variance <= 0)):
            raise ValueError(
                "Noise variance must be positive wherever " "the signal is nonzero."
            )

        target_squared = float(threshold) ** 2
        n_wavelengths = signal.shape[-1]

        # One result per observing configuration.
        results = np.full(signal.shape[:-1], np.nan, dtype=float)

        signal_rows = signal.reshape(-1, n_wavelengths)
        variance_rows = variance.reshape(-1, n_wavelengths)
        systematic_rows = systematic.reshape(-1, n_wavelengths)

        for index, (s, v, csp) in enumerate(
            zip(signal_rows, variance_rows, systematic_rows)
        ):
            active = s != 0

            # No planet signal means no detection.
            if not np.any(active):
                continue

            signal_squared = s[active] ** 2
            photon_variance = v[active]
            systematic_squared = csp[active] ** 2

            # A finite systematic floor can make the required
            # detection SNR impossible.
            if np.all(systematic_squared > 0):
                maximum_snr_squared = np.sum(signal_squared / systematic_squared)

                if target_squared >= maximum_snr_squared:
                    continue

            # Exact photon-noise-only solution.
            photon_time = target_squared / np.sum(
                LIFEOpticalSystem.calc_life_channel_snr_squared(
                    signal_squared, photon_variance
                )
            )

            if np.all(systematic_squared == 0):
                results.flat[index] = photon_time
                continue

            # General case: numerically invert the SNR equation.
            def residual(time):
                """Evaluate the scalar integration-time root residual.

                Args:
                    time (float):
                        Trial exposure duration in seconds.

                Returns:
                    float:
                        Trial squared SNR minus required squared SNR.
                """
                if time == 0:
                    return -target_squared

                snr_squared = np.sum(
                    signal_squared / (photon_variance / time + systematic_squared)
                )

                return snr_squared - target_squared

            # Systematic noise cannot shorten the required
            # integration time relative to the photon-only model.
            upper = photon_time

            for _ in range(512):
                if not np.isfinite(upper):
                    break

                if residual(upper) >= 0:
                    results.flat[index] = brentq(
                        residual,
                        0.0,
                        upper,
                        xtol=1e-12,
                        rtol=1e-12,
                    )
                    break

                upper *= 2.0

        return results * u.s

    # ================================================================
    # Stage 5 — EXOSIMS compatibility (photon-noise reference)
    # ================================================================

    def get_life_zodiacal_rates(
        self,
        *,
        zodiacal_light,
        collector_positions: u.Quantity,
        wavelengths: u.Quantity,
        bin_widths: u.Quantity,
        sky_positions: u.Quantity,
        pixel_solid_angles: u.Quantity,
        star_distance: u.Quantity,
        star_luminosity: float | u.Quantity,
        nEZ: float,
        mode: dict,
        local_zodi_longitude: u.Quantity,
        local_zodi_latitude: u.Quantity,
        absolute_longitude: u.Quantity | None = None,
    ) -> dict[str, u.Quantity]:
        """Calculate zodiacal photon rates from explicit physical inputs.

        This calculation does not require SurveySimulation, SimulatedUniverse,
        TargetList, or an initialized Observatory instance.

        Args:
            zodiacal_light (LIFEZodiacalLight):
                Source model supplying local and exozodiacal emission.
            collector_positions (astropy.units.Quantity):
                Collector positions with shape (n_rotations, 4, 2).
                Configurations must differ only by rigid planar rotations.
            wavelengths (astropy.units.Quantity):
                Spectral-bin centers in length units.
            bin_widths (astropy.units.Quantity):
                Positive spectral-bin widths in length units.
            sky_positions (astropy.units.Quantity):
                Angular integration grid, shape (n_sky, 2).
            pixel_solid_angles (astropy.units.Quantity):
                Solid angles of grid pixels in sr.
            star_distance (astropy.units.Quantity):
                Distance to the target star.
            star_luminosity (float or astropy.units.Quantity):
                Stellar luminosity in solar units or equivalent physical units.
            nEZ (float):
                Explicit system dust level in zodis.
            mode (dict):
                EXOSIMS observing-mode configuration.
            local_zodi_longitude (astropy.units.Quantity):
                Solar-relative target longitude.
            local_zodi_latitude (astropy.units.Quantity):
                Target ecliptic latitude.
            absolute_longitude (astropy.units.Quantity or None):
                Absolute ecliptic longitude required by the JWST model.

        Returns:
            dict[str, astropy.units.Quantity]:
                Local and exozodi left/right count rates, each shape
                (n_rotations, n_wavelengths), in 1/s.

        Notes:
            The exozodi is face-on and axisymmetric.
            Rotation-invariant analytical backgrounds are evaluated once
            and broadcast across all configurations.
            Field-of-view treatment is handled by the optical integrators.
        """
        positions = collector_positions

        background, ez_method, n_radial, n_ez = self.get_life_background_configuration(
            mode
        )

        local_method = self.get_life_local_zodi_method(mode, background)

        n_rotations = positions.shape[0]
        reference_positions = positions[0]

        def repeat_rotations(rate):
            """Broadcast rotation-invariant background rates.

            Args:
                rate (astropy.units.Quantity):
                    One-configuration background rate.

            Returns:
                astropy.units.Quantity:
                    Rate broadcast across requested rotations.
            """
            return np.broadcast_to(rate.value, (n_rotations, rate.shape[1])) * rate.unit

        if local_method != "grid" or ez_method != "grid":
            diameter = self.pupilDiam.to_value(u.m)

            fov_radii = (wavelengths.to_value(u.m) / (2.0 * diameter)) * u.rad

            max_radius = np.max(fov_radii)

        local_model = mode.get("LIFE_local_zodi_model", "mennesson")

        local_arguments = {
            "wavelengths": wavelengths,
            "longitude": local_zodi_longitude,
            "latitude": local_zodi_latitude,
            "model": local_model,
        }

        if local_model == "jwst":
            local_arguments["absolute_longitude"] = absolute_longitude

        local_spectrum = zodiacal_light.get_local_zodi_spectral_radiance(
            **local_arguments
        )

        if local_method == "analytic":

            local_left, local_right = self.get_uniform_disk_background_rates(
                reference_positions,
                wavelengths,
                bin_widths,
                local_spectrum,
                mode,
            )

        elif local_method == "hankel_linear":

            radii = np.linspace(0.0, max_radius.to_value(u.rad), n_radial) * u.rad

            local_radial = (
                np.broadcast_to(
                    local_spectrum.value[None, :],
                    (n_radial, len(wavelengths)),
                )
                * local_spectrum.unit
            )

            local_left, local_right = self.get_axisymmetric_background_rates(
                reference_positions,
                wavelengths,
                bin_widths,
                radii,
                local_radial,
                mode,
            )

        else:

            local_radiance = (
                np.broadcast_to(
                    local_spectrum.value[None, :],
                    (len(sky_positions), len(wavelengths)),
                )
                * local_spectrum.unit
            )

            local_left, local_right = self.get_extended_background_rates(
                collector_positions=positions,
                wavelengths=wavelengths,
                bin_widths=bin_widths,
                sky_positions=sky_positions,
                spectral_radiance=local_radiance,
                pixel_solid_angles=pixel_solid_angles,
                mode=mode,
            )

        if local_method != "grid":
            local_left = repeat_rotations(local_left)
            local_right = repeat_rotations(local_right)

        if ez_method == "grid":

            exozodi_radiance = zodiacal_light.get_exozodi_spectral_radiance(
                sky_positions=sky_positions,
                wavelengths=wavelengths,
                nEZ=nEZ,
                star_distance=star_distance,
                star_luminosity=star_luminosity,
            )

            exozodi_left, exozodi_right = self.get_extended_background_rates(
                collector_positions=positions,
                wavelengths=wavelengths,
                bin_widths=bin_widths,
                sky_positions=sky_positions,
                spectral_radiance=exozodi_radiance,
                pixel_solid_angles=pixel_solid_angles,
                mode=mode,
            )

        elif ez_method == "thin_rings":

            ez_radii, ez_fluxes = zodiacal_light.get_exozodi_thin_rings(
                wavelengths=wavelengths,
                nEZ=nEZ,
                star_distance=star_distance,
                star_luminosity=star_luminosity,
                fov_radii=fov_radii,
                n_rings=n_ez,
            )

            exozodi_left, exozodi_right = self.get_thin_ring_background_rates(
                reference_positions,
                wavelengths,
                bin_widths,
                ez_radii,
                ez_fluxes,
                mode,
            )

        else:

            spacing = "log" if ez_method == "hankel_log" else "linear"

            ez_radii, ez_radiance = zodiacal_light.get_exozodi_radial_profile(
                wavelengths=wavelengths,
                nEZ=nEZ,
                star_distance=star_distance,
                star_luminosity=star_luminosity,
                outer_radius=max_radius,
                n_samples=n_ez,
                spacing=spacing,
            )

            if ez_radii.size:

                exozodi_left, exozodi_right = self.get_axisymmetric_background_rates(
                    reference_positions,
                    wavelengths,
                    bin_widths,
                    ez_radii,
                    ez_radiance,
                    mode,
                )

            else:

                exozodi_left = np.zeros((1, len(wavelengths))) / u.s

                exozodi_right = exozodi_left.copy()

        if ez_method != "grid":
            exozodi_left = repeat_rotations(exozodi_left)
            exozodi_right = repeat_rotations(exozodi_right)

        return {
            "local_left": local_left,
            "local_right": local_right,
            "exozodi_left": exozodi_left,
            "exozodi_right": exozodi_right,
        }

    def get_life_detection_metrics(
        self,
        *,
        collector_positions: u.Quantity,
        wavelengths: u.Quantity,
        bin_widths: u.Quantity,
        planet_sky_positions: u.Quantity,
        planet_spectral_fluxes: u.Quantity,
        stellar_angular_radius: u.Quantity,
        stellar_spectral_flux: u.Quantity,
        zodiacal_rates: dict,
        mode: dict,
        integration_time: u.Quantity,
        detector_pixels_per_output: float | np.ndarray,
        rotation_fractions: np.ndarray | None = None,
        snr_threshold: float | None = None,
    ) -> dict:
        """Calculate detection metrics from explicit observation inputs.

        This calculation does not require a SurveySimulation, TargetList,
        SimulatedUniverse, or initialized Observatory instance.

        Args:
            collector_positions (astropy.units.Quantity):
                Collector coordinates, shape (n_rotations, 4, 2).
            wavelengths (astropy.units.Quantity):
                Spectral-bin centers in length units.
            bin_widths (astropy.units.Quantity):
                Positive spectral-bin widths in length units.
            planet_sky_positions (astropy.units.Quantity):
                Planet angular offsets, shape (n_planets, 2).
            planet_spectral_fluxes (astropy.units.Quantity):
                Planet photon flux densities, shape (n_planets, n_wavelengths),
                in photon / (s m2 um).
            stellar_angular_radius (astropy.units.Quantity):
                Apparent stellar angular radius.
            stellar_spectral_flux (astropy.units.Quantity):
                Stellar photon flux density in photon / (s m2 um).
            zodiacal_rates (dict):
                Local and exozodiacal left/right photon rates in 1/s.
            mode (dict):
                EXOSIMS observing-mode configuration.
            integration_time (astropy.units.Quantity):
                Total observation duration.
            detector_pixels_per_output (float or numpy.ndarray):
                Effective detector pixels per spectral channel and output.
            rotation_fractions (numpy.ndarray or None):
                Exposure fractions assigned to array rotations.
            snr_threshold (float or None):
                Required detection SNR, or mode SNR when None.

        Returns:
            dict:
                Component photon rates, detector noise rates, spectral
                signal and variance rates, SNR and required integration
                time for each planetary candidate.
        """
        if not isinstance(planet_sky_positions, u.Quantity):
            raise TypeError("planet_sky_positions must be an Astropy Quantity.")
        if not isinstance(planet_spectral_fluxes, u.Quantity):
            raise TypeError("planet_spectral_fluxes must be an Astropy Quantity.")

        planet_positions = np.atleast_2d(planet_sky_positions.to(u.rad))
        planet_fluxes = np.atleast_2d(
            planet_spectral_fluxes.to(u.photon / (u.s * u.m**2 * u.um))
        )
        n_wavelengths = np.atleast_1d(wavelengths).size
        n_planets = planet_positions.shape[0]

        if (
            planet_positions.shape != (n_planets, 2)
            or n_planets == 0
            or planet_fluxes.shape != (n_planets, n_wavelengths)
        ):
            raise ValueError(
                "Expected planet_sky_positions (n_planets, 2) and "
                "planet_spectral_fluxes (n_planets, n_wavelengths), "
                "with at least one planet."
            )

        # Each planet can have a different thermal spectrum.
        planet_left_list = []
        planet_right_list = []
        for planet_index in range(n_planets):
            left, right = self.get_planet_photon_rates(
                collector_positions,
                wavelengths,
                bin_widths,
                planet_positions[planet_index],
                planet_fluxes[planet_index],
                mode,
            )
            planet_left_list.append(left)
            planet_right_list.append(right)

        # (n_rotations, n_planets, n_wavelengths)
        planet_left = np.concatenate(planet_left_list, axis=1)
        planet_right = np.concatenate(planet_right_list, axis=1)

        stellar_left, stellar_right = self.get_stellar_leakage_rates(
            collector_positions,
            wavelengths,
            bin_widths,
            stellar_angular_radius,
            stellar_spectral_flux,
            mode,
        )

        dark_rate, read_variance_rate = self.get_detector_noise_rates(
            wavelengths,
            detector_pixels_per_output,
            mode,
        )

        # Companion planets contribute photon noise but not candidate signal.
        signal_list = []
        variance_list = []
        for planet_index in range(n_planets):
            background_rates = [
                (zodiacal_rates["local_left"], zodiacal_rates["local_right"]),
                (zodiacal_rates["exozodi_left"], zodiacal_rates["exozodi_right"]),
            ]
            if n_planets > 1:
                other_planets = np.arange(n_planets) != planet_index
                background_rates.append(
                    (
                        planet_left[:, other_planets, :].sum(axis=1),
                        planet_right[:, other_planets, :].sum(axis=1),
                    )
                )

            signal, variance = self.assemble_life_signal_noise(
                planet_left=planet_left[:, planet_index : planet_index + 1, :],
                planet_right=planet_right[:, planet_index : planet_index + 1, :],
                stellar_left=stellar_left,
                stellar_right=stellar_right,
                background_rates=background_rates,
                detector_dark_rate=dark_rate,
                detector_read_variance_rate=read_variance_rate,
                rotation_fractions=rotation_fractions,
            )
            signal_list.append(signal)
            variance_list.append(variance)

        signal_rates = np.concatenate(signal_list, axis=0)
        noise_variance_rates = np.concatenate(variance_list, axis=0)

        threshold = mode["SNR"] if snr_threshold is None else snr_threshold
        snr = self.calc_life_snr(
            signal_rates,
            noise_variance_rates,
            integration_time,
        )
        required_time = self.calc_life_int_time(
            signal_rates,
            noise_variance_rates,
            snr_threshold=threshold,
        )

        return {
            "planet_left": planet_left,
            "planet_right": planet_right,
            "stellar_left": stellar_left,
            "stellar_right": stellar_right,
            **zodiacal_rates,
            "detector_dark_rate": dark_rate,
            "detector_read_variance_rate": read_variance_rate,
            "signal_rates": signal_rates,
            "noise_variance_rates": noise_variance_rates,
            "snr": snr,
            "required_integration_time": required_time,
        }

    @staticmethod
    def get_jwst_zodi_coordinates(TL, sInd):
        """Return absolute ecliptic coordinates for the JWST zodi model.

        Args:
            TL (TargetList): Target list supplying stellar coordinates.
            sInd (int): Target star index.

        Returns:
            tuple: Ecliptic longitude and latitude as angular quantities.
        """
        if getattr(TL, "coords", None) is None:
            raise ValueError("JWST requires absolute target coordinates.")

        ecliptic = TL.coords[sInd].transform_to(BarycentricMeanEcliptic())
        return ecliptic.lon, ecliptic.lat

    def get_life_reference_detection_metrics(
        self,
        TL,
        *,
        sInd,
        wavelengths,
        bin_widths,
        planet_sky_positions,
        planet_spectral_fluxes,
        stellar_angular_radius,
        stellar_spectral_flux,
        collector_positions,
        sky_positions,
        pixel_solid_angles,
        mode,
        local_zodi_longitude,
        local_zodi_latitude,
        integration_time,
        detector_pixels_per_output,
        nEZ,
        rotation_fractions=None,
        snr_threshold=None,
    ):
        """Evaluate a reference observation without initialized survey state.

        Args:
            TL (TargetList):
                Target list supplying stellar properties and zodiacal light.
            sInd (int):
                Target star index.
            wavelengths (astropy.units.Quantity):
                Spectral-bin centers.
            bin_widths (astropy.units.Quantity):
                Spectral-bin widths.
            planet_sky_positions (astropy.units.Quantity):
                Hypothetical planet angular positions.
            planet_spectral_fluxes (astropy.units.Quantity):
                Planet photon flux densities at the observer.
            stellar_angular_radius (astropy.units.Quantity):
                Apparent stellar angular radius.
            stellar_spectral_flux (astropy.units.Quantity):
                Stellar photon flux density at the observer.
            collector_positions (astropy.units.Quantity):
                Explicit projected collector coordinates.
            sky_positions (astropy.units.Quantity):
                Angular integration grid.
            pixel_solid_angles (astropy.units.Quantity):
                Solid angles of integration pixels.
            mode (dict):
                Observing-mode configuration.
            local_zodi_longitude (astropy.units.Quantity):
                Solar-relative target longitude.
            local_zodi_latitude (astropy.units.Quantity):
                Target ecliptic latitude.
            integration_time (astropy.units.Quantity):
                Total observation duration.
            detector_pixels_per_output (float or numpy.ndarray):
                Effective detector pixels per channel and output.
            nEZ (float):
                Explicit reference exozodiacal dust level.
            rotation_fractions (numpy.ndarray or None):
                Exposure fractions assigned to array rotations.
            snr_threshold (float or None):
                Required detection SNR.

        Returns:
            dict:
                Component photon rates, spectral signal and variance rates,
                SNR and required integration times.
        """
        if nEZ is None:
            raise ValueError("Reference observations require explicit nEZ.")

        absolute_longitude = None

        if mode.get("LIFE_local_zodi_model", "mennesson") == "jwst":
            absolute_longitude, local_zodi_latitude = self.get_jwst_zodi_coordinates(
                TL, sInd
            )

        zodiacal_rates = self.get_life_zodiacal_rates(
            zodiacal_light=TL.ZodiacalLight,
            collector_positions=collector_positions,
            wavelengths=wavelengths,
            bin_widths=bin_widths,
            sky_positions=sky_positions,
            pixel_solid_angles=pixel_solid_angles,
            star_distance=TL.dist[sInd],
            star_luminosity=TL.L[sInd],
            nEZ=nEZ,
            mode=mode,
            local_zodi_longitude=local_zodi_longitude,
            local_zodi_latitude=local_zodi_latitude,
            absolute_longitude=absolute_longitude,
        )

        return self.get_life_detection_metrics(
            collector_positions=collector_positions,
            wavelengths=wavelengths,
            bin_widths=bin_widths,
            planet_sky_positions=planet_sky_positions,
            planet_spectral_fluxes=planet_spectral_fluxes,
            stellar_angular_radius=stellar_angular_radius,
            stellar_spectral_flux=stellar_spectral_flux,
            zodiacal_rates=zodiacal_rates,
            mode=mode,
            integration_time=integration_time,
            detector_pixels_per_output=detector_pixels_per_output,
            rotation_fractions=rotation_fractions,
            snr_threshold=snr_threshold,
        )

    def make_life_rate_provider(
        self,
        reference_context,
        *,
        evaluate_observation=None,
    ):
        """Create a spectral-rate provider for hypothetical planets.

        Actual simulated planet properties are never required.

        Args:
            reference_context (callable):
                Maps (TL, sInd, fZ, JEZ, mode, TK) to assumed temperature,
                position angle, explicit nEZ and observation geometry.
            evaluate_observation (callable or None):
                Observation evaluator accepting the target list and explicit
                observation inputs. None uses the state-independent LIFE
                reference observation evaluator.

        Returns:
            callable:
                Rate provider accepting (TL, sInds, fZ, JEZ, dMag, WA, mode, TK)
                and returning spectral signal and variance rates.
        """
        if not callable(reference_context):
            raise TypeError("reference_context must be callable.")

        if evaluate_observation is None:
            evaluate_observation = self.get_life_reference_detection_metrics

        if not callable(evaluate_observation):
            raise TypeError("evaluate_observation must be callable.")

        def provider(TL, sInds, fZ, JEZ, dMag, WA, mode, TK):
            """Evaluate hypothetical planets using explicit reference conditions.

            Args:
                TL (TargetList):
                    Target list supplying stellar properties.
                sInds (array-like):
                    Indices of target stars.
                fZ (astropy.units.Quantity or None):
                    Local-zodi input supplied to the rate provider, in 1/arcsec2 when
                    specified.
                JEZ (astropy.units.Quantity or None):
                    Exozodi intensity input to the rate provider, in photon / (s m2 arcsec2)
                    when specified.
                dMag (float or array-like):
                    Band-integrated planet/star photon-flux contrast in magnitudes.
                WA (astropy.units.Quantity):
                    Planet angular separation from the host star.
                mode (dict):
                    EXOSIMS observing-mode configuration.
                TK (TimeKeeping or None):
                    Optional mission-time context.

            Returns:
                tuple[astropy.units.Quantity, astropy.units.Quantity]:
                    Signal and variance rates in 1/s, one row per hypothetical candidate.
            """
            sInds = np.atleast_1d(sInds)

            if (
                sInds.ndim != 1
                or sInds.size == 0
                or not np.issubdtype(sInds.dtype, np.integer)
                or np.any(sInds < 0)
                or np.any(sInds >= len(TL.dist))
            ):
                raise ValueError("Invalid target indices.")

            n_candidates = sInds.size

            def per_candidate(value, name):
                """Broadcast scalar reference inputs to candidates.

                Args:
                    value (array-like or None):
                        Scalar, vector or None to broadcast.
                    name (str):
                        Input name for validation errors.

                Returns:
                    list or numpy.ndarray:
                        One value for each candidate.
                """
                if value is None:
                    return [None] * n_candidates

                values = np.atleast_1d(value)

                if values.shape == (1,):
                    return [values[0]] * n_candidates

                if values.shape != (n_candidates,):
                    raise ValueError(f"{name} must match candidate count.")

                return values

            contrasts = per_candidate(dMag, "dMag")
            separations = per_candidate(WA, "WA")
            local_zodi = per_candidate(fZ, "fZ")
            exozodi = per_candidate(JEZ, "JEZ")

            wavelengths, bin_widths = self.get_spectral_bins_from_mode(mode)

            signal_rows = []
            variance_rows = []

            for i, sInd in enumerate(sInds):
                context = dict(
                    reference_context(
                        TL,
                        sInd,
                        local_zodi[i],
                        exozodi[i],
                        mode,
                        TK,
                    )
                )

                temperature = context.pop("temperature")
                position_angle = context.pop("position_angle")

                if context.get("nEZ") is None:
                    raise ValueError("Reference observations require explicit nEZ.")

                separation = separations[i].to_value(u.rad)
                angle = position_angle.to_value(u.rad)

                if (
                    not np.isfinite(separation)
                    or separation < 0
                    or not np.isfinite(angle)
                ):
                    raise ValueError("Invalid planet sky position.")

                planet_position = (
                    np.array(
                        [
                            [
                                separation * np.cos(angle),
                                separation * np.sin(angle),
                            ]
                        ]
                    )
                    * u.rad
                )

                stellar_spectrum = TL.blackbody_photon_flux_density(
                    wavelengths,
                    TL.Teff[sInd],
                    TL.radius[sInd],
                    TL.dist[sInd],
                )

                planet_spectrum = TL.PlanetPhysicalModel.get_spectrum_from_dmag(
                    wavelengths,
                    bin_widths,
                    stellar_spectrum,
                    contrasts[i],
                    temperature,
                )

                result = evaluate_observation(
                    TL,
                    sInd=int(sInd),
                    wavelengths=wavelengths,
                    bin_widths=bin_widths,
                    planet_sky_positions=planet_position,
                    planet_spectral_fluxes=planet_spectrum,
                    stellar_angular_radius=TL.diameter[sInd] / 2,
                    stellar_spectral_flux=stellar_spectrum[0],
                    mode=mode,
                    integration_time=1 * u.s,
                    **context,
                )

                signal_rows.append(result["signal_rates"])
                variance_rows.append(result["noise_variance_rates"])

            return (
                np.concatenate(signal_rows, axis=0),
                np.concatenate(variance_rows, axis=0),
            )

        return provider

    def _get_life_spectral_rates(self, TL, sInds, fZ, JEZ, dMag, WA, mode, TK):
        """Obtain observation-specific spectral rates.

        A callable life_rate_provider must be attached to this
        instance. It receives the standard EXOSIMS observation
        arguments and returns the spectral rates.

        Args:
            TL (TargetList):
                Target list supplying stellar properties.
            sInds (array-like):
                Indices of target stars.
            fZ (astropy.units.Quantity or None):
                Local-zodi input supplied to the rate provider, in 1/arcsec2 when
                specified.
            JEZ (astropy.units.Quantity or None):
                Exozodi intensity input to the rate provider, in photon / (s m2 arcsec2)
                when specified.
            dMag (float or array-like):
                Band-integrated planet/star photon-flux contrast in magnitudes.
            WA (astropy.units.Quantity):
                Planet angular separation from the host star.
            mode (dict):
                EXOSIMS observing-mode configuration.
            TK (TimeKeeping or None):
                Optional mission-time context.

        Returns:
            tuple[astropy.units.Quantity, astropy.units.Quantity, astropy.units.Quantity]:
                Signal, variance and systematic rates in 1/s, each shape (n_candidates,
                n_channels).

        Notes:
            The provider is responsible for constructing the
            thermal-IR observation. This method does not generate
            stellar or planetary spectra.
        """
        provider = getattr(self, "life_rate_provider", None)

        if not callable(provider):
            raise NotImplementedError(
                "LIFE requires observation-specific spectral rates. "
                "Attach a callable life_rate_provider before using "
                "the standard EXOSIMS OpticalSystem interfaces."
            )

        result = provider(TL, sInds, fZ, JEZ, dMag, WA, mode, TK)

        if not isinstance(result, (tuple, list)) or len(result) not in (2, 3):
            raise ValueError(
                "life_rate_provider must return (signal, variance) "
                "or (signal, variance, systematic)."
            )

        signal, variance = result[:2]
        systematic = result[2] if len(result) == 3 else None

        for name, value in (
            ("signal", signal),
            ("variance", variance),
        ):
            if not isinstance(value, u.Quantity):
                raise TypeError(f"{name} must be an Astropy Quantity.")

        signal = signal.to(1 / u.s)
        variance = variance.to(1 / u.s)

        if (
            signal.ndim != 2
            or signal.shape[0] == 0
            or signal.shape[1] == 0
            or variance.shape != signal.shape
        ):
            raise ValueError(
                "signal and variance must have identical, nonempty "
                "(n_candidates, n_channels) shapes."
            )

        if systematic is None:
            systematic = np.zeros(signal.shape) / u.s
        elif not isinstance(systematic, u.Quantity):
            raise TypeError("systematic must be an Astropy Quantity.")
        else:
            systematic = systematic.to(1 / u.s)

        if systematic.shape != signal.shape:
            raise ValueError("systematic must match the signal shape.")

        s = signal.to_value(1 / u.s)
        v = variance.to_value(1 / u.s)
        csp = systematic.to_value(1 / u.s)

        if (
            not np.all(np.isfinite(s))
            or not np.all(np.isfinite(v))
            or not np.all(np.isfinite(csp))
            or np.any(v < 0)
            or np.any(csp < 0)
        ):
            raise ValueError("Signal and noise rates must be finite and valid.")

        if np.any((v == 0) & (s != 0)):
            raise ValueError("Nonzero signal requires positive variance.")

        return signal, variance, systematic

    def Cp_Cb_Csp(
        self,
        TL,
        sInds,
        fZ,
        JEZ,
        dMag,
        WA,
        mode,
        returnExtra=False,
        TK=None,
    ):
        """Return SNR-equivalent count rates for photon-noise-only LIFE.

        The effective signal rate is defined by

            C_p**2 / C_b = sum_i(S_i**2 / V_i).

        C_b is the sum of independent noise-variance rates.
        C_p is an effective matched-filter signal, not the
        physical planet photon count rate.

        The mapping preserves the spectral SNR for all positive
        integration times when systematic rates are zero.

        Args:
            TL (TargetList):
                Target list supplying stellar properties.
            sInds (array-like):
                Indices of target stars.
            fZ (astropy.units.Quantity or None):
                Local-zodi input supplied to the rate provider, in 1/arcsec2 when
                specified.
            JEZ (astropy.units.Quantity or None):
                Exozodi intensity input to the rate provider, in photon / (s m2 arcsec2)
                when specified.
            dMag (float or array-like):
                Band-integrated planet/star photon-flux contrast in magnitudes.
            WA (astropy.units.Quantity):
                Planet angular separation from the host star.
            mode (dict):
                EXOSIMS observing-mode configuration.
            returnExtra (bool):
                Request extra per-source rates; True is not supported.
            TK (TimeKeeping or None):
                Optional mission-time context.

        Returns:
            tuple[astropy.units.Quantity, astropy.units.Quantity, astropy.units.Quantity]:
                SNR-equivalent signal, total variance and zero systematic rates in 1/s,
                one value per candidate.
        """
        if returnExtra:
            raise NotImplementedError(
                "LIFE returnExtra needs a validated per-source " "rate breakdown."
            )

        signal, variance, systematic = self._get_life_spectral_rates(
            TL, sInds, fZ, JEZ, dMag, WA, mode, TK
        )

        if np.any(systematic.to_value(1 / u.s) != 0):
            raise NotImplementedError(
                "A single (C_p, C_b, C_sp) triple cannot generally "
                "preserve LIFE's multi-channel SNR with "
                "systematic noise."
            )

        s = signal.to_value(1 / u.s)
        v = variance.to_value(1 / u.s)

        total_variance = np.sum(v, axis=1)

        if np.any(total_variance <= 0):
            raise ValueError("Total noise variance rate must be positive.")

        weighted_snr_rate = np.zeros_like(s)

        np.divide(
            s**2,
            v,
            out=weighted_snr_rate,
            where=v > 0,
        )

        coefficient = np.sum(weighted_snr_rate, axis=1)

        C_b = total_variance / u.s
        C_p = np.sqrt(coefficient * total_variance) / u.s
        C_sp = np.zeros_like(coefficient) / u.s

        return C_p, C_b, C_sp

    def calc_intTime(self, TL, sInds, fZ, JEZ, dMag, WA, mode, TK=None):
        """Compute spectral LIFE integration times in days.

        Preserves the EXOSIMS method signature while using
        the LIFE spectral matched-filter calculation directly.

        Args:
            TL (TargetList):
                Target list supplying stellar properties.
            sInds (array-like):
                Indices of target stars.
            fZ (astropy.units.Quantity or None):
                Local-zodi input supplied to the rate provider, in 1/arcsec2 when
                specified.
            JEZ (astropy.units.Quantity or None):
                Exozodi intensity input to the rate provider, in photon / (s m2 arcsec2)
                when specified.
            dMag (float or array-like):
                Band-integrated planet/star photon-flux contrast in magnitudes.
            WA (astropy.units.Quantity):
                Planet angular separation from the host star.
            mode (dict):
                EXOSIMS observing-mode configuration.
            TK (TimeKeeping or None):
                Optional mission-time context.

        Returns:
            astropy.units.Quantity:
                Required integration times in days, NaN for unreachable SNR thresholds.
        """
        signal, variance, systematic = self._get_life_spectral_rates(
            TL, sInds, fZ, JEZ, dMag, WA, mode, TK
        )

        return self.calc_life_int_time(
            signal,
            variance,
            snr_threshold=mode["SNR"],
            systematic_rates=systematic,
        ).to(u.day)

    def calc_dMag_per_intTime(
        self,
        intTimes,
        TL,
        sInds,
        fZ,
        JEZ,
        WA,
        mode,
        C_b=None,
        C_sp=None,
        TK=None,
        analytic_only=False,
    ):
        """Calculate limiting dMag using LIFE's spectral SNR model.

        The external rate provider supplies the planet's thermal
        spectrum and all wavelength-dependent photon/noise rates.

        dMag is defined as the band-integrated planet/star photon
        flux ratio, with a fixed normalized planetary spectral shape.

        The spectral template can initially be a blackbody and later
        be replaced by an atmospheric spectrum.

        Args:
            intTimes (astropy.units.Quantity):
                Integration time, scalar or one value per target.
            TL (TargetList):
                Target list supplying stellar properties.
            sInds (array-like):
                Indices of target stars.
            fZ (astropy.units.Quantity or None):
                Local-zodi input supplied to the rate provider, in 1/arcsec2 when
                specified.
            JEZ (astropy.units.Quantity or None):
                Exozodi intensity input to the rate provider, in photon / (s m2 arcsec2)
                when specified.
            WA (astropy.units.Quantity):
                Planet angular separation from the host star.
            mode (dict):
                EXOSIMS observing-mode configuration.
            C_b (astropy.units.Quantity or None):
                Cached scalar background rate; unsupported for LIFE spectral inversion.
            C_sp (astropy.units.Quantity or None):
                Cached scalar systematic rate; unsupported for LIFE spectral inversion.
            TK (TimeKeeping or None):
                Optional mission-time context.
            analytic_only (bool):
                Request an analytic solution; True is unsupported.

        Returns:
            numpy.ndarray:
                Limiting thermal contrast per target in magnitudes; NaN if unreachable.
        """
        if analytic_only:
            raise NotImplementedError("LIFE uses numerical spectral dMag inversion.")

        if C_b is not None or C_sp is not None:
            raise NotImplementedError(
                "LIFE requires spectral rates, not cached scalar rates."
            )

        if not isinstance(intTimes, u.Quantity):
            raise TypeError("intTimes must be an Astropy Quantity.")

        sInds = np.atleast_1d(sInds)
        n_targets = len(sInds)

        if n_targets == 0:
            return np.array([])

        times = np.asarray(intTimes.to_value(u.s), dtype=float)

        if times.ndim == 0:
            times = np.full(n_targets, float(times))
        elif times.shape != (n_targets,):
            raise ValueError("Integration times must match target count.")

        threshold = float(mode["SNR"])

        if not np.isfinite(threshold) or threshold <= 0:
            raise ValueError("SNR threshold must be positive.")

        valid = np.isfinite(times) & (times > 0)
        safe_times = np.where(valid, times, 1.0)

        def evaluate_snr(dmags):
            """Evaluate LIFE SNR for a trial dMag at each target.

            Args:
                dmags (numpy.ndarray):
                    Trial delta magnitudes, one per target.

            Returns:
                numpy.ndarray:
                    Trial spectral SNR per target.
            """
            signal, variance, systematic = self._get_life_spectral_rates(
                TL, sInds, fZ, JEZ, dmags, WA, mode, TK
            )

            if signal.shape[0] != n_targets:
                raise ValueError("Rate provider must return one row per target.")

            s = signal.to_value(1 / u.s)
            v = variance.to_value(1 / u.s)
            csp = systematic.to_value(1 / u.s)

            t = safe_times[:, None]

            numerator = (s * t) ** 2
            denominator = v * t + (csp * t) ** 2

            if np.any((denominator == 0) & (numerator > 0)):
                raise ValueError("Nonzero signal requires positive noise variance.")

            contributions = self.calc_life_channel_snr_squared(numerator, denominator)

            return np.sqrt(np.sum(contributions, axis=1))

        # Smaller dMag corresponds to a brighter planet.
        bright = np.full(n_targets, -40.0)
        faint = np.full(n_targets, 80.0)

        # Check whether the detection threshold is bracketed.
        snr_bright = evaluate_snr(bright)
        snr_faint = evaluate_snr(faint)

        bracketed = valid & (snr_bright >= threshold) & (snr_faint <= threshold)

        # Numerical inversion using bisection.
        # Valid for planet-dependent photon shot noise.
        for _ in range(50):
            middle = 0.5 * (bright + faint)

            snr_middle = evaluate_snr(middle)
            detectable = snr_middle >= threshold

            bright = np.where(
                bracketed & detectable,
                middle,
                bright,
            )

            faint = np.where(
                bracketed & ~detectable,
                middle,
                faint,
            )

        result = 0.5 * (bright + faint)

        return np.where(bracketed, result, np.nan)

    def ddMag_dt(
        self,
        intTimes,
        TL,
        sInds,
        fZ,
        JEZ,
        WA,
        mode,
        C_b=None,
        C_sp=None,
        TK=None,
    ):
        """Calculate the derivative of limiting dMag with time.

        Uses a centered finite difference of calc_dMag_per_intTime.

        Args:
            intTimes (astropy.units.Quantity):
                Integration time, scalar or one value per target.
            TL (TargetList):
                Target list supplying stellar properties.
            sInds (array-like):
                Indices of target stars.
            fZ (astropy.units.Quantity or None):
                Local-zodi input supplied to the rate provider, in 1/arcsec2 when
                specified.
            JEZ (astropy.units.Quantity or None):
                Exozodi intensity input to the rate provider, in photon / (s m2 arcsec2)
                when specified.
            WA (astropy.units.Quantity):
                Planet angular separation from the host star.
            mode (dict):
                EXOSIMS observing-mode configuration.
            C_b (astropy.units.Quantity or None):
                Cached scalar background rate; unsupported for LIFE spectral inversion.
            C_sp (astropy.units.Quantity or None):
                Cached scalar systematic rate; unsupported for LIFE spectral inversion.
            TK (TimeKeeping or None):
                Optional mission-time context.

        Returns:
            astropy.units.Quantity:
                Derivative of limiting contrast in 1/s; NaN when invalid.
        """
        if not isinstance(intTimes, u.Quantity):
            raise TypeError("intTimes must be an Astropy Quantity.")

        sInds = np.atleast_1d(sInds)

        times = np.asarray(intTimes.to_value(u.s), dtype=float)

        if times.ndim == 0:
            times = np.full(len(sInds), float(times))
        elif times.shape != (len(sInds),):
            raise ValueError("Integration times must match target count.")

        valid = np.isfinite(times) & (times > 0)
        safe_times = np.where(valid, times, 1.0)

        # Relative step of 0.1%.
        dt = 1e-3 * safe_times

        kwargs = {
            "C_b": C_b,
            "C_sp": C_sp,
            "TK": TK,
        }

        dmag_plus = self.calc_dMag_per_intTime(
            (safe_times + dt) * u.s,
            TL,
            sInds,
            fZ,
            JEZ,
            WA,
            mode,
            **kwargs,
        )

        dmag_minus = self.calc_dMag_per_intTime(
            (safe_times - dt) * u.s,
            TL,
            sInds,
            fZ,
            JEZ,
            WA,
            mode,
            **kwargs,
        )

        derivative = (dmag_plus - dmag_minus) / (2.0 * dt)

        return np.where(valid, derivative, np.nan) / u.s

    def calc_saturation_dMag(self, TL, sInds, fZ, JEZ, WA, mode, TK=None):
        """Reject an unsupported coronagraphic saturation threshold.

        Args:
            TL (TargetList):
                Target list supplying stellar properties.
            sInds (array-like):
                Indices of target stars.
            fZ (astropy.units.Quantity or None):
                Local-zodi input supplied to the rate provider, in 1/arcsec2 when
                specified.
            JEZ (astropy.units.Quantity or None):
                Exozodi intensity input to the rate provider, in photon / (s m2 arcsec2)
                when specified.
            WA (astropy.units.Quantity):
                Planet angular separation from the host star.
            mode (dict):
                EXOSIMS observing-mode configuration.
            TK (TimeKeeping or None):
                Optional mission-time context.

        Raises:
            NotImplementedError:
                The LIFE-specific implementation is not available.
        """
        raise NotImplementedError(
            "No finite LIFE systematic floor is defined; "
            "an inherited contrast-limited saturation dMag "
            "would be unphysical."
        )
