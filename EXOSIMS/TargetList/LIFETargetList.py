"""LIFE-specific EXOSIMS target-list inputs and stellar blackbody fluxes.

The LIFE catalog uses physical stellar properties without reconstructing
optical photometry. Thermal exozodi reference intensities preserve the
EXOSIMS JEZ0 interface. Reference thermal detection limits and population
completeness use the LIFE-specific optical and completeness models.
"""

import astropy.units as u
import numpy as np
from astropy.coordinates import BarycentricMeanEcliptic
from scipy.integrate import trapezoid

from EXOSIMS.PlanetPhysicalModel.LIFEPlanetPhysicalModel import blackbody_photons_si
from EXOSIMS.Prototypes.TargetList import TargetList
from EXOSIMS.util.get_module import get_module


def reference_rotation_angles(config):
    """Resolve explicit degrees or a uniform full-rotation sample count.

    Args:
        config (dict): Reference observing conditions.

    Returns:
        array-like: Rotation angles in degrees, excluding the repeated
            endpoint at 360 degrees when generated.
    """
    explicit = "rotation_angles_deg" in config
    sampled = "rotation_samples" in config
    if explicit == sampled:
        raise ValueError(
            "Specify exactly one of rotation_angles_deg or rotation_samples."
        )
    if explicit:
        return config["rotation_angles_deg"]

    count = config["rotation_samples"]
    if (
        isinstance(count, (bool, np.bool_))
        or not isinstance(count, (int, np.integer))
        or count <= 0
    ):
        raise ValueError("rotation_samples must be a positive integer.")
    return np.linspace(0.0, 360.0, count, endpoint=False)


class _CatalogOnlyReady(Exception):
    """Signal completion of physical stellar initialization."""


class LIFETargetList(TargetList):
    """TargetList using catalogued LTC4 physical stellar properties.

    No V-band photometry is fabricated, and stellar masses are taken from LTC4.
    Catalog-only construction stops at ``calc_all_JEZ0``.
    When both populations use verified presets, the target list automatically
    selects their generating stars unless cherryPickStars is explicitly set.
    Full construction initializes thermal exozodi reference intensities,
    reference detection limits and physical population completeness.

    Inherited constructor options and attributes are documented in the parent class.

    Args:
        *args (tuple):
            Positional arguments passed to the inherited constructor.
        optional_filters (dict or None):
            Filter options. Population completeness filtering is optional;
            the legacy outside-IWA filter is disabled.
        catalog_only (bool):
            Stop after physical stellar initialization without calculating
            detection limits or population completeness.
        life_reference_observation (dict or None):
            Reference observing conditions for sensitivity calculations.
            Specify either rotation_angles_deg (degrees) or rotation_samples
            (positive integer, uniformly spaced over [0, 360) degrees).
            temperature_K is in kelvin, position_angle_deg and
            local_zodi_longitude_deg are in degrees, nEZ is in zodis,
            and detector_pixels_per_output is a dimensionless pixel count.
            Optional sky_positions_rad and pixel_solid_angles_sr are in
            radians and steradians; rotation_fractions are dimensionless.
            None leaves the reference provider unconfigured.
        **specs (dict):
            Configuration passed to the inherited EXOSIMS module.

    Attributes:
        _catalog_only (bool):
            Whether to use the physical-catalog checkpoint.
        catalog_atts (list):
            Names of stored catalog attributes.
        required_catalog_atts (list):
            Names of required physical catalog attributes.
        MsEst (astropy.units.Quantity):
            Catalog stellar mass estimates in solar masses.
        MsTrue (astropy.units.Quantity):
            Copy of the catalog stellar masses.
        hasKnownPlanet (numpy.ndarray):
            False-valued flag array in catalog-only mode; no archive query is
            performed.
        life_reference_context (callable):
            Provider of reference observing conditions, when configured.
        system_fbeta (numpy.ndarray):
            Unit-valued dust inclination factors for the face-on LIFE dust model.
    """

    def __init__(
        self,
        *args,
        optional_filters=None,
        catalog_only=False,
        life_reference_observation=None,
        **specs,
    ):
        """Initialize LIFE stellar properties without legacy detection physics.

        Args:
            *args (tuple):
                Positional arguments passed to the inherited constructor.
            optional_filters (dict or None):
                Filter options. Population completeness filtering is optional;
                the legacy outside-IWA filter is disabled.
            catalog_only (bool):
                Stop after physical stellar initialization without calculating
                detection limits or population completeness.
            life_reference_observation (dict or None):
                Explicit reference observing conditions for sensitivity
                calculations. None leaves the reference provider unconfigured.
            **specs (dict):
                Configuration passed to the inherited EXOSIMS module.
        """
        if life_reference_observation is not None and not catalog_only:
            for name in ("int_dMag", "int_WA"):
                if specs.get(name) is None:
                    raise ValueError(
                        f"LIFE reference observations require explicit {name}."
                    )
                if np.size(specs[name]) != 1:
                    raise ValueError(f"LIFE reference {name} must be a scalar.")

        filters = {} if optional_filters is None else dict(optional_filters)

        if filters.get("outside_IWA_filter", {}).get("enabled", False):
            raise NotImplementedError(
                "outside_IWA_filter requires a LIFE-specific implementation."
            )

        filters["outside_IWA_filter"] = {"enabled": False}
        filters.setdefault("completeness_filter", {"enabled": False})

        if catalog_only:
            if specs.get("filterBinaries", True):
                raise ValueError("catalog_only requires filterBinaries=False.")

            active = [
                name for name, config in filters.items() if config.get("enabled", False)
            ]
            if active:
                raise ValueError(
                    f"catalog_only does not support active filters: {active}"
                )

            if (
                specs.get("getKnownPlanets", False)
                or specs.get("filter_for_char", False)
                or specs.get("earths_only", False)
            ):
                raise ValueError(
                    "catalog_only does not support known-planet queries "
                    "or characterization filtering."
                )

        # Let the parent construct the binary filter when its explicit
        # configuration duplicates the filterBinaries setting.
        if not args and filters.get("binary_filter") == {
            "enabled": bool(specs.get("filterBinaries", True))
        }:
            filters.pop("binary_filter")

        self._catalog_only = bool(catalog_only)

        try:
            super().__init__(
                *args,
                optional_filters=filters,
                life_reference_observation=life_reference_observation,
                **specs,
            )
        except _CatalogOnlyReady:
            if not self._catalog_only:
                raise

            self.hasKnownPlanet = np.zeros(self.nStars, dtype=bool)
            self.catalog_atts.append("hasKnownPlanet")
            self._outspec["nStars"] = self.nStars
            self._outspec["catalog_only"] = True

    def set_catalog_attributes(self):
        """Require LIFE physical inputs, not unavailable optical magnitudes."""
        self.catalog_atts = list(self.StarCatalog.catalog_atts)
        self.required_catalog_atts = [
            "Name",
            "L",
            "coords",
            "dist",
            "Binary_Cut",
            "Teff",
            "radius",
            "mass",
            "diameter",
        ]
        missing = set(self.required_catalog_atts) - set(self.catalog_atts)
        if missing:
            raise ValueError(
                f"LIFEStarCatalog is missing attributes: {sorted(missing)}"
            )

    def _select_population_targets(self):
        """Infer target names from verified presets unless explicitly selected.

        Preserve stellar-catalog order and spelling. Planning and evaluation
        presets must cover the same generating stars; each population retains
        its own Nstar identifiers. Custom catalogs keep native selection.
        """
        if getattr(self, "cherryPickStars", None) is not None:
            return

        evaluation = getattr(self, "PlanetPopulation", None)
        completeness = getattr(self, "Completeness", None)
        planning = getattr(completeness, "PlanetPopulation", None)
        if not all(
            getattr(pop, "_ppop_catalog_identifier", None)
            for pop in (evaluation, planning)
        ):
            return

        expected = set(evaluation._ppop_star_names_by_id.values())
        if expected != set(planning._ppop_star_names_by_id.values()):
            raise ValueError("LIFE planning and evaluation preset stars disagree.")

        names = []
        found = set()
        for name in self.Name:
            normalized = evaluation._normalize_star_name(name)
            if normalized not in expected:
                continue
            if normalized in found:
                raise ValueError(f"Duplicate LIFE stellar catalog match: {name}")
            names.append(str(name))
            found.add(normalized)

        if found != expected:
            raise ValueError(
                "LIFE stellar catalog is missing preset stars: "
                f"{sorted(expected - found)}"
            )

        # The parent applies cherryPickStars after importing catalog attributes.
        self.cherryPickStars = names
        self._outspec["cherryPickStars"] = names

    def populate_target_list(self, **specs):
        """Populate stellar properties and configure reference observations.

        Args:
            **specs (dict):
                EXOSIMS mission configuration containing the observatory
                geometry and optional LIFE reference observing conditions.
        """
        super().populate_target_list(**specs)
        self._select_population_targets()

        config = specs.get("life_reference_observation")
        self._outspec["life_reference_observation"] = config
        self._life_target_baseline_config = None

        if config is None:
            return

        if not isinstance(config, dict):
            raise TypeError("life_reference_observation must be a dictionary.")

        required = {
            "temperature_K",
            "position_angle_deg",
            "nEZ",
            "local_zodi_longitude_deg",
            "detector_pixels_per_output",
        }

        optional = {
            "rotation_angles_deg",
            "rotation_samples",
            "rotation_fractions",
            "sky_positions_rad",
            "pixel_solid_angles_sr",
            "baseline_policy",
        }

        missing = required - config.keys()
        if missing:
            raise ValueError(
                f"Missing LIFE reference observation inputs: {sorted(missing)}"
            )

        unexpected = config.keys() - required - optional
        if unexpected:
            raise ValueError(
                f"Unknown LIFE reference observation inputs: {sorted(unexpected)}"
            )

        rotation_angles = reference_rotation_angles(config)

        geometry_keys = (
            "nulling_baseline",
            "baseline_ratio",
            "nulling_baseline_range",
            "imaging_baseline_range",
        )

        missing_geometry = set(geometry_keys) - specs.keys()
        if missing_geometry:
            raise ValueError(
                "Reference observations require explicit mission geometry: "
                f"{sorted(missing_geometry)}"
            )

        observatory_class = get_module(
            specs["modules"]["Observatory"],
            "Observatory",
            silent=True,
        )

        temperature = float(config["temperature_K"])
        nEZ = float(config["nEZ"])

        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("Reference planet temperature must be positive.")

        if not np.isfinite(nEZ) or nEZ < 0:
            raise ValueError("Reference nEZ must be finite and nonnegative.")

        sky_positions = config.get("sky_positions_rad")
        pixel_solid_angles = config.get("pixel_solid_angles_sr")

        if (sky_positions is None) != (pixel_solid_angles is None):
            raise ValueError("Specify both sky positions and pixel solid angles.")

        baseline_policy = config.get("baseline_policy", "fixed")
        if baseline_policy not in ("fixed", "lifesim_ms_hz"):
            raise ValueError("Unknown LIFE baseline policy.")
        if baseline_policy == "lifesim_ms_hz":
            self._life_target_baseline_config = {
                key: specs[key] for key in geometry_keys
            }

        self.life_reference_context = self.make_life_reference_context(
            observatory_class,
            baseline_policy=baseline_policy,
            **{key: specs[key] for key in geometry_keys},
            rotation_angles=u.Quantity(rotation_angles, u.deg),
            temperature=temperature * u.K,
            position_angle=float(config["position_angle_deg"]) * u.deg,
            nEZ=nEZ,
            local_zodi_longitude=(float(config["local_zodi_longitude_deg"]) * u.deg),
            detector_pixels_per_output=config["detector_pixels_per_output"],
            sky_positions=(
                None if sky_positions is None else u.Quantity(sky_positions, u.rad)
            ),
            pixel_solid_angles=(
                None
                if pixel_solid_angles is None
                else u.Quantity(pixel_solid_angles, u.sr)
            ),
            rotation_fractions=config.get("rotation_fractions"),
        )

        self.OpticalSystem.life_rate_provider = (
            self.OpticalSystem.make_life_rate_provider(self.life_reference_context)
        )

    def fillPhotometryVals(self):
        """Preserve catalog properties without synthesizing optical magnitudes."""
        if self.fillPhotometry or self.fillMissingBandMags:
            raise ValueError(
                "LIFETargetList does not synthesize optical photometry. "
                "Set fillPhotometry=False and fillMissingBandMags=False."
            )

    def stellar_mass(self):
        """Use LTC4 stellar masses instead of a V-band mass-luminosity fit."""
        self.MsEst = self.mass.to(u.Msun).copy()
        self.MsTrue = self.MsEst.copy()
        for name in ("MsEst", "MsTrue"):
            if name not in self.catalog_atts:
                self.catalog_atts.append(name)

    def gen_Omegas(self, Orange):
        """Generate and register system ascending-node longitudes.

        Args:
            Orange (astropy.units.Quantity):
                Lower and upper limits of the ascending-node longitude.

        Returns:
            astropy.units.Quantity:
                System ascending-node longitudes in degrees, shape
                (n_stars,).

        Notes:
            Preserve the inherited generation algorithm while registering
            systemOmega for subsequent TargetList filtering.
        """
        omegas = super().gen_Omegas(Orange)

        if "systemOmega" not in self.catalog_atts:
            self.catalog_atts.append("systemOmega")

        return omegas

    def genStarCatalogHex(self):
        """Separate LIFE blackbody caches from legacy optical-template caches.

        Returns:
            str:
                LIFE-prefixed stellar catalog cache identifier.
        """
        return f"LIFE_BB_v1_{super().genStarCatalogHex()}"

    @staticmethod
    def blackbody_photon_flux_density(wavelengths, temperatures, radii, distances):
        """Return stellar photon flux per unit wavelength at the observer.

        Implements F_lambda = pi B_lambda(T) (R/d)^2, expressed in photons.

        Args:
            wavelengths (astropy.units.Quantity):
                One-dimensional wavelengths in length units.
            temperatures (astropy.units.Quantity):
                Stellar temperatures in K.
            radii (astropy.units.Quantity):
                Stellar radii.
            distances (astropy.units.Quantity):
                Stellar distances; stellar arrays must have matching shapes.

        Returns:
            astropy.units.Quantity:
                Photon flux density, shape (n_stars, n_wavelengths), in photon / (s m2
                m).
        """
        wavelength_m = np.atleast_1d(wavelengths.to_value(u.m))
        temperature_k = np.atleast_1d(temperatures.to_value(u.K))
        radius_m = np.atleast_1d(radii.to_value(u.m))
        distance_m = np.atleast_1d(distances.to_value(u.m))

        if wavelength_m.ndim != 1:
            raise ValueError("wavelengths must be one-dimensional")
        if not (temperature_k.shape == radius_m.shape == distance_m.shape):
            raise ValueError(
                "temperatures, radii, and distances must have matching shapes"
            )
        if (
            not np.all(np.isfinite(wavelength_m) & (wavelength_m > 0))
            or not np.all(np.isfinite(temperature_k) & (temperature_k > 0))
            or not np.all(np.isfinite(radius_m) & (radius_m > 0))
            or not np.all(np.isfinite(distance_m) & (distance_m > 0))
        ):
            raise ValueError(
                "wavelength, temperature, radius, and distance must be finite and positive"
            )

        photons = blackbody_photons_si(
            wavelength_m,
            temperature_k,
            radius_m,
            distance_m,
            divide="ignore",
            invalid="ignore",
        )

        return photons * (u.photon / (u.s * u.m**3))

    def starFlux(self, sInds, mode):
        """Return band-integrated stellar blackbody photon flux [ph/(s m2)].

        Uses the physical LTC4 stellar parameters, not optical magnitudes.
        The instrument bandpass is applied over the explicitly configured LIFE
        wavelength interval (specified in nanometres in the observing mode).

        Args:
            sInds (array-like):
                Target indices.
            mode (dict):
                EXOSIMS observing-mode configuration.

        Returns:
            astropy.units.Quantity:
                Band-integrated stellar photon flux in photon / (s m2), one value per
                requested target.
        """
        sInds = np.atleast_1d(np.asarray(sInds, dtype=int))
        if np.any((sInds < 0) | (sInds >= self.nStars)):
            raise IndexError("stellar index is outside the TargetList")

        if not all(
            key in mode
            for key in ("hex", "bandpass", "LIFE_lambda_min", "LIFE_lambda_max")
        ):
            raise ValueError(
                "LIFE mode requires hex, bandpass, LIFE_lambda_min and LIFE_lambda_max"
            )

        flux_unit = u.photon / (u.s * u.m**2)
        if mode["hex"] not in self.star_fluxes:
            self.star_fluxes[mode["hex"]] = np.full(self.nStars, np.nan) * flux_unit

        missing = np.unique(sInds[np.isnan(self.star_fluxes[mode["hex"]][sInds].value)])
        if missing.size:
            lower = float(mode["LIFE_lambda_min"])
            upper = float(mode["LIFE_lambda_max"])
            if (
                not np.isfinite(lower)
                or not np.isfinite(upper)
                or lower <= 0
                or upper <= lower
            ):
                raise ValueError(
                    "LIFE wavelength bounds must be finite, positive and increasing"
                )

            wavelengths = np.linspace(lower, upper, 257) * u.nm
            response = mode["bandpass"](wavelengths)
            if isinstance(response, u.Quantity):
                response = response.to_value(u.dimensionless_unscaled)
            response = np.asarray(response, dtype=float)
            if response.shape != (wavelengths.size,) or not np.all(
                np.isfinite(response)
            ):
                raise ValueError("bandpass must return one finite value per wavelength")
            if np.any((response < 0) | (response > 1)):
                raise ValueError("bandpass transmission must lie between zero and one")

            density = self.blackbody_photon_flux_density(
                wavelengths,
                self.Teff[missing],
                self.radius[missing],
                self.dist[missing],
            )
            values = trapezoid(
                density.to_value(u.photon / (u.s * u.m**3)) * response[None, :],
                x=wavelengths.to_value(u.m),
                axis=1,
            )
            self.star_fluxes[mode["hex"]][missing] = values * flux_unit

        return self.star_fluxes[mode["hex"]][sInds]

    def life_nulling_baseline_for_target(self, sInd):
        """Return the LIFEsim MS-HZ nulling baseline, or None in fixed mode.

        Use only known stellar properties, not the simulated planet positions.
        HZ coefficients and the luminosity convention follow LIFEsim's
        single_habitable_zone('MS'); modulation factor and reference wavelength
        follow its adjust_bl_to_hz search prescription.

        Args:
            sInd (int): Target index.

        Returns:
            astropy.units.Quantity or None:
                Nulling baseline in meters, or None for fixed geometry.
        """
        cfg = getattr(self, "_life_target_baseline_config", None)
        if cfg is None:
            return None
        temperature = float(self.Teff[sInd].to_value(u.K))
        radius = float(self.radius[sInd].to_value(u.Rsun))
        distance = float(self.dist[sInd].to_value(u.pc))
        if (
            not np.all(np.isfinite([temperature, radius, distance]))
            or min(temperature, radius, distance) <= 0
        ):
            raise ValueError("Invalid stellar inputs for LIFE HZ baseline.")
        dt = temperature - 5780.0
        flux_inner = np.polynomial.polynomial.polyval(
            dt, [1.7665, 1.3351e-4, 3.1515e-9, -3.3488e-12]
        )
        flux_outer = np.polynomial.polynomial.polyval(
            dt, [0.3240, 5.3221e-5, 1.4288e-9, -1.1049e-12]
        )
        if not (
            np.isfinite(flux_inner)
            and np.isfinite(flux_outer)
            and flux_inner > flux_outer > 0
        ):
            raise ValueError("Invalid MS habitable-zone flux limits.")
        luminosity = radius**2 * (temperature / 5780.0) ** 4
        hz_center_au = 0.5 * (
            np.sqrt(luminosity / flux_inner) + np.sqrt(luminosity / flux_outer)
        )
        theta = (hz_center_au / distance * u.arcsec).to_value(u.rad)
        raw = 0.589645 * 15e-6 / theta
        low, high = 0.0, np.inf
        ratio = float(cfg["baseline_ratio"])
        for key, factor in (
            ("nulling_baseline_range", 1.0),
            ("imaging_baseline_range", ratio),
        ):
            bounds = cfg[key]
            if bounds is not None:
                b = u.Quantity(bounds, u.m).to_value(u.m) / factor
                low, high = max(low, b[0]), min(high, b[1])
        if not (0 <= low <= high) or high <= 0:
            raise ValueError("Incompatible LIFE baseline limits.")
        return float(np.clip(raw, low, high)) * u.m

    @staticmethod
    def make_life_reference_context(
        observatory_class,
        *,
        nulling_baseline,
        baseline_ratio,
        nulling_baseline_range,
        imaging_baseline_range,
        rotation_angles,
        temperature,
        position_angle,
        nEZ,
        local_zodi_longitude,
        detector_pixels_per_output,
        sky_positions,
        pixel_solid_angles,
        rotation_fractions=None,
        baseline_policy="fixed",
    ):
        """Create reference observation conditions without observatory state.

        Args:
            observatory_class (type):
                Configured LIFE Observatory class.
            nulling_baseline (float or astropy.units.Quantity):
                Reference nulling baseline in metres.
            baseline_ratio (float):
                Imaging-to-nulling baseline ratio.
            nulling_baseline_range (tuple or None):
                Permitted nulling baseline range.
            imaging_baseline_range (tuple or None):
                Permitted imaging baseline range.
            rotation_angles (astropy.units.Quantity):
                Reference array rotation angles.
            temperature (astropy.units.Quantity):
                Reference planet temperature in kelvin.
            position_angle (astropy.units.Quantity):
                Reference planetary position angle.
            nEZ (float):
                Reference exozodiacal dust level in zodis.
            local_zodi_longitude (astropy.units.Quantity):
                Reference solar-relative ecliptic longitude.
            detector_pixels_per_output (float or numpy.ndarray):
                Effective detector pixels per channel and output.
            sky_positions (astropy.units.Quantity or None):
                Angular integration grid, when required.
            pixel_solid_angles (astropy.units.Quantity or None):
                Integration pixel solid angles, when required.
            rotation_fractions (numpy.ndarray or None):
                Exposure fractions for the reference rotations.
            baseline_policy (str):
                Reference baseline selection policy, either "fixed"
                or "lifesim_ms_hz".

        Returns:
            callable:
                Reference context provider compatible with the LIFE
                OpticalSystem spectral-rate interface.

        Notes:
            Reference conditions describe hypothetical observations.
            They do not replace actual simulated planetary properties
            or mission-time observing conditions.
        """
        if baseline_policy not in ("fixed", "lifesim_ms_hz"):
            raise ValueError("Unknown LIFE baseline policy.")
        collector_positions = observatory_class.calculate_collector_positions(
            rotation_angles,
            nulling_baseline=nulling_baseline,
            baseline_ratio=baseline_ratio,
            nulling_baseline_range=nulling_baseline_range,
            imaging_baseline_range=imaging_baseline_range,
        )

        def reference_context(TL, sInd, fZ, JEZ, mode, TK):
            """Return explicit physical reference conditions for one target.

            Args:
                TL (TargetList):
                    Target list containing stellar coordinates.
                sInd (int):
                    Target star index.
                fZ (astropy.units.Quantity or None):
                    Conventional local-zodi interface input.
                JEZ (astropy.units.Quantity or None):
                    Conventional exozodi interface input.
                mode (dict):
                    Observing mode.
                TK (TimeKeeping or None):
                    Optional conventional mission-time context.

            Returns:
                dict:
                    Reference observation inputs for LIFE spectral
                    signal and noise calculations.
            """
            background, exozodi_method, _, _ = (
                TL.OpticalSystem.get_life_background_configuration(mode)
            )

            local_method = TL.OpticalSystem.get_life_local_zodi_method(mode, background)

            if local_method == "grid" or exozodi_method == "grid":
                if sky_positions is None or pixel_solid_angles is None:
                    raise ValueError(
                        "Grid integration requires explicit sky positions "
                        "and pixel solid angles."
                    )

            ecliptic = TL.coords[sInd].transform_to(BarycentricMeanEcliptic())

            positions = collector_positions
            if baseline_policy == "lifesim_ms_hz":
                selected = TL.life_nulling_baseline_for_target(sInd)
                if selected is None:
                    raise RuntimeError("Target-dependent baseline is not configured.")
                positions = observatory_class.calculate_collector_positions(
                    rotation_angles,
                    nulling_baseline=selected,
                    baseline_ratio=baseline_ratio,
                    nulling_baseline_range=nulling_baseline_range,
                    imaging_baseline_range=imaging_baseline_range,
                )

            return {
                "temperature": temperature,
                "position_angle": position_angle,
                "nEZ": nEZ,
                "collector_positions": positions.copy(),
                "sky_positions": sky_positions,
                "pixel_solid_angles": pixel_solid_angles,
                "local_zodi_longitude": local_zodi_longitude,
                "local_zodi_latitude": ecliptic.lat,
                "detector_pixels_per_output": detector_pixels_per_output,
                "rotation_fractions": rotation_fractions,
            }

        return reference_context

    def calc_all_JEZ0(self):
        """Initialize thermal exozodi reference intensities for all modes.

        Stores band-integrated one-zodi photon surface brightness at
        1 AU for each target and observing mode.

        The reference intensities preserve the conventional EXOSIMS
        JEZ0 data structure but are not used to normalize the full
        LIFE thermal dust disk.

        Raises:
            _CatalogOnlyReady:
                Signals the intentional catalog-only initialization checkpoint.
        """
        if getattr(self, "_catalog_only", False):
            raise _CatalogOnlyReady()

        # The current LIFE dust model is face-on and axisymmetric.
        # Do not apply the inherited optical inclination correction.
        self.system_fbeta = np.ones(self.nStars)

        reference_intensities = {}

        for mode in self.OpticalSystem.observingModes:
            wavelengths, bin_widths = self.OpticalSystem.get_spectral_bins_from_mode(
                mode
            )

            reference_intensities[mode["hex"]] = u.Quantity(
                [
                    self.ZodiacalLight.get_exozodi_reference_intensity(
                        wavelengths=wavelengths,
                        bin_widths=bin_widths,
                        star_distance=self.dist[sInd],
                        star_luminosity=self.L[sInd],
                    )
                    for sInd in range(self.nStars)
                ]
            )

        self.JEZ0 = reference_intensities

    def calc_saturation_and_intCutoff_vals(self):
        """Calculate reference thermal detection limits for each target.

        Uses the configured reference observation conditions and the LIFE
        spectral-rate provider. Integration times describe hypothetical
        planets rather than planets in the selected mission realization.

        The photon-noise model has no finite systematic saturation limit.
        Cutoff completeness is calculated from the planning population
        at OpticalSystem.intCutoff. Nominal completeness is calculated
        separately by the inherited TargetList initialization sequence.

        Raises:
            ValueError:
                Reference observing conditions or sensitivity inputs are invalid.
            NotImplementedError:
                Systematic saturation or reflected-light scaling is requested.
        """
        OS = self.OpticalSystem

        if not callable(getattr(self, "life_reference_context", None)):
            raise ValueError(
                "LIFE detection limits require life_reference_observation."
            )

        if not callable(getattr(OS, "life_rate_provider", None)):
            raise ValueError("LIFE detection limits require a spectral-rate provider.")

        if not self.skipSaturationCalcs:
            raise NotImplementedError(
                "LIFE requires skipSaturationCalcs=True in the photon-noise model."
            )

        if self.scaleWAdMag:
            raise NotImplementedError(
                "LIFE does not support reflected-light scaleWAdMag scaling."
            )

        if self.int_dMag.shape != (1,) or self.int_WA.shape != (1,):
            raise ValueError("LIFE reference int_dMag and int_WA must be scalar.")

        if not np.isfinite(self.int_dMag[0]):
            raise ValueError("Reference int_dMag must be finite.")

        wa_arcsec = self.int_WA.to_value(u.arcsec)[0]

        if not np.isfinite(wa_arcsec) or wa_arcsec <= 0:
            raise ValueError("Reference int_WA must be finite and positive.")

        cutoff_days = OS.intCutoff.to_value(u.day)

        if not np.isfinite(cutoff_days) or cutoff_days <= 0:
            raise ValueError("intCutoff must be finite and positive.")

        if not callable(
            getattr(self.Completeness, "get_ppop_detection_statistics", None)
        ):
            raise NotImplementedError(
                "LIFE cutoff completeness requires physical population "
                "detection statistics."
            )

        self._outspec["int_dMag"] = float(self.int_dMag[0])
        self._outspec["int_WA"] = float(wa_arcsec)

        self.int_dMag = np.repeat(self.int_dMag, self.nStars)
        self.int_WA = np.repeat(self.int_WA, self.nStars)

        sInds = np.arange(self.nStars)
        mode = self.filter_mode

        stellar_fluxes = self.starFlux(sInds, mode)

        if np.any(~np.isfinite(stellar_fluxes.value) | (stellar_fluxes.value <= 0)):
            raise ValueError("LIFE stellar photon fluxes must be finite and positive.")

        self.saturation_dMag = np.full(self.nStars, np.nan)
        self.saturation_comp = np.full(self.nStars, np.nan)

        self.int_tmin = OS.calc_intTime(
            self,
            sInds,
            None,
            None,
            self.int_dMag,
            self.int_WA,
            mode,
        )

        self.intCutoff_dMag = OS.calc_dMag_per_intTime(
            OS.intCutoff,
            self,
            sInds,
            None,
            None,
            self.int_WA,
            mode,
        )

        self.intCutoff_comp = self.Completeness.comp_per_intTime(
            OS.intCutoff,
            self,
            sInds,
            None,
            None,
            self.int_WA,
            mode,
        )

        for name in (
            "int_dMag",
            "int_WA",
            "saturation_dMag",
            "saturation_comp",
            "int_tmin",
            "intCutoff_dMag",
            "intCutoff_comp",
        ):
            if name not in self.catalog_atts:
                self.catalog_atts.append(name)
