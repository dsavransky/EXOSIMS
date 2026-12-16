"""LIFE-specific completeness and Monte Carlo detection statistics."""

from pathlib import Path
import subprocess

import astropy.units as u
import numpy as np
from scipy.interpolate import PchipInterpolator

from EXOSIMS.Prototypes.Completeness import Completeness
from EXOSIMS.OpticalSystem.LIFEOpticalSystem import LIFEOpticalSystem
from EXOSIMS.util.LIFEDetectionCache import LIFEDetectionCache
from EXOSIMS.util.LIFEDetectionFingerprint import physical_inputs


class LIFECompleteness(Completeness):
    """LIFE completeness using thermal-IR detection calculations.

    Physical detection times are evaluated over fixed P-Pop planetary
    systems using explicit reference observing conditions.

    Conventional completeness interfaces return the probability of at
    least one detection. Expected detection counts are available through
    the LIFE-specific population statistics interface.

    Inherited constructor options and attributes are documented in the parent class.

    Args:
        minComp (float):
            Minimum completeness threshold.
        cachedir (str or None):
            Optional cache directory; None selects the EXOSIMS default.
        **specs (dict):
            Configuration passed to the inherited EXOSIMS module.
    """

    _modtype = "Completeness"

    def __init__(
        self,
        minComp=0.1,
        cachedir=None,
        life_detection_cache_dir=None,
        **specs,
    ):
        """Initialize optional persistent LIFE detection-time caching."""
        self._life_detection_cache = (
            None
            if life_detection_cache_dir is None
            else LIFEDetectionCache(life_detection_cache_dir)
        )

        self._persistent_detection_times = {}

        self.life_detection_cache_stats = {
            "memory_hits": 0,
            "disk_hits": 0,
            "misses": 0,
            "invalid_entries": 0,
        }

        super().__init__(
            minComp=minComp,
            cachedir=cachedir,
            **specs,
        )

        self._outspec["life_detection_cache_dir"] = (
            None
            if self._life_detection_cache is None
            else str(self._life_detection_cache.directory)
        )

    def _detection_cache_provenance(self):
        """Record the repository revision without using it as a cache key."""
        if hasattr(self, "_life_cache_provenance"):
            return self._life_cache_provenance

        try:
            revision = subprocess.check_output(
                [
                    "git",
                    "-C",
                    str(Path(__file__).resolve().parent),
                    "rev-parse",
                    "HEAD",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            revision = None

        self._life_cache_provenance = {
            "git_revision": revision,
        }

        return self._life_cache_provenance

    def _get_persistent_detection_times(self, TL, sInd, mode):
        """Return detection times and their physical fingerprint."""
        cache = self._life_detection_cache

        inputs = physical_inputs(self, TL, sInd, mode)
        fingerprint = cache.fingerprint(inputs)

        stats = self.life_detection_cache_stats

        if fingerprint in self._persistent_detection_times:
            stats["memory_hits"] += 1
            return (
                self._persistent_detection_times[fingerprint],
                fingerprint,
            )

        n_universes = self.PlanetPopulation.ppop_total_universes

        try:
            matrix = cache.load(inputs, n_universes)
        except (OSError, ValueError, KeyError, TypeError, EOFError):
            stats["invalid_entries"] += 1
            raise

        if matrix is None:
            stats["misses"] += 1

            calculated = self._calculate_ppop_detection_times(TL, sInd, mode)

            matrix = cache.store(
                inputs,
                calculated.to_value(u.s),
                n_universes,
                provenance=self._detection_cache_provenance(),
            )
        else:
            stats["disk_hits"] += 1

        times = u.Quantity(matrix, u.s, copy=False)

        self._persistent_detection_times[fingerprint] = times

        return times, fingerprint

    @staticmethod
    def detection_times_from_rates(
        signal_rates,
        noise_variance_rates,
        snr_threshold,
        systematic_rates=None,
    ):
        """Calculate planet detection times from LIFE spectral rates.

        Args:
            signal_rates (astropy.units.Quantity):
                Signed signal rates in 1/s, shape (n_universes, n_planet_slots,
                n_channels).
            noise_variance_rates (astropy.units.Quantity):
                Noise variance rates in 1/s, same shape as signal_rates.
            snr_threshold (float):
                Required detection SNR.
            systematic_rates (astropy.units.Quantity or None):
                Optional systematic amplitude rates in 1/s, same shape.

        Returns:
            astropy.units.Quantity:
                Detection times, shape (n_universes, n_planet_slots), in seconds;
                positive infinity denotes unreachable detection.

        Notes:
            Each row represents one simulated universe for one target.
            Photon rates must already include the appropriate LIFE
            transmission, rotation, spectral and background calculations.
        """
        if not isinstance(signal_rates, u.Quantity):
            raise TypeError("signal_rates must be an Astropy Quantity.")

        if (
            signal_rates.ndim != 3
            or signal_rates.shape[0] == 0
            or signal_rates.shape[2] == 0
        ):
            raise ValueError(
                "signal_rates must have shape "
                "(n_universes, n_planet_slots, n_channels), "
                "with nonempty universe and channel axes."
            )

        required_times = LIFEOpticalSystem.calc_life_int_time(
            signal_rates,
            noise_variance_rates,
            snr_threshold=snr_threshold,
            systematic_rates=systematic_rates,
        )

        seconds = required_times.to_value(u.s)

        if np.any(np.isinf(seconds)) or np.any(np.isfinite(seconds) & (seconds <= 0)):
            raise ValueError("Instrument returned invalid detection times.")

        # LIFEOpticalSystem returns NaN when SNR is unreachable.
        # The Monte Carlo statistics use +inf for such planets.
        seconds = np.where(np.isnan(seconds), np.inf, seconds)

        return seconds * u.s

    @staticmethod
    def detection_times_from_survey(
        survey, observing_inputs, universes, observation_time
    ):
        """Collect physical LIFE detection times across simulated universes.

        observing_inputs contains the shared observing configuration for
        one target star, excluding planet inputs and integration_time.

        Each universe contains planet_sky_positions and
        planet_spectral_fluxes, plus optional system-level nEZ.

        Returns a Quantity of shape (n_universes, max_planets).
        Missing or undetectable planets are represented by +inf.

        Args:
            survey (LIFESurveySimulation):
                Object providing get_life_detection_metrics.
            observing_inputs (dict):
                Shared observing inputs for one star, excluding planet inputs and
                integration_time.
            universes (list or tuple):
                One dictionary per universe with planet positions, spectra and optional
                nEZ.
            observation_time (astropy.units.Quantity):
                Scalar observation duration.

        Returns:
            astropy.units.Quantity:
                Detection times in seconds, shape (n_universes, max_planets), padded
                with positive infinity.
        """
        if not callable(getattr(survey, "get_life_detection_metrics", None)):
            raise TypeError("survey must provide get_life_detection_metrics.")

        return LIFECompleteness.detection_times_from_evaluator(
            survey.get_life_detection_metrics,
            observing_inputs,
            universes,
            observation_time,
        )

    @staticmethod
    def detection_times_from_evaluator(
        evaluate_observation, observing_inputs, universes, observation_time
    ):
        """Calculate population detection times using an observation evaluator.

        Args:
            evaluate_observation (callable):
                Physical LIFE observation evaluator accepting explicit stellar,
                planetary and instrument inputs.
            observing_inputs (dict):
                Shared observing configuration for one target star.
            universes (list or tuple):
                Planet positions, spectra and optional dust levels for each
                simulated universe.
            observation_time (astropy.units.Quantity):
                Scalar observation duration.

        Returns:
            astropy.units.Quantity:
                Required detection times in seconds, shape
                (n_universes, max_planets). Missing and undetectable
                planets are represented by positive infinity.

        Notes:
            Does not require an initialized SurveySimulation object.
        """
        if not callable(evaluate_observation):
            raise TypeError("evaluate_observation must be callable.")

        if not isinstance(observing_inputs, dict):
            raise TypeError("observing_inputs must be a dictionary.")

        if not isinstance(universes, (list, tuple)) or not universes:
            raise ValueError("Provide at least one simulated universe.")

        if not isinstance(observation_time, u.Quantity):
            raise TypeError("observation_time must be a Quantity.")

        budget = np.asarray(observation_time.to_value(u.s))
        if budget.ndim != 0 or not np.isfinite(budget) or budget < 0:
            raise ValueError("observation_time must be finite and nonnegative.")

        forbidden = {
            "planet_sky_positions",
            "planet_spectral_fluxes",
            "integration_time",
        }
        if forbidden.intersection(observing_inputs):
            raise ValueError(
                "Remove planet inputs and integration_time from observing_inputs."
            )

        wavelengths = observing_inputs.get("wavelengths")
        if not isinstance(wavelengths, u.Quantity) or wavelengths.ndim != 1:
            raise ValueError("observing_inputs requires a wavelength array.")
        if wavelengths.size == 0:
            raise ValueError("The wavelength array cannot be empty.")

        flux_unit = u.photon / (u.s * u.m**2 * u.um)
        rows = []

        for universe in universes:
            if not isinstance(universe, dict):
                raise TypeError("Each universe must be a dictionary.")

            allowed = {
                "planet_sky_positions",
                "planet_spectral_fluxes",
                "nEZ",
            }
            if set(universe) - allowed:
                raise ValueError("Unexpected universe input.")
            if "nEZ" in universe and "nEZ" in observing_inputs:
                raise ValueError("Specify nEZ in only one input dictionary.")

            positions = universe.get("planet_sky_positions")
            spectra = universe.get("planet_spectral_fluxes")

            if not isinstance(positions, u.Quantity):
                raise TypeError("Planet positions must be Quantities.")
            if not isinstance(spectra, u.Quantity):
                raise TypeError("Planet spectra must be Quantities.")

            positions.to(u.rad)
            spectra.to(flux_unit)

            if positions.ndim != 2 or positions.shape[1] != 2:
                raise ValueError("Planet positions must have shape (n_planets, 2).")

            n_planets = positions.shape[0]
            if spectra.shape != (n_planets, wavelengths.size):
                raise ValueError(
                    "Planet spectra must have shape (n_planets, n_wavelengths)."
                )

            if n_planets == 0:
                rows.append(np.empty(0))
                continue

            result = evaluate_observation(
                **observing_inputs,
                **universe,
                integration_time=observation_time,
            )

            times = result["required_integration_time"]
            if not isinstance(times, u.Quantity):
                raise TypeError("Survey detection times must be Quantities.")

            values = np.asarray(times.to_value(u.s), dtype=float)
            if values.shape != (n_planets,):
                raise ValueError("Survey returned the wrong detection-time shape.")
            if np.any(np.isneginf(values) | (values <= 0)):
                raise ValueError("Survey returned invalid detection times.")

            rows.append(np.where(np.isnan(values), np.inf, values))

        max_planets = max(map(len, rows))
        result = np.full((len(rows), max_planets), np.inf)

        for index, values in enumerate(rows):
            result[index, : len(values)] = values

        return result * u.s

    @staticmethod
    def detection_counts(detection_times, observation_time):
        """Return the number of detectable planets in each universe.

        Args:
            detection_times (astropy.units.Quantity):
                Positive detection times or infinity, shape (n_universes,
                n_planet_slots).
            observation_time (astropy.units.Quantity):
                Finite nonnegative scalar observation budget.

        Returns:
            numpy.ndarray:
                Detection counts ordered by universe identifier.
        """
        if not isinstance(detection_times, u.Quantity):
            raise TypeError("detection_times must be an Astropy Quantity.")

        if not isinstance(observation_time, u.Quantity):
            raise TypeError("observation_time must be an Astropy Quantity.")

        times = np.asarray(detection_times.to_value(u.s), dtype=float)
        budget = np.asarray(observation_time.to_value(u.s), dtype=float)

        if times.ndim != 2 or times.shape[0] == 0:
            raise ValueError(
                "detection_times must have shape "
                "(n_universes, n_planet_slots), with at least one universe."
            )

        if np.any(np.isnan(times) | np.isneginf(times) | (times <= 0)):
            raise ValueError("Detection times must be positive or positive infinity.")

        if budget.ndim != 0 or not np.isfinite(budget) or budget < 0:
            raise ValueError("observation_time must be a finite nonnegative scalar.")

        detected = times <= float(budget)

        return np.count_nonzero(detected, axis=1)

    @staticmethod
    def detection_statistics(detection_times, observation_time):
        """Estimate expected detections and at-least-one probability."""
        counts = LIFECompleteness.detection_counts(
            detection_times,
            observation_time,
        )

        return {
            "expected_detections": float(np.mean(counts)),
            "probability_at_least_one": float(np.mean(counts > 0)),
        }

    def get_ppop_detection_times(self, TL, sInd, mode):
        """Return native reference detection times, optionally from disk."""
        if (
            isinstance(sInd, (bool, np.bool_))
            or not isinstance(sInd, (int, np.integer))
            or not 0 <= sInd < TL.nStars
        ):
            raise ValueError("sInd must identify a valid target star.")

        if getattr(self, "_life_detection_cache", None) is None:
            return self._calculate_ppop_detection_times(TL, sInd, mode)

        times, _ = self._get_persistent_detection_times(TL, sInd, mode)

        return times

    def _calculate_ppop_detection_times(self, TL, sInd, mode):
        """Calculate reference detection times for one P-Pop target.

        Args:
            TL (TargetList):
                Target list providing stellar properties and reference
                observing conditions.
            sInd (int):
                Filtered EXOSIMS target-star index.
            mode (dict):
                EXOSIMS observing-mode configuration.

        Returns:
            astropy.units.Quantity:
                Required integration times in seconds, shape
                (n_universes, max_planets). Missing and unreachable
                planets are represented by positive infinity.

        Raises:
            ValueError:
                Invalid target index, inconsistent stellar distances or
                ambiguous system-level exozodiacal dust values.
            NotImplementedError:
                Required LIFE population or observation interfaces are
                unavailable.

        Notes:
            Uses the Completeness planning population rather than the
            selected SimulatedUniverse realization. All planets in each
            system are evaluated together to include companion photon noise.
            Reference geometry is fixed and orbital motion during an
            observation is not included.
        """
        if (
            isinstance(sInd, (bool, np.bool_))
            or not isinstance(sInd, (int, np.integer))
            or not 0 <= sInd < TL.nStars
        ):
            raise ValueError("sInd must identify a valid target star.")

        population = self.PlanetPopulation
        physical_model = self.PlanetPhysicalModel
        optical_system = TL.OpticalSystem

        for owner, method in (
            (population, "get_ppop_star_id"),
            (population, "get_ppop_systems"),
            (physical_model, "get_thermal_spectrum"),
            (TL, "life_reference_context"),
            (optical_system, "get_life_reference_detection_metrics"),
        ):
            if not callable(getattr(owner, method, None)):
                raise NotImplementedError(
                    f"LIFE population detection times require {method}."
                )

        star_id = population.get_ppop_star_id(TL.Name[sInd])
        systems = population.get_ppop_systems(star_id)

        wavelengths, bin_widths = optical_system.get_spectral_bins_from_mode(mode)

        context = dict(
            TL.life_reference_context(
                TL,
                sInd,
                None,
                None,
                mode,
                None,
            )
        )

        # Planet properties come from the planning population rather than
        # the hypothetical reference planet used for sensitivity calculations.
        context.pop("temperature")
        context.pop("position_angle")
        context.pop("nEZ")

        stellar_spectrum = TL.blackbody_photon_flux_density(
            wavelengths,
            TL.Teff[sInd],
            TL.radius[sInd],
            TL.dist[sInd],
        )[0]

        observing_inputs = {
            "TL": TL,
            "sInd": int(sInd),
            "wavelengths": wavelengths,
            "bin_widths": bin_widths,
            "stellar_angular_radius": TL.diameter[sInd] / 2,
            "stellar_spectral_flux": stellar_spectrum,
            "mode": mode,
            **context,
        }

        universes = []

        for system in systems:
            n_planets = len(system["Rp"])

            if not np.allclose(
                system["star_distance"].to_value(u.pc),
                TL.dist[sInd].to_value(u.pc),
                rtol=1e-4,
                atol=1e-4,
            ):
                raise ValueError("P-Pop and TargetList stellar distances disagree.")

            spectra = physical_model.get_thermal_spectrum(
                wavelengths=wavelengths,
                temperatures=system["Tp"],
                radii=system["Rp"],
                distances=system["star_distance"],
            )

            universe = {
                "planet_sky_positions": system["planet_sky_positions"],
                "planet_spectral_fluxes": spectra,
            }

            if n_planets:
                dust_levels = np.asarray(system["nEZ"], dtype=float)

                if (
                    dust_levels.shape != (n_planets,)
                    or np.any(~np.isfinite(dust_levels))
                    or np.any(dust_levels < 0)
                    or not np.all(dust_levels == dust_levels[0])
                ):
                    raise ValueError("P-Pop requires one unambiguous system-level nEZ.")

                universe["nEZ"] = float(dust_levels[0])

            universes.append(universe)

        # The evaluator calculates required integration time from spectral
        # rates. A one-second exposure supplies its separate SNR evaluation
        # input without imposing a detection-time cutoff.
        return self.detection_times_from_evaluator(
            optical_system.get_life_reference_detection_metrics,
            observing_inputs,
            universes,
            1 * u.s,
        )

    def configure_continuous_completeness(self, max_time=None, n_bins=400):
        """Opt in to fixed-reference PCHIP completeness for an explicit horizon.

        max_time is a positive scalar time Quantity. Pass None to restore the
        discrete interface. Curves are constructed on n_bins uniform time
        intervals, including zero and max_time. Requests outside that horizon
        are rejected rather than extrapolated. This is a runtime study setting,
        not an observing-mode or serialized mission specification.
        """
        if max_time is None:
            self._continuous_completeness_config = None
        else:
            if not isinstance(max_time, u.Quantity):
                raise TypeError("max_time must be a time Quantity.")
            seconds = np.asarray(max_time.to_value(u.s), dtype=float)
            if seconds.ndim != 0 or not np.isfinite(seconds) or seconds <= 0:
                raise ValueError("max_time must be finite, positive and scalar.")
            if (
                isinstance(n_bins, (bool, np.bool_))
                or not isinstance(n_bins, (int, np.integer))
                or n_bins < 1
            ):
                raise ValueError("n_bins must be a positive integer.")
            self._continuous_completeness_config = (float(seconds), int(n_bins))
        self._ppop_continuous_cache = {}

    @staticmethod
    def _fit_detection_curves(detection_times, max_seconds, n_bins):
        """Fit expected count and at-least-one CDFs from the same population.

        Empty and unreachable systems remain in the universe denominator.
        All planets contribute to E; only the earliest threshold in each
        universe contributes to per-target P. No independence assumption.
        """
        times = np.asarray(detection_times.to_value(u.s), dtype=float)
        if times.ndim != 2 or times.shape[0] == 0:
            raise ValueError("Detection times require a nonempty universe axis.")
        if np.any(np.isnan(times) | np.isneginf(times) | (times <= 0)):
            raise ValueError("Detection times must be positive or positive infinity.")
        edges = np.linspace(0.0, max_seconds, n_bins + 1)
        if np.any(np.diff(edges) <= 0):
            raise ValueError("Completeness grid must be strictly increasing.")
        n_universes = times.shape[0]
        first = np.min(times, axis=1, initial=np.inf)
        curves = {}
        for name, thresholds in (
            ("expected_detections", times.ravel()),
            ("probability_at_least_one", first),
        ):
            finite = np.sort(thresholds[np.isfinite(thresholds)])
            cumulative = np.searchsorted(finite, edges, side="right") / n_universes
            curve = PchipInterpolator(edges, cumulative, extrapolate=False)
            curves[name] = (curve, curve.derivative())
        return curves

    def clear_ppop_detection_cache(self):
        """Clear cached population detection times.

        Call this method before evaluating modified observing configurations
        or physical models when those objects have been changed in place.
        """
        self._ppop_detection_cache = {}
        self._ppop_continuous_cache = {}
        self._ppop_detection_cache_scope = None
        self._persistent_detection_times = {}

    def get_ppop_detection_statistics(
        self, intTimes, TL, sInds, mode, *, continuous=False
    ):
        """Calculate population detection statistics for requested targets.

        Args:
            intTimes (astropy.units.Quantity):
                Finite nonnegative integration times, scalar or one value
                per target, with time units.
            TL (TargetList):
                Target list supplying stellar properties and reference
                observing conditions.
            sInds (array-like):
                Filtered EXOSIMS target-star indices.
            mode (dict):
                EXOSIMS observing-mode configuration.
            continuous (bool):
                Use continuous interpolated detection statistics.
                Defaults to False.

        Returns:
            dict:
                Arrays named expected_detections and probability_at_least_one,
                each with shape (n_targets,). With continuous=True, returns
                interpolated values and d_expected_detections_dt and
                d_probability_at_least_one_dt as Quantities in 1/s. The default
                remains exact empirical counting.

        Notes:
            Detection times are reused for unchanged reference observing
            conditions. Replacing the TargetList, observing mode, population,
            physical model, OpticalSystem, ZodiacalLight or reference context
            invalidates the cache.

            In-place changes to instrument or background configurations
            require explicit cache invalidation.
        """
        if not isinstance(intTimes, u.Quantity):
            raise TypeError("intTimes must be an Astropy Quantity.")

        indices = np.atleast_1d(np.asarray(sInds))
        seconds = np.atleast_1d(np.asarray(intTimes.to_value(u.s), dtype=float))

        if indices.ndim != 1 or (
            indices.size and not np.issubdtype(indices.dtype, np.integer)
        ):
            raise ValueError("sInds must contain integer target indices.")

        if np.any((indices < 0) | (indices >= TL.nStars)):
            raise ValueError("sInds contains an invalid target index.")

        if seconds.ndim != 1 or np.any(~np.isfinite(seconds) | (seconds < 0)):
            raise ValueError("Integration times must be finite and nonnegative.")

        if seconds.size == 1:
            seconds = np.repeat(seconds, indices.size)
        elif seconds.size != indices.size:
            raise ValueError("Provide one integration time or one value per target.")

        expected = np.empty(indices.size, dtype=float)
        probability = np.empty(indices.size, dtype=float)

        result = {
            "expected_detections": expected,
            "probability_at_least_one": probability,
        }
        if continuous:
            config = getattr(self, "_continuous_completeness_config", None)
            if config is None:
                raise NotImplementedError(
                    "Configure continuous LIFE completeness first."
                )
            max_seconds, n_bins = config
            if np.any(seconds > max_seconds):
                raise ValueError(
                    "Integration time exceeds the continuous completeness horizon."
                )
            expected_derivative = np.empty(indices.size, dtype=float)
            probability_derivative = np.empty(indices.size, dtype=float)
        if indices.size == 0:
            if continuous:
                result["d_expected_detections_dt"] = expected_derivative / u.s
                result["d_probability_at_least_one_dt"] = probability_derivative / u.s
            return result

        scope = (
            TL,
            mode,
            self.PlanetPopulation,
            self.PlanetPhysicalModel,
            TL.OpticalSystem,
            TL.ZodiacalLight,
            TL.life_reference_context,
        )

        previous_scope = getattr(
            self,
            "_ppop_detection_cache_scope",
            None,
        )

        if previous_scope is None or any(
            current is not previous for current, previous in zip(scope, previous_scope)
        ):
            self.clear_ppop_detection_cache()
            self._ppop_detection_cache_scope = scope

        for index, (sInd, integration_time) in enumerate(zip(indices, seconds)):
            star_id = self.PlanetPopulation.get_ppop_star_id(TL.Name[sInd])

            coords = TL.coords[sInd].icrs

            # Use physical stellar identity rather than mutable target-list
            # indices, so filtering and reordering do not corrupt the cache.
            key = (
                star_id,
                float(mode["SNR"]),
                float(TL.Teff[sInd].to_value(u.K)),
                float(TL.radius[sInd].to_value(u.m)),
                float(TL.dist[sInd].to_value(u.pc)),
                float(TL.diameter[sInd].to_value(u.rad)),
                float(TL.L[sInd]),
                float(coords.ra.to_value(u.rad)),
                float(coords.dec.to_value(u.rad)),
            )

            if getattr(self, "_life_detection_cache", None) is not None:
                times, curve_key = self._get_persistent_detection_times(
                    TL, int(sInd), mode
                )
                # Preserve the legacy benchmark cache interface.
                self._ppop_detection_cache[key] = times
            else:
                if key not in self._ppop_detection_cache:
                    self._ppop_detection_cache[key] = self.get_ppop_detection_times(
                        TL, int(sInd), mode
                    )

                times = self._ppop_detection_cache[key]
                curve_key = key

            if continuous:
                if curve_key not in self._ppop_continuous_cache:
                    self._ppop_continuous_cache[curve_key] = self._fit_detection_curves(
                        times, max_seconds, n_bins
                    )
                curves = self._ppop_continuous_cache[curve_key]
                e_curve, e_derivative = curves["expected_detections"]
                p_curve, p_derivative = curves["probability_at_least_one"]
                expected[index] = e_curve(integration_time)
                probability[index] = p_curve(integration_time)
                expected_derivative[index] = e_derivative(integration_time)
                probability_derivative[index] = p_derivative(integration_time)
            else:
                statistics = self.detection_statistics(
                    times,
                    integration_time * u.s,
                )
                expected[index] = statistics["expected_detections"]
                probability[index] = statistics["probability_at_least_one"]

        if continuous:
            result["d_expected_detections_dt"] = expected_derivative / u.s
            result["d_probability_at_least_one_dt"] = probability_derivative / u.s
        return result

    def target_completeness(self, TL):
        """Calculate nominal single-visit LIFE completeness.

        Args:
            TL (TargetList):
                Target list with reference integration times and observing
                mode already initialized.

        Returns:
            numpy.ndarray:
                Probability of at least one detection for each target,
                shape (n_stars,). NaN denotes an undefined nominal
                reference integration time.
        """
        seconds = np.asarray(
            TL.int_tmin.to_value(u.s),
            dtype=float,
        )

        if seconds.shape != (TL.nStars,):
            raise ValueError("Reference integration times must match the target list.")

        completeness = np.full(TL.nStars, np.nan)

        # An unreachable hypothetical reference planet does not imply that
        # all planets in the planning population are undetectable.
        valid = np.flatnonzero(~np.isnan(seconds))

        statistics = self.get_ppop_detection_statistics(
            TL.int_tmin[valid],
            TL,
            valid,
            TL.filter_mode,
        )

        completeness[valid] = statistics["probability_at_least_one"]

        return completeness

    def comp_per_intTime(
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
        """Calculate LIFE completeness under fixed reference conditions.

        Exact by default; uses PCHIP after configure_continuous_completeness.

        Args:
            intTimes (astropy.units.Quantity):
                Integration time, scalar or one value per target.
            TL (TargetList):
                Target list supplying stellar properties.
            sInds (array-like):
                Indices of target stars.
            fZ (astropy.units.Quantity or None):
                Conventional local-zodi input; unused by the fixed
                reference observation model.
            JEZ (astropy.units.Quantity or None):
                Conventional exozodi input; replaced by population
                system-level dust values.
            WA (astropy.units.Quantity or None):
                Conventional working angle; replaced by population
                planetary sky positions.
            mode (dict):
                EXOSIMS observing-mode configuration.
            C_b (astropy.units.Quantity or None):
                Conventional cached background rate; unsupported.
            C_sp (astropy.units.Quantity or None):
                Conventional cached systematic rate; unsupported.
            TK (TimeKeeping or None):
                Mission-time context; unsupported by this fixed
                reference completeness calculation.

        Returns:
            numpy.ndarray:
                Probability of at least one detection, shape (n_targets,).

        Raises:
            NotImplementedError:
                Mission-time-dependent completeness or conventional scalar
                noise-rate overrides are requested.
        """
        if C_b is not None or C_sp is not None or TK is not None:
            raise NotImplementedError(
                "LIFE completeness currently supports fixed reference "
                "conditions without mission-time or scalar noise overrides."
            )

        statistics = self.get_ppop_detection_statistics(
            intTimes,
            TL,
            sInds,
            mode,
            continuous=getattr(self, "_continuous_completeness_config", None)
            is not None,
        )

        return statistics["probability_at_least_one"]

    def completeness_update(self, TL, sInds, visits, dt):
        """Require LIFE-specific revisit completeness.

        Args:
            TL (TargetList):
                Target list supplying stellar properties.
            sInds (array-like):
                Indices of target stars.
            visits (array-like):
                Number of previous visits per target.
            dt (astropy.units.Quantity):
                Elapsed time since previous visits.

        Raises:
            NotImplementedError:
                The LIFE-specific implementation is not available.
        """
        raise NotImplementedError("LIFE revisit completeness is not implemented.")

    def comp_calc(self, smin, smax, dMag):
        """Reject the inherited reflected-light completeness calculation.

        Args:
            smin (numpy.ndarray):
                Minimum projected separation in AU.
            smax (numpy.ndarray):
                Maximum projected separation in AU.
            dMag (array-like):
                Limiting delta magnitude.

        Raises:
            NotImplementedError:
                The LIFE-specific implementation is not available.
        """
        raise NotImplementedError(
            "LIFE completeness cannot be calculated from "
            "reflected-light separation and dMag alone."
        )

    def dcomp_dt(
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
        """Return the derivative of opt-in fixed-reference LIFE completeness.

        Returns an Astropy Quantity in 1/s, using the same PCHIP probability
        curve as comp_per_intTime. The discrete default has no continuous
        derivative. Mission-time context and scalar overrides remain unsupported.
        """
        if getattr(self, "_continuous_completeness_config", None) is None:
            raise NotImplementedError("Configure continuous LIFE completeness first.")
        if C_b is not None or C_sp is not None or TK is not None:
            raise NotImplementedError(
                "LIFE completeness currently supports fixed reference "
                "conditions without mission-time or scalar noise overrides."
            )
        statistics = self.get_ppop_detection_statistics(
            intTimes, TL, sInds, mode, continuous=True
        )
        return statistics["d_probability_at_least_one_dt"]
