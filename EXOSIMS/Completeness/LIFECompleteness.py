"""LIFE-specific completeness and Monte Carlo detection statistics."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from numbers import Integral
import os
from pathlib import Path
import subprocess

import astropy.units as u
import numpy as np
from scipy.interpolate import PchipInterpolator

from EXOSIMS.Prototypes.Completeness import Completeness
from EXOSIMS.util.LIFEDetectionCache import LIFEDetectionCache
from EXOSIMS.util.LIFEDetectionFingerprint import physical_inputs
from EXOSIMS.util.get_dirs import get_cache_dir

from EXOSIMS.SimulatedUniverse.LIFESimulatedUniverse import (
    planning_orbital_positions,
)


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
            Minimum completeness threshold. Defaults to 0.1.
        cachedir (str or None):
            Optional cache directory; None selects the EXOSIMS default.
            Defaults to None.
        life_detection_cache_dir (str, bool or None):
            Persistent detection-time cache directory. None uses the
            standard EXOSIMS cache directory. False disables persistent
            caching. Defaults to None.
        life_workers (int or str):
            Positive thread count or "auto". Parallel cache preparation
            is enabled for DarwinSIM with persistent caching. Defaults to 1.
        **specs (dict):
            Configuration passed to the inherited EXOSIMS module.

    Attributes:
        life_workers (int): Resolved number of preparation threads.
        life_detection_cache_stats (dict):
            Counts of memory and disk hits, misses, and invalid entries.
    """

    _modtype = "Completeness"

    def __init__(
        self,
        minComp=0.1,
        cachedir=None,
        life_detection_cache_dir=None,
        life_workers=1,
        **specs,
    ):
        """Initialize optional persistent LIFE detection-time caching."""
        self.life_workers = self._resolve_life_workers(life_workers)
        if life_detection_cache_dir is None:
            life_detection_cache_dir = (
                Path(get_cache_dir(cachedir)) / "LIFE" / "detection"
            )

        self._life_detection_cache = (
            None
            if life_detection_cache_dir is False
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

        self._outspec["life_workers"] = life_workers
        self._outspec["life_detection_cache_dir"] = (
            False
            if self._life_detection_cache is None
            else str(self._life_detection_cache.directory)
        )

    # ============================================================
    # Persistent detection cache
    # ============================================================

    @staticmethod
    def _resolve_life_workers(value):
        """Resolve a conservative thread count without new dependencies.

        Args:
            value (int or str): Positive worker count or the string auto.

        Returns:
            int: Resolved number of worker threads.
        """
        if isinstance(value, str) and value == "auto":
            # Bound concurrent per-star working sets. This is a conservative
            # CPU-based default, not a measured memory guarantee.
            return min(4, max(1, (os.cpu_count() or 1) - 1))
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError('life_workers must be a positive integer or "auto".')
        return int(value)

    def prepare_ppop_detection_times(self, TL, sInds, mode):
        """Prepare independent reference matrices using bounded thread batches.

        Cache lookup, publication and statistics remain on the calling thread.
        Only cold physical calculations run concurrently. Other background
        models and disabled persistent caching retain the serial path.

        Args:
            TL (LIFETargetList):
                Target list defining stellar and reference observation inputs.
            sInds (array-like): Target indices to prepare.
            mode (dict): Detection observing mode.
        """
        workers = getattr(self, "life_workers", 1)
        cache = getattr(self, "_life_detection_cache", None)
        if (
            workers == 1
            or cache is None
            or mode.get("LIFE_local_zodi_model") != "darwinsim"
        ):
            return

        indices = list(dict.fromkeys(int(index) for index in sInds))
        if not indices:
            return
        n_universes = self.PlanetPopulation.ppop_total_universes
        stats = self.life_detection_cache_stats
        workers = min(workers, len(indices))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for start in range(0, len(indices), workers):
                pending = []
                for index in indices[start : start + workers]:
                    inputs = physical_inputs(self, TL, index, mode)
                    key = cache.fingerprint(inputs)
                    if key in self._persistent_detection_times:
                        continue
                    try:
                        matrix = cache.load(inputs, n_universes)
                    except (OSError, ValueError, KeyError, TypeError, EOFError):
                        stats["invalid_entries"] += 1
                        raise
                    if matrix is None:
                        pending.append((index, inputs, key))
                    else:
                        stats["disk_hits"] += 1
                        self._persistent_detection_times[key] = u.Quantity(
                            matrix, u.s, copy=False
                        )
                if not pending:
                    continue
                # Initialize lazy shared population storage on the caller.
                self.PlanetPopulation._load_ppop_data()
                provenance = self._detection_cache_provenance()
                futures = {
                    executor.submit(
                        self._calculate_ppop_detection_times, TL, index, mode
                    ): (inputs, key)
                    for index, inputs, key in pending
                }
                stats["misses"] += len(futures)
                for future in as_completed(futures):
                    inputs, key = futures[future]
                    matrix = cache.store(
                        inputs,
                        future.result().to_value(u.s),
                        n_universes,
                        provenance=provenance,
                    )
                    self._persistent_detection_times[key] = u.Quantity(
                        matrix, u.s, copy=False
                    )

    def _detection_cache_provenance(self):
        """Record the repository revision without using it as a cache key.

        Returns:
            dict:
                Provenance containing the git_revision key, whose value is None when
                unavailable.
        """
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
        """Return detection times and their physical fingerprint.

        Args:
            TL (LIFETargetList): Target list providing physical reference inputs.
            sInd (int): Target index.
            mode (dict): Detection observing mode.

        Returns:
            tuple:
                Detection-time Quantity in seconds and the SHA-256 physical
                fingerprint.
        """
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

    # ============================================================
    # Population detection times and statistics
    # ============================================================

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
        """Estimate expected detections and at-least-one probability.

        Args:
            detection_times (astropy.units.Quantity):
                Universe-by-planet minimum detection times.
            observation_time (astropy.units.Quantity):
                Science exposure against which thresholds are compared.

        Returns:
            dict: Expected planet count and probability of at least one detection.
        """
        counts = LIFECompleteness.detection_counts(
            detection_times,
            observation_time,
        )

        return {
            "expected_detections": float(np.mean(counts)),
            "probability_at_least_one": float(np.mean(counts > 0)),
        }

    def get_ppop_detection_times(self, TL, sInd, mode):
        """Return native reference detection times, optionally from disk.

        Args:
            TL (LIFETargetList):
                Target list providing reference stellar and observing inputs.
            sInd (int): Target index.
            mode (dict): Detection observing mode.

        Returns:
            astropy.units.Quantity:
                Universe-by-planet detection times in seconds, with infinity for
                unreachable planets.
        """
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

    def _calculate_ppop_detection_times(
        self, TL, sInd, mode, coordinates=None, epoch=None
    ):
        """Calculate reference detection times for one P-Pop target.

        Args:
            TL (TargetList):
                Target list providing stellar properties and reference
                observing conditions.
            sInd (int):
                Filtered EXOSIMS target-star index.
            mode (dict):
                EXOSIMS observing-mode configuration.
            coordinates (tuple or None):
                Solar-relative longitude and latitude quantities.
                None retains the fixed reference coordinates.
            epoch (float or None):
                Catalog orbital epoch in days.
                None retains the initial catalog geometry.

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
            Reference geometry is fixed unless coordinates or epoch are
            supplied. Orbital motion during an individual observation is
            not included.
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

        if coordinates is not None:
            context["local_zodi_longitude"] = coordinates[0]
            context["local_zodi_latitude"] = coordinates[1]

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

            positions = system["planet_sky_positions"]
            if epoch is not None and n_planets:
                positions = planning_orbital_positions(system, epoch)

            universe = {
                "planet_sky_positions": positions,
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

    def planning_information_rate(self, TL, sInd, mode, coordinates, epoch=None):
        """Calculate per-planet squared-SNR rates over aligned planning universes.

        Args:
            TL (TargetList): Planning target list.
            sInd (int): Target index.
            mode (dict): Detection mode.
            coordinates (tuple): Solar-relative longitude and latitude quantities.
            epoch (float or None): Catalog orbital epoch in days, or fixed geometry.

        Returns:
            numpy.ndarray: Squared SNR per day, with zero for missing planets.

        Notes:
            Reuse the reference population evaluator but supply epoch-specific
            coordinates. Do not write to the fixed-reference detection cache.
        """

        times = self._calculate_ppop_detection_times(
            TL, sInd, mode, coordinates=coordinates, epoch=epoch
        ).to_value(u.day)
        return np.divide(
            float(mode["SNR"]) ** 2,
            times,
            out=np.zeros_like(times),
            where=np.isfinite(times) & (times > 0),
        )

    # ============================================================
    # Continuous completeness
    # ============================================================

    def configure_continuous_completeness(self, max_time=None, n_bins=400):
        """Opt in to fixed-reference PCHIP completeness for an explicit horizon.

        max_time is a positive scalar time Quantity. Pass None to restore the
        discrete interface. Curves are constructed on n_bins uniform time
        intervals, including zero and max_time. Requests outside that horizon
        are rejected rather than extrapolated. This is a runtime study setting,
        not an observing-mode or serialized mission specification.

        Args:
            max_time (astropy.units.Quantity or None, optional):
                Positive interpolation horizon; None restores discrete
                completeness. Defaults to None.
            n_bins (int, optional):
                Number of uniform interpolation intervals. Defaults to 400.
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

        Args:
            detection_times (astropy.units.Quantity):
                Universe-by-planet detection thresholds.
            max_seconds (float): Maximum interpolation time in seconds.
            n_bins (int): Number of uniform interpolation intervals.

        Returns:
            dict:
                Expected-count and detection-probability PCHIP interpolators and their
                derivatives.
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

        self.prepare_ppop_detection_times(TL, indices, mode)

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

    # ============================================================
    # Standard EXOSIMS completeness interfaces
    # ============================================================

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

        Args:
            intTimes (astropy.units.Quantity):
                Science integration times for requested targets.
            TL (LIFETargetList): Target list providing reference observing inputs.
            sInds (array-like): Target indices.
            fZ (astropy.units.Quantity):
                Inherited local zodiacal input; fixed reference conditions are
                used.
            JEZ (astropy.units.Quantity):
                Inherited exozodiacal input; fixed reference conditions are
                used.
            WA (astropy.units.Quantity):
                Inherited working-angle input; fixed reference conditions are
                used.
            mode (dict): Detection observing mode.
            C_b (astropy.units.Quantity or None, optional):
                Scalar background override; unsupported. Defaults to None.
            C_sp (astropy.units.Quantity or None, optional):
                Scalar speckle override; unsupported. Defaults to None.
            TK (TimeKeeping or None, optional):
                Mission-time context; unsupported. Defaults to None.

        Returns:
            astropy.units.Quantity:
                Derivative of at-least-one probability with respect to exposure, in
                inverse seconds.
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


# ============================================================
# Batched temporal planning
# ============================================================


class BatchedPlanningStar:
    """Evaluate one star's independent planning planets in bounded batches.

    Args:
        comp (LIFECompleteness): Planning population and physical model.
        TL (TargetList): Target catalog.
        star (int): Target index.
        mode (dict): Detection mode.

    Attributes:
        shape (tuple): Universe-by-planet matrix dimensions.
        _mode (dict): Detection observing mode.
        _os (LIFEOpticalSystem): Optical model.
        _groups (list): Universe rows and flat planet indices by multiplicity.
        _system (dict): Concatenated planetary orbital and physical inputs.
        _dust (numpy.ndarray): System-level exozodi abundances by universe.
        _positions (astropy.units.Quantity): Collector positions at each rotation.
        _wavelengths (astropy.units.Quantity): Spectral-bin centers.
        _rotation_fractions (numpy.ndarray): Exposure fraction per rotation.
        _background (numpy.ndarray): Stellar and detector variance rates in 1/s.
        _incident (numpy.ndarray): Planet incident photon rates in 1/s.
        _zodi_inputs (dict): Epoch-independent zodiacal-model inputs.
        _absolute_coordinates (tuple or None): Absolute ecliptic coordinates for JWST.

        Empty populations initialize only the mode, optical system, shape and groups.

    Notes:
        The native photon-noise model is unchanged. Thermal spectra, stellar
        leakage and detector rates are independent of epoch. The Kennedy
        exozodiacal brightness is linear in the system-level dust abundance.
        Planet shot noise includes companions in the same universe only.
        This object is local to one planning invocation, never a disk cache.
    """

    def __init__(self, comp, TL, star, mode):
        self._mode = mode
        self._os = os = TL.OpticalSystem
        pop = comp.PlanetPopulation
        systems = pop.get_ppop_systems(pop.get_ppop_star_id(TL.Name[star]))
        counts = np.array([len(s["Rp"]) for s in systems], dtype=int)
        self.shape = (len(systems), int(counts.max(initial=0)))
        self._groups = []
        if not counts.any():
            return

        nonempty = [s for s in systems if len(s["Rp"])]
        dust = []
        for system in nonempty:
            if not np.allclose(
                system["star_distance"].to_value(u.pc),
                TL.dist[star].to_value(u.pc),
                rtol=1e-4,
                atol=1e-4,
            ):
                raise ValueError("P-Pop and TargetList stellar distances disagree.")
            values = np.asarray(system["nEZ"], dtype=float)
            if (
                not values.size
                or np.any(~np.isfinite(values))
                or np.any(values < 0)
                or not np.all(values == values[0])
            ):
                raise ValueError("P-Pop requires one unambiguous system-level nEZ.")
            dust.append(values[0])

        self._system = {}
        for key in (
            "e",
            "nu",
            "Porb",
            "a",
            "w",
            "O",
            "I",
            "star_distance",
            "planet_sky_positions",
            "Tp",
            "Rp",
        ):
            first = nonempty[0][key]
            if isinstance(first, u.Quantity):
                self._system[key] = (
                    np.concatenate([s[key].to_value(first.unit) for s in nonempty])
                    * first.unit
                )
            else:
                self._system[key] = np.concatenate([s[key] for s in nonempty])
        self._dust = np.zeros(len(systems))
        self._dust[counts > 0] = dust
        offsets = np.r_[0, np.cumsum(counts)]
        for count in np.unique(counts[counts > 0]):
            rows = np.flatnonzero(counts == count)
            indices = offsets[rows, None] + np.arange(count)
            self._groups.append((rows, indices))

        wl, widths = os.get_spectral_bins_from_mode(mode)
        context = TL.life_reference_context(TL, star, None, None, mode, None)
        positions = context["collector_positions"]
        self._positions, self._wavelengths = positions, wl
        self._rotation_fractions = os.validate_rotation_fractions(
            len(positions), context["rotation_fractions"]
        )
        spectrum = TL.blackbody_photon_flux_density(
            wl, TL.Teff[star], TL.radius[star], TL.dist[star]
        )[0]
        sl, sr = os.get_stellar_leakage_rates(
            positions, wl, widths, TL.diameter[star] / 2, spectrum, mode
        )
        dark, read = os.get_detector_noise_rates(
            wl, context["detector_pixels_per_output"], mode
        )
        self._background = (sl + sr + 2 * (dark + read)).to_value(1 / u.s)
        flux = comp.PlanetPhysicalModel.get_thermal_spectrum(
            wavelengths=wl,
            temperatures=self._system["Tp"],
            radii=self._system["Rp"],
            distances=self._system["star_distance"],
        )
        self._incident = os.get_incident_photon_rates(wl, widths, flux, mode).to_value(
            1 / u.s
        )
        if not np.all(np.isfinite(self._incident) & (self._incident >= 0)):
            raise ValueError("Invalid planning planet photon rates.")
        self._zodi_inputs = dict(
            zodiacal_light=TL.ZodiacalLight,
            collector_positions=positions,
            wavelengths=wl,
            bin_widths=widths,
            sky_positions=context["sky_positions"],
            pixel_solid_angles=context["pixel_solid_angles"],
            star_distance=TL.dist[star],
            star_luminosity=TL.L[star],
            nEZ=1.0,
            mode=mode,
        )
        self._absolute_coordinates = None
        if mode.get("LIFE_local_zodi_model", "mennesson") == "jwst":
            self._absolute_coordinates = os.get_jwst_zodi_coordinates(TL, star)

    def rate(self, coordinates, epoch):
        """Return aligned instantaneous squared SNR per day.

        Args:
            coordinates (tuple): Solar-relative longitude and latitude quantities.
            epoch (float or None): Catalog orbital epoch in days; None fixes geometry.

        Returns:
            numpy.ndarray: Rates including zero-filled missing planet slots.
        """
        result = np.zeros(self.shape)
        if not self._groups:
            return result
        longitude, latitude = coordinates
        absolute_longitude = None
        if self._absolute_coordinates is not None:
            absolute_longitude, latitude = self._absolute_coordinates
        zodi = self._os.get_life_zodiacal_rates(
            **self._zodi_inputs,
            local_zodi_longitude=longitude,
            local_zodi_latitude=latitude,
            absolute_longitude=absolute_longitude,
        )
        local = (zodi["local_left"] + zodi["local_right"]).to_value(1 / u.s)
        exo = (zodi["exozodi_left"] + zodi["exozodi_right"]).to_value(1 / u.s)
        sky = self._system["planet_sky_positions"]
        if epoch is not None:
            sky = planning_orbital_positions(self._system, epoch)

        for rows, indices in self._groups:
            count = indices.shape[1]
            # Bound the intermediate transmission arrays by channel count.
            batch = max(
                1, 262144 // (len(self._positions) * len(self._wavelengths) * count)
            )
            for offset in range(0, len(rows), batch):
                ids = rows[offset : offset + batch]
                planets = indices[offset : offset + batch].ravel()
                left, right, _ = self._os.get_transmission(
                    self._positions,
                    self._wavelengths,
                    sky[planets],
                    fov_taper=self._mode.get("LIFE_fov_taper", "none"),
                )
                shape = (len(self._positions), len(ids), count, -1)
                pl = (left.value * self._incident[planets]).reshape(shape)
                pr = (right.value * self._incident[planets]).reshape(shape)
                variance = (
                    (pl + pr).sum(axis=2)
                    + (self._background + local)[:, None, :]
                    + exo[:, None, :] * self._dust[ids][None, :, None]
                )
                squared = (pl - pr) ** 2
                if np.any(~np.isfinite(variance) | (variance < 0)) or np.any(
                    ~np.isfinite(squared)
                ):
                    raise ValueError("Invalid planning signal or noise.")
                # SNR squared = time * sum_r,lambda(f_r * signal^2 / variance).
                self._os.calc_life_channel_snr_squared(
                    squared,
                    variance[:, :, None, :],
                    out=squared,
                )
                result[ids, :count] = (
                    squared * self._rotation_fractions[:, None, None, None]
                ).sum(axis=(0, 3)) * 86400.0
        return result
