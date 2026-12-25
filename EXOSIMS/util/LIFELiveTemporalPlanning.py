"""Resumable fixed-orbit temporal information for native LIFE MGG planning."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import tempfile
from threading import Event

import astropy.units as u
import numpy as np

from EXOSIMS.Completeness.LIFECompleteness import BatchedPlanningStar
from EXOSIMS.util.LIFEDetectionCache import LIFEDetectionCache, TemporalWindow
from EXOSIMS.util.LIFEDetectionFingerprint import canonical, physical_inputs


def fixed_rates(prepared, coordinates, stopped):
    """Evaluate unchanged fixed-orbit channels at all requested epochs.

    Args:
        prepared (BatchedPlanningStar): Native physical inputs for one star.
        coordinates (list): Ordered solar-relative longitude and latitude pairs.
        stopped (threading.Event): Cooperative cancellation flag.

    Returns:
        numpy.ndarray: Float64 information rates per second, with shape
            (n_epochs, n_universes, max_planets).

    Notes:
        The per-bin signal, companion shot noise and transmission are
        independent of epoch for MGG's fixed planning geometry. Reuse each
        bounded channel batch across epochs, preserving the native reduction
        order and background calculation. LinearJ's evolving orbits are
        not eligible for this optimization.
    """
    rates = np.zeros((len(coordinates), *prepared.shape))
    if not prepared._groups:
        return rates

    osys = prepared._os
    backgrounds = []
    for longitude, latitude in coordinates:
        if stopped.is_set():
            raise InterruptedError("LIFE temporal preprocessing stopped.")
        zodi = osys.get_life_zodiacal_rates(
            **prepared._zodi_inputs,
            local_zodi_longitude=longitude,
            local_zodi_latitude=latitude,
            absolute_longitude=None,
        )
        local = (zodi["local_left"] + zodi["local_right"]).to_value(1 / u.s)
        exo = (zodi["exozodi_left"] + zodi["exozodi_right"]).to_value(1 / u.s)
        backgrounds.append((prepared._background + local, exo))

    sky = prepared._system["planet_sky_positions"]
    fractions = prepared._rotation_fractions[:, None, None, None]
    for rows, indices in prepared._groups:
        count = indices.shape[1]
        batch = max(
            1,
            262144 // (len(prepared._positions) * len(prepared._wavelengths) * count),
        )
        for offset in range(0, len(rows), batch):
            if stopped.is_set():
                raise InterruptedError("LIFE temporal preprocessing stopped.")
            ids = rows[offset : offset + batch]
            planets = indices[offset : offset + batch].ravel()
            left, right, _ = osys.get_transmission(
                prepared._positions,
                prepared._wavelengths,
                sky[planets],
                fov_taper=prepared._mode.get("LIFE_fov_taper", "none"),
            )
            shape = (len(prepared._positions), len(ids), count, -1)
            pl = (left.value * prepared._incident[planets]).reshape(shape)
            pr = (right.value * prepared._incident[planets]).reshape(shape)
            shot = (pl + pr).sum(axis=2)
            squared = (pl - pr) ** 2
            if np.any(~np.isfinite(squared)):
                raise ValueError("Invalid planning signal.")
            for k, (background, exo) in enumerate(backgrounds):
                variance = (
                    shot
                    + background[:, None, :]
                    + exo[:, None, :] * prepared._dust[ids][None, :, None]
                )
                if np.any(~np.isfinite(variance) | (variance < 0)):
                    raise ValueError("Invalid planning noise.")
                information = osys.calc_life_channel_snr_squared(
                    squared, variance[:, :, None, :]
                )
                # Match BatchedPlanningStar.rate's day/second conversion.
                rates[k, ids, :count] = (
                    (information * fractions).sum(axis=(0, 3)) * 86400.0 / 86400.0
                )
    return rates


def _rate_digest(rates):
    """Hash the contiguous numerical payload.

    Args:
        rates (numpy.ndarray): Numerical rate matrix.

    Returns:
        str: SHA-256 digest of the contiguous array bytes.
    """
    return hashlib.sha256(np.ascontiguousarray(rates).view(np.uint8)).hexdigest()


class LiveTemporalRateCache:
    """Store fingerprinted, immutable per-star rate matrices atomically.

    Args:
        directory (str or pathlib.Path): Local persistent cache directory.

    Attributes:
        directory (pathlib.Path): Location of independent rate entries.
    """

    def __init__(self, directory):
        """Initialize the directory for independent temporal entries."""
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def fingerprint(inputs):
        """Identify a physical calculation and its exact epoch grid.

        Args:
            inputs (dict): JSON-compatible physical settings and epoch grid.

        Returns:
            str: SHA-256 identity of the temporal computation.
        """
        payload = json.dumps(
            inputs, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @staticmethod
    def validate(rates, shape):
        """Reject incompatible or invalid information arrays.

        Args:
            rates (numpy.ndarray): Squared-SNR rate matrix to validate.
            shape (tuple): Expected array dimensions.
        """
        if (
            rates.shape != shape
            or rates.dtype != np.dtype("float64")
            or np.any(~np.isfinite(rates) | (rates < 0))
        ):
            raise ValueError("Invalid LIFE live temporal rate matrix.")

    def load(self, key, shape):
        """Load a verified entry, or return None for an absent entry.

        Args:
            key (str): Temporal calculation fingerprint.
            shape (tuple): Expected rate array dimensions.

        Returns:
            numpy.ndarray or None:
                Verified rate matrix, or None if the entry does not exist.
        """
        path = self.directory / f"{key}.npz"
        if not path.exists():
            return None
        with np.load(path, allow_pickle=False) as entry:
            if entry["fingerprint"].item() != key:
                raise ValueError("LIFE live temporal fingerprint mismatch.")
            rates = entry["rates"]
            self.validate(rates, shape)
            if entry["sha256"].item() != _rate_digest(rates):
                raise ValueError("LIFE live temporal rate checksum mismatch.")
        return rates

    def store(self, key, rates, shape):
        """Publish all nodes of one completed target in a single atomic file.

        Args:
            key (str): Temporal calculation fingerprint.
            rates (numpy.ndarray): Per-planet squared-SNR rates at the temporal nodes.
            shape (tuple): Expected rate array dimensions.

        Returns:
            numpy.ndarray: Validated rate matrix from the published or existing entry.
        """
        self.validate(rates, shape)
        path = self.directory / f"{key}.npz"
        existing = self.load(key, shape)
        if existing is not None:
            if not np.array_equal(existing, rates):
                raise ValueError("Conflicting LIFE live temporal rate matrices.")
            return existing
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=self.directory, prefix=".life-temporal-", delete=False
            ) as stream:
                temporary = Path(stream.name)
                np.savez(
                    stream, fingerprint=key, sha256=_rate_digest(rates), rates=rates
                )
                stream.flush()
                os.fsync(stream.fileno())
            # A competing process may have published the same key. Do not
            # overwrite its validated result.
            try:
                os.link(temporary, path)
            except FileExistsError:
                existing = self.load(key, shape)
                if not np.array_equal(existing, rates):
                    raise ValueError("Conflicting concurrent LIFE temporal matrices.")
                return existing
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return rates


def _coordinates(survey, star, epochs, grid):
    """Resolve native ephemerides on the calling thread only.

    Args:
        survey (LIFESurveySimulation):
            Initialized survey providing observatory and zodiacal geometry.
        star (int): Target index.
        epochs (array-like): Requested mission epochs in days.
        grid (array-like): Native ephemeris interpolation grid in days.

    Returns:
        list:
            Pairs of solar-relative ecliptic longitude and latitude quantities, in
            degrees, for each epoch.
    """
    obs = survey.Observatory
    previous = obs.has_earth_pos_interp
    try:
        result = []
        for epoch in epochs:
            obs.has_earth_pos_interp = previous and epoch < grid[-1] - 1e-8
            result.append(
                survey.ZodiacalLight.get_life_local_zodi_coordinates(
                    obs,
                    survey.TargetList,
                    star,
                    survey.TimeKeeping.missionStart + epoch * u.day,
                )
            )
        return result
    finally:
        obs.has_earth_pos_interp = previous


def prepare_windows(survey, config, windows, visits):
    """Precompute selected targets using the current mission's worker budget.

    Args:
        survey (LIFESurveySimulation): Initialized native LIFE survey.
        config (dict): Planning matrices, grid and observing mode.
        windows (list): Native visibility intervals in mission days.
        visits (tuple): Original MGG visits, before temporal order refinement.

    Returns:
        dict: Tuple of TemporalWindow objects keyed by selected target index.

    Notes:
        No evaluation-population inputs enter the rate calculations. Cache
        entries include the original static physical identity, all actual
        ephemeris coordinates, exact nodes, matrix shape and this implementation.
        Complete entries survive Ctrl+C; rerunning the same configuration
        automatically reuses them even before the first mission checkpoint.
    """
    comp, tl, mode = survey.Completeness, survey.TargetList, config["mode"]
    selected = sorted({int(visit.star) for visit in visits})
    if not selected:
        return {}

    static_cache = getattr(comp, "_life_detection_cache", None)
    cache = None
    if static_cache is not None:
        directory = static_cache.directory
        cache = LiveTemporalRateCache(directory.with_name(directory.name + "_temporal"))
    workers = min(len(selected), getattr(comp, "life_workers", 1))
    stopped = Event()
    implementation = LIFEDetectionCache.sha256_file(__file__)
    result = {}
    pending = []
    hits = 0
    computed = 0
    survey.vprint(
        f"LIFE MGG temporal preprocessing: {len(selected)} stars, "
        f"{workers} workers."
    )

    def record(star, nodes, rates, hit):
        """Publish immutable window views and report one completed target."""
        nonlocal hits, computed
        hits += int(hit)
        computed += int(not hit)
        offset = 0
        rate_windows = []
        for times in nodes:
            values = rates[offset : offset + len(times)]
            rate_windows.append(TemporalWindow(times, values.reshape(len(times), -1)))
            offset += len(times)
        result[star] = tuple(rate_windows)
        survey.vprint(
            f"LIFE MGG temporal: {len(result)}/{len(selected)} stars "
            f"({hits} cached, {computed} calculated)."
        )

    # Ephemeris interpolation changes mutable Observatory state; do not
    # access it from a worker thread. Cache lookups likewise occur here.
    for star in selected:
        nodes = tuple(np.linspace(lo, hi, 17) for lo, hi in windows[star])
        epochs = np.concatenate(nodes)
        coords = _coordinates(survey, star, epochs, config["grid"])
        shape = (len(epochs), *config["planning_matrices"][star].shape)
        key = None
        if cache is not None:
            key = cache.fingerprint(
                {
                    "schema": 1,
                    "model": "fixed-orbit-native-batched",
                    "implementation": implementation,
                    "physical": physical_inputs(comp, tl, star, mode),
                    "nodes": [times.tolist() for times in nodes],
                    "coordinates": canonical(coords),
                    "shape": list(shape),
                }
            )
            rates = cache.load(key, shape)
            if rates is not None:
                record(star, nodes, rates, True)
                continue
        pending.append((star, nodes, coords, shape, key))

    if pending:
        comp.PlanetPopulation._load_ppop_data()

    def calculate(job):
        """Calculate one independently prepared target and save it immediately."""
        star, nodes, coords, shape, key = job
        if stopped.is_set():
            raise InterruptedError("LIFE temporal preprocessing stopped.")
        prepared = BatchedPlanningStar(comp, tl, star, mode)
        rates = fixed_rates(prepared, coords, stopped)
        LiveTemporalRateCache.validate(rates, shape)
        if cache is not None:
            rates = cache.store(key, rates, shape)
        return star, nodes, rates

    if workers == 1:
        for job in pending:
            record(*calculate(job), False)
    elif pending:
        pool = ThreadPoolExecutor(max_workers=workers)
        try:
            # Avoid queuing the entire population and bound the amount of
            # unpublished work at any interruption.
            for start in range(0, len(pending), workers):
                futures = [
                    pool.submit(calculate, job)
                    for job in pending[start : start + workers]
                ]
                for future in as_completed(futures):
                    record(*future.result(), False)
        except BaseException:
            stopped.set()
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)

    survey.vprint("LIFE MGG temporal preprocessing complete; refining visit order.")
    return result
