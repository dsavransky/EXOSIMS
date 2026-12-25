"""LIFE-specific scheduling and allocation algorithms."""

from dataclasses import dataclass
from functools import lru_cache
import logging
from time import perf_counter, process_time

import astropy.units as u
import numpy as np
from ortools.linear_solver import pywraplp
from scipy.optimize import minimize, minimize_scalar

from EXOSIMS.Completeness.LIFECompleteness import BatchedPlanningStar
from EXOSIMS.util.LIFEDetectionCache import (
    TemporalWindow,
    _load_temporal_planning,
)
from EXOSIMS.util.LIFELiveTemporalPlanning import prepare_windows

# ============================================================
# Shared objective and feasibility utilities
# ============================================================


# ------------------------------------------------------------
# Mission-wide detection objectives
# ------------------------------------------------------------


def mission_reward(counts, objective="E", covered=None):
    """Return exact mission reward or marginal reward.

    Counts contain the detectable planet counts per aligned
    planning universe. Covered identifies universes already
    covered by the current schedule.

    E counts additional planets on previously unvisited targets.
    P counts only newly covered universes.

    Args:
        counts (array-like): Detected-planet counts for aligned planning universes.
        objective (str, optional):
            Expected yield (E) or at-least-one probability (P). Defaults to
            E.
        covered (array-like or None, optional):
            Boolean mask of universes already covered; used for marginal P.
            Defaults to None.

    Returns:
        float:
            Mean planet count or mission-wide probability (marginal when covered is
            given).
    """
    counts = np.asarray(counts)

    if (
        counts.ndim != 1
        or counts.size == 0
        or not (np.issubdtype(counts.dtype, np.integer) or counts.dtype == np.bool_)
        or np.any(counts < 0)
    ):
        raise ValueError("Invalid per-universe detection counts.")

    if objective not in ("E", "P"):
        raise ValueError("Objective must be E or P.")

    if covered is not None:
        covered = np.asarray(covered)

        if covered.shape != counts.shape or covered.dtype != np.bool_:
            raise ValueError("Invalid universe coverage mask.")

    if objective == "E":
        return float(np.mean(counts))

    detected = counts > 0

    if covered is not None:
        detected = detected & ~covered

    return float(np.mean(detected))


def _joint_probability_inputs(t, thresholds):
    """Validate integration times and aligned universe thresholds.

    Args:
        t (array-like): Science integration times.
        thresholds (array-like):
            Aligned target-by-universe first-detection thresholds in the
            same units.

    Returns:
        tuple: Validated integration times and threshold arrays.
    """
    t = np.asarray(t, dtype=float)
    thresholds = np.asarray(thresholds, dtype=float)

    if (
        t.ndim != 1
        or thresholds.ndim != 2
        or thresholds.shape[0] != t.size
        or thresholds.shape[1] == 0
    ):
        raise ValueError("Invalid joint probability dimensions.")

    if np.any(~np.isfinite(t) | (t < 0)):
        raise ValueError("Invalid integration times.")

    if np.any(np.isnan(thresholds) | (thresholds <= 0)):
        raise ValueError("Invalid detection thresholds.")

    return t, thresholds


def exact_joint_probability(t, thresholds):
    """Return exact empirical mission-wide at-least-one probability.

    Thresholds have shape (n_targets, n_universes) and contain
    the earliest detection time in each target-universe pair.

    Args:
        t (array-like): Science integration times per target.
        thresholds (array-like):
            Aligned first-detection times for each target and universe, in
            the same units.

    Returns:
        float: Empirical probability that at least one target detects a planet.
    """
    t, thresholds = _joint_probability_inputs(t, thresholds)

    covered = np.any(
        thresholds <= t[:, None],
        axis=0,
    )

    return mission_reward(covered, "P")


def smooth_joint_probability(t, thresholds, width):
    """Return smooth joint probability, gradient and removal losses.

    Integration times, thresholds and smoothing width use the
    same time unit. The gradient uses its reciprocal unit.

    Each finite threshold is replaced by a cubic smoothstep
    centered on that threshold. Its half-width is limited to
    half the threshold, ensuring zero reward at zero exposure.

    Universe identities remain aligned. The product of smooth
    survival indicators approximates the exact logical union.
    It is not a physical independence assumption.

    Prefix and suffix products avoid division by zero when
    individual detection indicators reach unity.

    Args:
        t (array-like): Science integration times per target.
        thresholds (array-like):
            Aligned first-detection thresholds in the same time unit.
        width (float): Positive smoothing width in the same time unit.

    Returns:
        tuple:
            Smooth mission-wide probability (float), exposure gradient
            (numpy.ndarray), and probability losses upon removal of each target
            (numpy.ndarray).
    """
    t, thresholds = _joint_probability_inputs(t, thresholds)

    if not np.isfinite(width) or width <= 0:
        raise ValueError("Invalid probability smoothing width.")

    n = t.size

    if n == 0:
        return 0.0, np.zeros(0), np.zeros(0)

    finite = np.isfinite(thresholds)
    safe = np.where(finite, thresholds, 1.0)

    half_width = np.minimum(
        width / 2.0,
        safe / 2.0,
    )

    x = np.clip(
        (t[:, None] - safe + half_width) / (2.0 * half_width),
        0.0,
        1.0,
    )

    q = np.where(
        finite,
        x * x * (3.0 - 2.0 * x),
        0.0,
    )

    dq = np.where(
        finite,
        6.0 * x * (1.0 - x) / (2.0 * half_width),
        0.0,
    )

    survival = 1.0 - q

    # Probability of no detection for each universe.
    none = np.prod(survival, axis=0)

    probability = float(np.mean(1.0 - none))

    # Product over all targets except the current target.
    prefix = np.ones_like(survival)
    suffix = np.ones_like(survival)

    if n > 1:
        prefix[1:] = np.cumprod(survival[:-1], axis=0)

        suffix[:-1] = np.cumprod(survival[:0:-1], axis=0)[::-1]

    others = prefix * suffix

    gradient = np.mean(dq * others, axis=1)

    losses = np.mean(q * others, axis=1)

    return probability, gradient, losses


# ------------------------------------------------------------
# Visibility windows and observation feasibility
# ------------------------------------------------------------


@dataclass(frozen=True)
class Visit:
    """Represent a scheduled LIFE observation.

    Attributes:
        star (int):
            Target-star index.
        departure (float):
            Start of observation overhead in mission days.
        start (float):
            Start of science integration in mission days.
        end (float):
            End of charged exposure in mission days.
        exposure (float):
            Science integration duration in days.
    """

    star: int
    departure: float
    start: float
    end: float
    exposure: float


def windows_from_keepout(grid, visible, margin=2e-9):
    """Convert sampled keepout to conservative closed science windows.

    Default margin is in days, matching the native scheduler's 1e-9 d
    boundary guard. For other units convert the margin explicitly.
    A single visible sample cannot establish a positive-duration window.

    Args:
        grid (array-like): Sampled mission epochs, normally in days.
        visible (array-like): Target-by-epoch Boolean visibility map.
        margin (float, optional): Boundary guard in grid units. Defaults to 2e-9.

    Returns:
        list: Per-target arrays of conservative closed visibility intervals.
    """
    grid = np.asarray(grid, dtype=float)
    visible = np.asarray(visible)
    if (
        grid.ndim != 1
        or grid.size < 2
        or not np.all(np.isfinite(grid))
        or np.any(np.diff(grid) <= 0)
        or visible.ndim != 2
        or visible.shape[1] != grid.size
        or visible.dtype != np.bool_
        or not np.isfinite(margin)
        or margin < 0
    ):
        raise ValueError("Invalid sampled keepout grid.")
    result = []
    for row in visible:
        edges = np.flatnonzero(np.diff(np.r_[False, row, False]))
        intervals = []
        for a, b in edges.reshape(-1, 2):
            start = grid[a] + (margin if a else 0.0)
            end = grid[b - 1] - margin
            if end > start:
                intervals.append((start, end))
        result.append(np.asarray(intervals, dtype=float).reshape(-1, 2))
    return result


WINDOWED_POLICIES = (
    "linearj",
    "mgg",
    "slsqp",
)


def window_caps(windows, budget, overhead, multiplier, cutoff):
    """Individual science exposure caps, including all future windows.

    Args:
        windows (sequence): Per-target visibility intervals in days.
        budget (float): Total mission budget in days.
        overhead (float): Overhead charged per observation in days.
        multiplier (float): Dimensionless allocated-time multiplier.
        cutoff (float): Maximum science exposure per visit in days.

    Returns:
        numpy.ndarray: Maximum feasible individual science exposures in days.
    """
    return np.array(
        [
            max(
                0.0,
                min(
                    cutoff,
                    np.max(
                        (np.minimum(w[:, 1], budget) - np.maximum(w[:, 0], overhead))
                        / multiplier,
                        initial=0.0,
                    ),
                ),
            )
            for w in windows
        ]
    )


def pack_window_order(t, order, windows, budget, overhead, multiplier, *, now=0.0):
    """Earliest feasible witness for a fixed order; None if infeasible.

    Args:
        t (array-like): Per-target science exposures in days.
        order (sequence): Fixed chronological target order.
        windows (sequence): Per-target visibility intervals in days.
        budget (float): Total mission budget in days.
        overhead (float): Overhead charged per observation in days.
        multiplier (float): Dimensionless allocated-time multiplier.
        now (float, optional): Earliest departure epoch in days. Defaults to 0.

    Returns:
        tuple or None:
            Chronological Visit records, or None if the order is infeasible.
    """
    visits = []
    for i in order:
        if t[i] <= 0:
            continue
        w = windows[i]
        starts = np.maximum(now + overhead, w[:, 0])
        ends = starts + multiplier * t[i]
        valid = np.flatnonzero(ends <= np.minimum(w[:, 1], budget))
        if not valid.size:
            return None
        j = valid[0]
        visits.append(
            Visit(
                int(i),
                float(starts[j] - overhead),
                float(starts[j]),
                float(ends[j]),
                float(t[i]),
            )
        )
        now = ends[j]
    return tuple(visits)


def window_order(t, windows, budget, overhead, multiplier):
    """Deterministic insertion of fixed exposures, earliest deadline first.

    No exposure is chosen using aHGS. If all insertions fail, report failure
    to the parent algorithm, which decides which target to sacrifice.

    Args:
        t (array-like): Per-target science exposures in days.
        windows (sequence): Per-target visibility intervals in days.
        budget (float): Total mission budget in days.
        overhead (float): Overhead charged per observation in days.
        multiplier (float): Dimensionless allocated-time multiplier.

    Returns:
        list or None: Feasible target order, or None if insertion fails.
    """
    active = np.flatnonzero(t > 0)

    def deadline(i):
        w = windows[i]
        valid = np.maximum(w[:, 0], overhead) + multiplier * t[i] <= np.minimum(
            w[:, 1], budget
        )
        return float(np.min(w[valid, 1], initial=np.inf))

    order = []
    for i in sorted(active, key=lambda i: (deadline(i), int(i))):
        # Append first (EDF is cheap in typical cases). Otherwise test gaps.
        candidates = [order + [i]]
        witness = pack_window_order(
            t, candidates[0], windows, budget, overhead, multiplier
        )
        if witness is None:
            for pos in range(len(order)):
                candidate = order[:pos] + [i] + order[pos:]
                witness = pack_window_order(
                    t, candidate, windows, budget, overhead, multiplier
                )
                if witness is not None:
                    candidates[0] = candidate
                    break
        if witness is None:
            return None
        order = candidates[0]
    return order


def ordered_window_caps(t, order, windows, budget, overhead, multiplier, cutoff):
    """Maximum extension per active visit with every other exposure fixed.

    Args:
        t (numpy.ndarray): Per-target science exposures in days.
        order (sequence): Current feasible chronological target order.
        windows (sequence): Per-target visibility intervals in days.
        budget (float): Total mission budget in days.
        overhead (float): Overhead charged per observation in days.
        multiplier (float): Dimensionless allocated-time multiplier.
        cutoff (float): Maximum science exposure per visit in days.

    Returns:
        numpy.ndarray: Per-target exposure caps with other visits fixed.
    """
    order = [i for i in order if t[i] > 0]
    visits = pack_window_order(t, order, windows, budget, overhead, multiplier)
    if visits is None:
        raise RuntimeError("Missing chronological witness for extension.")
    prefix = np.r_[0.0, [v.end for v in visits]]
    suffix = np.empty(len(order) + 1)
    suffix[-1] = budget
    for p in range(len(order) - 1, -1, -1):
        i = order[p]
        w = windows[i]
        starts = np.minimum(w[:, 1], suffix[p + 1]) - multiplier * t[i]
        earliest = np.maximum(w[:, 0], overhead)
        # Backward subtraction can differ from the feasible forward
        # witness by a few floating-point ULPs at saturated boundaries.
        tolerance = 16 * np.finfo(float).eps * max(1.0, budget)
        valid = starts >= earliest - tolerance
        if not np.any(valid):
            raise RuntimeError("Backward window capacity contradicts feasible witness.")
        suffix[p] = max(
            visits[p].departure,
            float(np.max(starts[valid])) - overhead,
        )
    caps = t.copy()
    for p, i in enumerate(order):
        w = windows[i]
        starts = np.maximum(prefix[p] + overhead, w[:, 0])
        ends = np.minimum(suffix[p + 1], w[:, 1])
        caps[i] = max(t[i], min(cutoff, float(np.max((ends - starts) / multiplier))))
    return caps


def exact_window_score(t, matrices, objective, thresholds=None):
    """Evaluate an exposure allocation using exact population statistics.

    Args:
        t (numpy.ndarray):
            Science integration times in days.
        matrices (sequence of numpy.ndarray):
            Per-target population detection-time matrices in days.
        objective (str):
            Mission objective, expected yield ("E") or detection
            probability ("P").
        thresholds (numpy.ndarray or None):
            First-detection time thresholds in days for the
            probability objective.

    Returns:
        tuple:
            Expected detection count for objective E, or joint detection
            probability followed by expected detection count for objective P.
    """
    e = sum(np.count_nonzero(m <= x) / m.shape[0] for m, x in zip(matrices, t))
    return (exact_joint_probability(t, thresholds), e) if objective == "P" else (e,)


def intersect_windows(native, temporal):
    """Intersect native closed keepout windows with cache science windows.

    Args:
        native (array-like): Native visibility intervals in mission days.
        temporal (tuple): Cached temporal windows.

    Returns:
        numpy.ndarray: Nonempty intersections in mission days.
    """
    result = []
    for a, b in np.asarray(native, dtype=float).reshape(-1, 2):
        for w in temporal:
            left, right = max(a, w.times[0]), min(b, w.times[-1])
            if right > left:
                result.append((left, right))
    return np.array(result, dtype=float).reshape(-1, 2)


# ------------------------------------------------------------
# Chronological scheduling utilities
# ------------------------------------------------------------


def recovery_future_actions(self, now, visited, *, objective=None):
    """Find productive observations outside the initial allocation.

    Args:
        self (LIFESurveySimulation): Mission simulation.
        now (float): Current mission time in days.
        visited (set): Previously observed star indices.
        objective (str, optional): E or P; None tries P before E.

    Returns:
        tuple: Mission epoch in days or None, and feasible actions.
    """
    config = self._life_scheduling_config
    options = config.get("recovery_options")
    if options is None:
        return None, []
    covered = config.get("recovery_covered")
    if objective != "E" and covered is not None and not np.all(covered):
        epoch, actions = self._life_future_actions(
            now, visited, covered=covered, options=options
        )
        if actions:
            return float(epoch), actions
    if objective == "P":
        return None, []
    epoch, actions = self._life_future_actions(
        now, visited, expected_yield=True, options=options
    )
    return (float(epoch), actions) if actions else (None, [])


def static_probability_actions(self, now, visited):
    """Search allocated and recovery exposures in objective order.

    Args:
        self (LIFESurveySimulation): Initialized survey and planning configuration.
        now (float): Current mission epoch in days.
        visited (set): Previously observed target indices.

    Returns:
        tuple:
            Earliest feasible epoch or None, candidate actions, and whether
            recovery was used.
    """
    config = self._life_scheduling_config

    epoch, actions = self._life_future_actions(
        now,
        visited,
    )

    if actions:
        return epoch, actions, False

    if "recovery_options" in config:
        epoch, actions = recovery_future_actions(
            self,
            now,
            visited,
            objective="P",
        )

        if actions:
            return epoch, actions, True

    epoch, actions = self._life_future_actions(
        now,
        visited,
        expected_yield=True,
    )

    if actions:
        return epoch, actions, False

    if "recovery_options" in config:
        epoch, actions = recovery_future_actions(
            self,
            now,
            visited,
            objective="E",
        )

        if actions:
            return epoch, actions, True

    return None, [], False


def next_windowed_visit(config, visited):
    """Return the next reserved visit, respecting repeated visit order.

    Args:
        config (dict): Planning configuration containing reserved visits.
        visited (set): Previously observed target indices.

    Returns:
        Visit or None: Next reserved chronological visit, or None when exhausted.
    """
    if "visit_cursor" in config:
        cursor = config["visit_cursor"]
        visits = config["windowed_visits"]
        return visits[cursor] if cursor < len(visits) else None
    return next(
        (visit for visit in config["windowed_visits"] if visit.star not in visited),
        None,
    )


# ------------------------------------------------------------
# Temporal planning information
# ------------------------------------------------------------


class LiveTemporalStar:
    """Lazy fixed-orbit, time-varying zodiacal information for MGG swaps.

    Args:
        ss (LIFESurveySimulation): Initialized survey.
        star (int): Target index.
        windows (numpy.ndarray): Native visibility intervals, in days.
        matrix (numpy.ndarray): Aligned reference planning thresholds.

    Attributes:
        universe_ids (numpy.ndarray): Planning universe identifiers.
        windows (tuple): Interpolated temporal information windows.

    Notes:
        The live fallback uses the same 17-node fixed-geometry approximation
        as the archived refinement design. Only selected stars are evaluated.
    """

    def __init__(self, ss, star, windows, matrix):
        self.universe_ids = np.arange(matrix.shape[0])
        self._survey = ss
        self._star = star
        self._windows = windows
        self._shape = matrix.shape
        self._rates = None

    @property
    def windows(self):
        """Return interpolated rate windows, evaluating them on first use.

        Returns:
            tuple: Evaluated temporal rate windows, cached for subsequent calls.
        """
        if self._rates is None:
            result = []
            for lo, hi in self._windows:
                times = np.linspace(lo, hi, 17)
                rates = np.array(
                    [
                        self._survey._life_planning_rate(
                            self._star, t, evolve=False
                        ).ravel()
                        / 86400.0
                        for t in times
                    ]
                )
                result.append(TemporalWindow(times, rates))
            self._rates = tuple(result)
        return self._rates

    def counts(self, start, exposure, snr):
        """Count planets above SNR threshold in each planning universe.

        Args:
            start (float): Science start in days.
            exposure (float): Science exposure in days.
            snr (float): Detection threshold.

        Returns:
            numpy.ndarray: Per-universe unique detection counts.
        """
        window = next(w for w in self.windows if w.times[0] <= start <= w.times[-1])
        info = window.information(start, exposure).reshape(self._shape)
        return np.count_nonzero(info >= snr**2, axis=1)


# ============================================================
# MGG - Marginal Gain Greedy
# ============================================================


# ------------------------------------------------------------
# Marginal gain allocation
# ------------------------------------------------------------


def allocate_windowed_greedy(
    matrices,
    windows,
    budget,
    objective="E",
    *,
    overhead=0.0,
    multiplier=1.0,
    cutoff=np.inf,
    star_ids=None,
):
    """Allocate discrete aHGS increments subject to a feasible visit order.

    Return (allocation, chronological_visits). New targets may be inserted
    anywhere in the current order; existing targets extend in their existing
    order. All visits may shift in time. This is a deterministic insertion
    heuristic, not a complete feasibility solver over arbitrary permutations.
    Inactive targets charge overhead once. P uses aligned universe coverage,
    with E fallback only when no feasible positive marginal P remains.

    Args:
        matrices (sequence):
            Per-target universe-by-planet detection-time matrices in days.
        windows (sequence): Per-target visibility intervals in days.
        budget (float): Total mission budget in days.
        objective (str, optional): E or P. Defaults to E.
        overhead (float, optional): Overhead per visit in days. Defaults to 0.
        multiplier (float, optional):
            Dimensionless allocated-time multiplier. Defaults to 1.
        cutoff (float, optional):
            Maximum science exposure per visit in days. Defaults to
            infinity.
        star_ids (array-like or None, optional):
            Unique target identifiers for deterministic ordering. Defaults
            to sequential indices.

    Returns:
        tuple:
            Per-target science allocation in days and chronological Visit records.
    """
    matrices = tuple(np.asarray(m, dtype=float) for m in matrices)
    windows = tuple(np.asarray(w, dtype=float).reshape(-1, 2) for w in windows)
    n = len(matrices)
    if (
        objective not in ("E", "P")
        or n == 0
        or len(windows) != n
        or not np.isfinite(budget)
        or budget < 0
        or not np.isfinite(overhead)
        or overhead < 0
        or not np.isfinite(multiplier)
        or multiplier < 1
        or np.isnan(cutoff)
        or cutoff <= 0
    ):
        raise ValueError("Invalid allocation configuration.")
    if star_ids is None:
        star_ids = np.arange(n)
    star_ids = np.asarray(star_ids)
    if star_ids.shape != (n,) or np.unique(star_ids).size != n:
        raise ValueError("Invalid star identifiers.")
    options = []
    universe_count = None
    for matrix, w in zip(matrices, windows):
        if (
            matrix.ndim != 2
            or matrix.shape[0] == 0
            or np.any(np.isnan(matrix) | (matrix <= 0))
        ):
            raise ValueError("Invalid detection thresholds.")
        if universe_count is None:
            universe_count = matrix.shape[0]
        if matrix.shape[0] != universe_count:
            raise ValueError("Planning universes are not aligned.")
        if (
            not np.all(np.isfinite(w))
            or np.any(w[:, 0] < 0)
            or np.any(w[:, 1] <= w[:, 0])
            or np.any(w[1:, 0] < w[:-1, 1])
        ):
            raise ValueError("Visibility windows must be sorted and disjoint.")
        finite = matrix[np.isfinite(matrix) & (matrix <= cutoff)]
        times, counts = np.unique(finite, return_counts=True)
        first = np.min(matrix, axis=1, initial=np.inf)
        options.append((times, np.cumsum(counts), first))

    allocation = np.zeros(n)
    covered = np.zeros(universe_count, dtype=bool)
    order = []
    visits = []

    while True:
        # Earliest completion of each prefix; latest departure of each suffix.
        prefix = np.r_[0.0, [v.end for v in visits]]
        suffix = np.empty(len(order) + 1)
        suffix[-1] = budget
        for pos in range(len(order) - 1, -1, -1):
            i = order[pos]
            w = windows[i]
            starts = np.minimum(w[:, 1], suffix[pos + 1]) - multiplier * allocation[i]
            # Backward subtraction can lose a few ULPs relative to the
            # strictly feasible forward witness at a saturated boundary.
            tolerance = 16 * np.finfo(float).eps * max(1.0, budget)
            valid = np.flatnonzero(starts >= np.maximum(w[:, 0], overhead) - tolerance)
            if not valid.size:
                raise RuntimeError("Invalid suffix of schedule witness.")
            suffix[pos] = max(visits[pos].departure, starts[valid[-1]] - overhead)
        positions = {i: pos for pos, i in enumerate(order)}
        used = multiplier * np.sum(allocation) + overhead * len(order)
        remaining = budget - used
        best_key = best = None
        for i in np.argsort(star_ids):
            w = windows[i]
            if not w.size:
                continue
            old = allocation[i]
            if i in positions:
                # Keep this star's position; exclude its own reservation.
                slots = np.array([positions[i]])
                left = prefix[slots]
                right = suffix[slots + 1]
            else:
                slots = np.arange(len(order) + 1)
                left, right = prefix, suffix
            starts = np.maximum(left[:, None] + overhead, w[None, :, 0])
            ends = np.minimum(right[:, None], w[None, :, 1])
            caps = np.max((ends - starts) / multiplier, axis=1)
            slot = int(np.argmax(caps))
            capacity = min(float(caps[slot]), cutoff)
            times, cumulative, first = options[i]
            costs = multiplier * (times - old) + (overhead if old == 0 else 0)
            eligible = (times > old) & (costs <= remaining) & (times <= capacity)
            if not np.any(eligible):
                continue
            ts, cost = times[eligible], costs[eligible]
            previous = np.searchsorted(times, old, side="right")
            old_count = cumulative[previous - 1] if previous else 0
            e_gain = cumulative[eligible] - old_count
            if objective == "P":
                p_gain = np.searchsorted(np.sort(first[~covered]), ts, side="right")
                priority = (p_gain > 0).astype(int)
                gain = np.where(p_gain > 0, p_gain, e_gain)
            else:
                priority = np.ones_like(e_gain)
                gain = e_gain
            rates = gain / cost
            j = np.lexsort((ts, cost, -gain, -rates, -priority))[0]
            key = (int(priority[j]), float(rates[j]), int(gain[j]), -float(cost[j]))
            if gain[j] > 0 and (best_key is None or key > best_key):
                best_key = key
                best = (int(i), float(ts[j]), int(slots[slot]))
        if best is None:
            break
        i, exposure, slot = best
        if allocation[i] == 0:
            order.insert(slot, i)
        allocation[i] = exposure
        covered |= options[i][2] <= exposure
        visits = pack_window_order(
            allocation, order, windows, budget, overhead, multiplier
        )
        if visits is None:
            raise RuntimeError("Accepted increment has no schedule witness.")
    return allocation, tuple(visits)


# ------------------------------------------------------------
# Top3 refinement
# ------------------------------------------------------------


def guided_swap_refinement(
    visits,
    stars,
    windows,
    budget,
    *,
    snr,
    objective="E",
    overhead=0.0,
    multiplier=1.0,
    cutoff=np.inf,
    native_check=None,
    progress=None,
):
    """Keep each target/exposure fixed; test a bounded set of order exchanges.

    Args:
        visits (tuple): Original chronological visits.
        stars (tuple or list): Aligned temporal-count providers in target order.
        windows (list): Intersections of native keepout and rate support.
        budget (float): Mission duration in days.
        snr (float): Detection threshold.
        objective (str): E or P; P uses E as a secondary objective.
        overhead (float): Overhead per observation in days.
        multiplier (float): Allocated-time multiplier.
        cutoff (float): Maximum science exposure per visit in days.
        native_check (callable or None): Verify a proposed visit's native keepout.
        progress (callable or None): Optional refinement-progress callback.

    Returns:
        tuple: Refined visit sequence, aligned universe counts, diagnostics and trace.

    Notes:
        Guide by the selected target's marginal reward at repacked starts;
        score at most three native-feasible swaps per target for three passes.
        Accept only strict improvement of the exact aligned mission counts.
    """
    top_k, passes = 3, 3
    if objective not in ("E", "P"):
        raise ValueError("Unsupported guided refinement configuration.")
    if (
        not np.isfinite(budget)
        or budget <= 0
        or not np.isfinite(snr)
        or snr <= 0
        or not np.isfinite(overhead)
        or overhead < 0
        or not np.isfinite(multiplier)
        or multiplier < 1
        or np.isnan(cutoff)
        or cutoff <= 0
    ):
        raise ValueError("Invalid physical constraints.")
    if not stars or len(stars) != len(windows):
        raise ValueError("Star/window mismatch.")
    n = len(stars[0].universe_ids)
    if n == 0 or any(not np.array_equal(s.universe_ids, np.arange(n)) for s in stars):
        raise ValueError("Unaligned planning universes.")
    windows = tuple(np.asarray(w, dtype=float).reshape(-1, 2) for w in windows)
    if any(
        np.any(~np.isfinite(w))
        or np.any(w[:, 0] < 0)
        or np.any(w[:, 1] <= w[:, 0])
        or np.any(w[1:, 0] < w[:-1, 1])
        for w in windows
    ):
        raise ValueError("Invalid visibility windows.")
    plan = tuple(visits)
    exposure = np.zeros(len(stars))
    metrics = dict(
        passes=passes,
        top_k=top_k,
        attempted_targets=0,
        guide_nodes=0,
        pack_calls=0,
        feasible_guides=0,
        full_swap_trials=0,
        native_rejections=0,
        accepted=0,
        shifted_visit_scores=0,
        integrations=0,
        guide_seconds=0.0,
        pack_seconds=0.0,
        integration_seconds=0.0,
        scoring_seconds=0.0,
    )
    start_clock = perf_counter()

    def validate(plan, check_native=False):
        seen = set()
        previous = 0.0
        for v in plan:
            if (
                v.star in seen
                or not 0 <= v.star < len(stars)
                or not all(
                    np.isfinite(x) for x in (v.departure, v.start, v.end, v.exposure)
                )
                or v.exposure <= 0
                or v.exposure > cutoff
                or v.departure < previous - 1e-10
                or v.end > budget
                or abs(v.start - v.departure - overhead) > 1e-10
                or abs(v.end - v.start - multiplier * v.exposure) > 1e-10
                or not np.any(
                    (windows[v.star][:, 0] <= v.start)
                    & (v.end <= windows[v.star][:, 1])
                )
            ):
                raise ValueError("Infeasible or repeated visit.")
            if check_native and native_check is not None and not native_check(v):
                raise ValueError("Native keepout rejected visit.")
            seen.add(v.star)
            previous = v.end

    validate(plan, True)
    for v in plan:
        exposure[v.star] = v.exposure

    def score(v):
        ts = perf_counter()
        c = np.asarray(stars[v.star].counts(v.start, v.exposure, snr))
        metrics["integrations"] += 1
        metrics["integration_seconds"] += perf_counter() - ts
        if c.shape != (n,) or c.dtype.kind not in "iu" or np.any(c < 0):
            raise ValueError("Invalid universe counts.")
        return c.astype(np.int64, copy=False)

    def key(total):
        e = int(total.sum())
        p = int(np.count_nonzero(total))
        return (e,) if objective == "E" else (p, e)

    rows = {v.star: score(v) for v in plan}
    total = sum(rows.values(), np.zeros(n, dtype=np.int64))
    initial = key(total)
    trace = []
    for pass_no in range(1, passes + 1):
        order = [v.star for v in plan]
        pass_accepts = 0
        for sid in order:
            metrics["attempted_targets"] += 1
            tg = perf_counter()
            pos = next(i for i, v in enumerate(plan) if v.star == sid)
            starts = np.array([v.start for v in plan])
            old_total = total - rows[sid]
            partners = set()
            # Sample the feasible START interval, not instantaneous zodi alone.
            # Project each sample onto the nearest other occupied science start.
            other = np.array([i for i in range(len(plan)) if i != pos], dtype=int)
            if other.size:
                for a, b in windows[sid]:
                    lo = max(float(a), overhead)
                    hi = min(float(b), budget) - multiplier * exposure[sid]
                    if hi < lo:
                        continue
                    for t in np.linspace(lo, hi, 17):
                        metrics["guide_nodes"] += 1
                        j = int(other[np.argmin(np.abs(starts[other] - t))])
                        partners.add(j)
            proposals = []
            for j in sorted(partners):
                lo, hi = sorted((pos, j))
                block_order = [v.star for v in plan[lo : hi + 1]]
                block_order[0], block_order[-1] = block_order[-1], block_order[0]
                before = plan[lo - 1].end if lo else 0.0
                after = plan[hi + 1].departure if hi + 1 < len(plan) else budget
                tick = perf_counter()
                block = pack_window_order(
                    exposure,
                    block_order,
                    windows,
                    after,
                    overhead,
                    multiplier,
                    now=before,
                )
                metrics["pack_calls"] += 1
                metrics["pack_seconds"] += perf_counter() - tick
                if block is None:
                    continue
                proposed_a = next(v for v in block if v.star == sid)
                a_counts = score(proposed_a)
                proposals.append(
                    (key(old_total + a_counts), j, lo, hi, block, a_counts)
                )
                metrics["feasible_guides"] += 1
            metrics["guide_seconds"] += perf_counter() - tg
            proposals.sort(key=lambda p: (p[0], -p[1]), reverse=True)
            best = None
            best_key = key(total)
            feasible_trials = 0
            for _, j, lo, hi, block, a_counts in proposals:
                old = {v.star: v for v in plan[lo : hi + 1]}
                if native_check is not None and any(
                    v != old[v.star] and not native_check(v) for v in block
                ):
                    metrics["native_rejections"] += 1
                    continue
                feasible_trials += 1
                metrics["full_swap_trials"] += 1
                changed = {}
                for v in block:
                    if v.start == old[v.star].start:
                        continue
                    changed[v.star] = a_counts if v.star == sid else score(v)
                    metrics["shifted_visit_scores"] += 1
                tick = perf_counter()
                trial = total.copy()
                for s, c in changed.items():
                    trial += c - rows[s]
                trial_key = key(trial)
                metrics["scoring_seconds"] += perf_counter() - tick
                if trial_key > best_key:
                    best_key = trial_key
                    best = (j, lo, hi, block, changed, trial)
                if feasible_trials == top_k:
                    break
            if best is not None:
                j, lo, hi, block, changed, trial = best
                partner = plan[j].star
                old_e, old_p = int(total.sum()), int(np.count_nonzero(total))
                plan = plan[:lo] + tuple(block) + plan[hi + 1 :]
                validate(plan)
                rows.update(changed)
                total = trial
                metrics["accepted"] += 1
                pass_accepts += 1
                trace.append(
                    dict(
                        pass_number=pass_no,
                        star=sid,
                        partner=partner,
                        changed=len(changed),
                        E_before=old_e / n,
                        P_before=old_p / n,
                        E_after=int(total.sum()) / n,
                        P_after=int(np.count_nonzero(total)) / n,
                    )
                )
            if progress is not None:
                progress(
                    pass_no,
                    metrics["attempted_targets"],
                    len(order) * passes,
                    metrics["accepted"],
                    perf_counter() - start_clock,
                )
        metrics[f"pass_{pass_no}_accepted"] = pass_accepts
    validate(plan, True)
    if {v.star: v.exposure for v in plan} != {v.star: v.exposure for v in visits}:
        raise RuntimeError("Refinement changed fixed allocation.")
    # Independent integration of final visit list, rather than trusting deltas.
    recomputed = sum((score(v) for v in plan), np.zeros(n, dtype=np.int64))
    if not np.array_equal(recomputed, total) or key(total) < initial:
        raise RuntimeError("Exact joint-score audit failed.")
    metrics.update(
        elapsed_seconds=perf_counter() - start_clock,
        planned_E=float(total.mean()),
        planned_P=float(np.mean(total > 0)),
    )
    return plan, total, metrics, trace


def plan_mgg(self, config, windows):
    """Plan MGG and optionally refine the order with Top3.

    Args:
        self (LIFESurveySimulation): Survey with initialized LIFE modules.
        config (dict): Mission planning inputs, with times in days.
        windows (list): Conservative visibility intervals by target, in days.

    Returns:
        numpy.ndarray: Science exposure by target in days.

    Notes:
        Updates only policy-specific diagnostics and planning state in config.
    """
    TL, comp, mode = self.TargetList, self.Completeness, config["mode"]
    budget, overhead = config["end"], config["overhead"]
    multiplier, objective = config["multiplier"], config["objective"]

    matrices = [matrix + 1e-10 for matrix in config["planning_matrices"]]

    allocation, visits = allocate_windowed_greedy(
        matrices,
        windows,
        budget,
        objective=objective,
        overhead=overhead,
        multiplier=multiplier,
        cutoff=config["cutoff"],
        star_ids=[comp.PlanetPopulation.get_ppop_star_id(name) for name in TL.Name],
    )

    if getattr(self, "life_mgg_top3", True) and visits:
        if self.life_temporal_cache_dir is not None:
            stars, fingerprint, _ = _load_temporal_planning(
                self,
                self._life_temporal_input_specs,
                self.life_temporal_cache_dir,
                expected_config_hash=self.life_temporal_cache_config_hash,
            )
            common = [
                intersect_windows(w, star.windows) for w, star in zip(windows, stars)
            ]
            config["temporal_cache_hash"] = fingerprint
        else:
            stars = tuple(
                LiveTemporalStar(self, i, w, m)
                for i, (w, m) in enumerate(zip(windows, config["planning_matrices"]))
            )
            common = windows
            # DarwinSIM uses the same thread-safe optical path as the static
            # parallel cache. Other foreground models retain the direct path.
            if mode.get("LIFE_local_zodi_model") == "darwinsim":
                for index, rate_windows in prepare_windows(
                    self, config, windows, visits
                ).items():
                    stars[index]._rates = rate_windows
        visits, _, metrics, trace = guided_swap_refinement(
            visits,
            stars,
            common,
            budget,
            snr=float(mode["SNR"]),
            objective=objective,
            overhead=overhead,
            multiplier=multiplier,
            cutoff=config["cutoff"],
            native_check=self._life_native_visit,
        )
        config["mgg_top3_diagnostics"] = metrics
        config["mgg_top3_trace"] = trace
        config["temporal_counts"] = {
            v.star: stars[v.star].counts(v.start, v.exposure, float(mode["SNR"]))
            for v in visits
        }

    config["windowed_visits"] = visits
    return allocation


# ============================================================
# AYO - Altruistic Yield Optimization
# ============================================================


def allocate_ayo(
    curves,
    options,
    budget,
    overhead,
    multiplier,
    objective="E",
    thresholds=None,
    windows=None,
):
    """Sacrifice inefficient targets and redistribute time by marginal E/P.

    For E, curves contain native expected-count PCHIP interpolants.
    For P, curves contain marginal target-probability interpolants
    used only to initialize the allocation. Joint probability is
    evaluated using aligned universe thresholds.

    Interpolants use time in seconds; thresholds use days. ``options`` are exact threshold times (days), cumulative counts
    per universe, and efficiencies from the same planning population.
    All resource arguments are in days except the dimensionless multiplier.
    The result is science integration time in days for every target.

    Redistribution uses interpolation-bin-sized steps and charges
    overhead for active targets. Probability optimization uses
    expected yield as a secondary objective and extends active
    exposures when no further probability gain is feasible.
    The best exact allocation is retained. Keepout and chronological
    scheduling are handled separately.

    Args:
        curves (sequence):
            Per-target PCHIP reward interpolators with exposure in seconds.
        options (sequence):
            Aligned exact threshold times in days, cumulative rewards, and
            efficiencies.
        budget (float): Total mission budget in days.
        overhead (float): Overhead per active target in days.
        multiplier (float): Dimensionless allocated-time multiplier.
        objective (str, optional): E or P. Defaults to E.
        thresholds (numpy.ndarray or None, optional):
            Aligned first-detection times in days for P. Defaults to None.
        windows (sequence or None, optional):
            Per-target visibility windows in days; None selects static
            allocation. Defaults to None.

    Returns:
        numpy.ndarray or tuple:
            Science allocation in days; when windows are provided, also the
            chronological visit witness.
    """
    n = len(curves)

    if objective not in ("E", "P"):
        raise ValueError("Objective must be E or P.")

    if objective == "P":
        _, thresholds = _joint_probability_inputs(np.zeros(n), thresholds)

    if n != len(options) or not np.isfinite(budget) or budget < 0:
        raise ValueError("Invalid AYO inputs.")
    if not np.isfinite(overhead) or overhead < 0:
        raise ValueError("Invalid AYO overhead.")
    if not np.isfinite(multiplier) or multiplier < 1:
        raise ValueError("Invalid AYO multiplier.")
    if not n or budget <= overhead:
        return (np.zeros(n), ()) if windows is not None else np.zeros(n)

    edges = np.asarray(curves[0].x, dtype=float)
    if edges.size < 2 or edges[0] != 0 or not np.all(np.diff(edges) > 0):
        raise ValueError("Invalid AYO interpolation grid.")
    if not all(np.array_equal(c.x, edges) for c in curves):
        raise ValueError("AYO curves must use the same interpolation grid.")
    upper = edges[-1] / 86400.0
    step = (edges[1] - edges[0]) / 86400.0
    if upper <= 0 or not np.isclose(np.diff(edges), edges[1] - edges[0]).all():
        raise ValueError("AYO requires a uniform interpolation grid.")
    coefficients = np.stack([c.c for c in curves], axis=-1)
    ids = np.arange(n)
    order = None
    individual_caps = (
        np.full(n, upper)
        if windows is None
        else window_caps(windows, budget, overhead, multiplier, upper)
    )

    def reachable_caps(t):
        if windows is None:
            return individual_caps
        return ordered_window_caps(
            t, order, windows, budget, overhead, multiplier, upper
        )

    def smooth(t, derivative=False):
        seconds = np.clip(t * 86400.0, edges[0], edges[-1])
        j = np.clip(
            np.searchsorted(edges, seconds, side="right") - 1, 0, edges.size - 2
        )
        dx = seconds - edges[j]
        a, b, c, d = coefficients[:, j, ids]
        if derivative:
            return ((3 * a * dx + 2 * b) * dx + c) * 86400.0
        return ((a * dx + b) * dx + c) * dx + d

    def smooth_total(t):
        if objective == "P":
            return smooth_joint_probability(t, thresholds, step)[0]

        return float(smooth(t).sum())

    def exact_expected_yield(t):
        total = 0.0

        for exposure, (times, rewards, _) in zip(t, options):
            j = np.searchsorted(times, exposure, side="right")

            if j:
                total += rewards[j - 1]

        return float(total)

    def exact(t):
        expected = exact_expected_yield(t)

        if objective == "P":
            return (
                exact_joint_probability(t, thresholds),
                expected,
            )

        return expected

    def cost(t):
        return float(multiplier * np.sum(t) + overhead * np.count_nonzero(t))

    def sacrifice(t):
        active = np.flatnonzero(t > 0)

        if objective == "P":
            _, _, losses = smooth_joint_probability(t, thresholds, step)
        else:
            losses = smooth(t)

        efficiency = losses[active] / (overhead + multiplier * t[active])

        if windows is not None and objective == "P":
            e = np.array(
                [
                    (
                        options[i][1][
                            np.searchsorted(options[i][0], t[i], side="right") - 1
                        ]
                        if np.searchsorted(options[i][0], t[i], side="right")
                        else 0.0
                    )
                    for i in active
                ]
            )
            victim = active[
                np.lexsort(
                    (active, e / (overhead + multiplier * t[active]), efficiency)
                )[0]
            ]
        else:
            victim = active[np.argmin(efficiency)]
        t[victim] = 0.0

    def extend_expected_yield(t, active, remaining):
        """Extend an active exposure using exact marginal yield."""
        best_key = None
        best_target = None
        best_time = None
        caps = reachable_caps(t)

        for i in np.flatnonzero(active):
            times, rewards, _ = options[i]

            current = np.searchsorted(times, t[i], side="right")

            reachable = min(caps[i], t[i] + remaining)

            stop = np.searchsorted(times, reachable, side="right")

            if stop <= current:
                continue

            current_reward = rewards[current - 1] if current else 0.0

            for j in range(current, stop):
                delta_time = times[j] - t[i]
                delta_reward = rewards[j] - current_reward

                if delta_time <= 0 or delta_reward <= 0:
                    continue

                key = (
                    delta_reward / (multiplier * delta_time),
                    delta_reward,
                    -delta_time,
                    -i,
                )

                if best_key is None or key > best_key:
                    best_key = key
                    best_target = i
                    best_time = times[j]

        if best_target is None:
            return False

        previous = t[best_target]
        t[best_target] = best_time
        if (
            windows is not None
            and pack_window_order(t, order, windows, budget, overhead, multiplier)
            is None
        ):
            t[best_target] = previous
            return False
        return True

    def extend_probability(t, active, remaining):
        """Cross a gradient plateau using exact probability gain."""
        covered = np.any(
            thresholds <= t[:, None],
            axis=0,
        )

        best_key = None
        best_target = None
        best_time = None
        caps = reachable_caps(t)

        for i in np.flatnonzero(active):
            reachable = min(caps[i], t[i] + remaining)

            uncovered = thresholds[i, ~covered]

            feasible = uncovered[(uncovered > t[i]) & (uncovered <= reachable)]

            times, counts = np.unique(
                feasible,
                return_counts=True,
            )

            gains = np.cumsum(counts) / covered.size

            for exposure, gain in zip(times, gains):
                delta_time = exposure - t[i]

                key = (
                    gain / (multiplier * delta_time),
                    gain,
                    -delta_time,
                    -i,
                )

                if best_key is None or key > best_key:
                    best_key = key
                    best_target = i
                    best_time = exposure

        if best_target is None:
            return False

        previous = t[best_target]
        t[best_target] = best_time
        if (
            windows is not None
            and pack_window_order(t, order, windows, budget, overhead, multiplier)
            is None
        ):
            t[best_target] = previous
            return False
        return True

    def redistribute(t):
        # Once sacrificed, a target cannot re-enter this AYO allocation.
        active = t > 0
        for _ in range(int(np.ceil(budget / (multiplier * step))) + n + 2):
            remaining = (budget - cost(t)) / multiplier
            if remaining <= 1e-10:
                break
            caps = reachable_caps(t)
            increments = np.minimum(
                np.minimum(step, remaining), np.maximum(caps - t, 0)
            )
            feasible = active & (increments > 1e-10)
            if not np.any(feasible):
                break
            if objective == "P":
                covered = np.any(
                    thresholds <= t[:, None],
                    axis=0,
                )

                reachable = np.minimum(caps, t + remaining)

                probability_gain_possible = np.any(
                    active[:, None]
                    & (~covered)[None, :]
                    & (thresholds <= reachable[:, None])
                )

                if not probability_gain_possible:
                    if extend_expected_yield(t, active, remaining):
                        continue

                    break

                _, gradient, _ = smooth_joint_probability(t, thresholds, step)
            else:
                gradient = smooth(t, derivative=True)

            gradient = np.maximum(gradient, 0)
            gradient[~feasible] = -np.inf
            i = int(np.argmax(gradient))
            if gradient[i] <= 0:
                if objective == "P":
                    extended = extend_probability(t, active, remaining)
                else:
                    extended = extend_expected_yield(t, active, remaining)

                if extended:
                    continue

                break

            previous = t[i]
            if windows is None:
                t[i] += increments[i]
                continue
            t[i] = min(t[i] + increments[i], caps[i])
            if (
                pack_window_order(t, order, windows, budget, overhead, multiplier)
                is None
            ):
                t[i] = np.nextafter(t[i], previous)
                if (
                    pack_window_order(t, order, windows, budget, overhead, multiplier)
                    is None
                ):
                    t[i] = previous
                    break
        return t

    # Seed at peak marginal target reward per charged time.
    positive = edges[1:] / 86400.0
    grid_yield = np.stack([c(edges[1:]) for c in curves])
    grid_rates = grid_yield / (overhead + multiplier * positive)
    if windows is not None:
        grid_rates = np.where(
            positive[None, :] <= individual_caps[:, None], grid_rates, 0.0
        )
    j = np.argmax(grid_rates, axis=1)
    t = positive[j].copy()
    t[grid_rates[ids, j] <= 0] = 0.0

    while cost(t) > budget:
        sacrifice(t)
    if windows is not None:
        while True:
            order = window_order(t, windows, budget, overhead, multiplier)
            if order is not None:
                break
            sacrifice(t)
    best = t.copy()
    best_yield = exact(best)
    t = redistribute(t)
    score = exact(t)
    if score > best_yield:
        best, best_yield = t.copy(), score
    smooth_yield = smooth_total(t)

    while np.count_nonzero(t) > 1:
        candidate = t.copy()
        sacrifice(candidate)
        candidate = redistribute(candidate)
        score = exact(candidate)
        if score > best_yield:
            best, best_yield = candidate.copy(), score
        new_smooth = smooth_total(candidate)
        if new_smooth <= smooth_yield + 1e-10:
            break
        t, smooth_yield = candidate, new_smooth

    if cost(best) > budget + 1e-9 or np.any(best > upper + 1e-9):
        raise RuntimeError("AYO returned an infeasible allocation.")
    if windows is not None:
        visits = pack_window_order(best, order, windows, budget, overhead, multiplier)
        if visits is None:
            raise RuntimeError("AYO output lacks a chronological witness.")
        return best, visits
    return best


def plan_ayo(self, config, n_bins):
    """Plan the AYO allocation using native completeness curves.

    Args:
        self (LIFESurveySimulation): Survey with initialized LIFE modules.
        config (dict): Mission planning inputs, with times in days.
        n_bins (int): Number of completeness interpolation bins.

    Returns:
        numpy.ndarray: Science exposure by target in days.

    Notes:
        Fits the original time quantities to preserve exact threshold boundaries.
    """
    TL, comp, mode = self.TargetList, self.Completeness, config["mode"]
    budget, overhead = config["end"], config["overhead"]
    multiplier, objective = config["multiplier"], config["objective"]

    if budget <= overhead:
        return np.zeros(TL.nStars)

    upper = min(config["cutoff"], (budget - overhead) / multiplier)
    curve_name = (
        "expected_detections" if objective == "E" else "probability_at_least_one"
    )
    curves = [
        comp._fit_detection_curves(
            comp.get_ppop_detection_times(TL, sInd, mode), upper * 86400.0, n_bins
        )[curve_name][0]
        for sInd in range(TL.nStars)
    ]

    return allocate_ayo(
        curves,
        config["options"],
        budget,
        overhead,
        multiplier,
        objective=objective,
        thresholds=config.get("coverage_thresholds"),
    )


# ============================================================
# SLSQP - Sequential Least Squares Quadratic Programming
# (including BILP - Binary Integer Linear Programming initialization)
# ============================================================


# ------------------------------------------------------------
# BILP initialization
# ------------------------------------------------------------


class _LIFEBILPDeadline(RuntimeError):
    """Overall initialization deadline reached."""


class _LIFEBILPNoIncumbent(RuntimeError):
    """CBC has not returned a feasible incumbent."""


class _LIFEPSeedSaturated(Exception):
    """Exact empirical probability has reached its upper bound."""


def initialize_life_bilp(
    self,
    budget,
    mode,
    objective="E",
    thresholds=None,
    reference_times=None,
    visibility_caps=None,
):
    """Select a fixed-exposure LIFE target subset using BILP.

    Args:
        self (LIFESurveySimulation):
            Survey simulation providing the configured LIFE modules.
        budget (astropy.units.Quantity):
            Total available observing time, including overhead.
        mode (dict):
            LIFE reference detection observing mode.
        objective (str):
            Mission objective, expected yield ("E") or detection
            probability ("P").
        thresholds (numpy.ndarray or None):
            First-detection time thresholds in days for the
            probability objective.
        reference_times (astropy.units.Quantity or None):
            Reference integration times for all targets. Defaults
            to TargetList.int_tmin.
        visibility_caps (numpy.ndarray or None):
            Per-target upper limits on science integration times
            imposed by visibility constraints, in days.

    Returns:
        astropy.units.Quantity:
            Initial science integration times in days, with zero
            assigned to unselected targets.

    Notes:
        Adapted from the fixed-time BILP initialization in
        EXOSIMS SLSQPScheduler. Uses exact expected planet
        counts from the independent planning population.

        This is a static allocation, not a chronological schedule.
    """
    TL = self.TargetList
    OS = self.OpticalSystem
    Obs = self.Observatory

    if objective not in ("E", "P"):
        raise ValueError("Objective must be E or P.")

    if mode is not TL.filter_mode:
        raise ValueError("BILP requires the LIFE reference observing mode.")

    if objective == "P":
        _, thresholds = _joint_probability_inputs(np.zeros(TL.nStars), thresholds)

    if not isinstance(budget, u.Quantity):
        raise TypeError("budget must be a time Quantity.")

    total = np.asarray(budget.to_value(u.day), dtype=float)

    if total.ndim != 0 or not np.isfinite(total) or total < 0:
        raise ValueError("budget must be finite, nonnegative and scalar.")

    overhead = (Obs.settlingTime + mode["syst"]["ohTime"]).to_value(u.day)

    multiplier = float(mode["timeMultiplier"])

    if not np.isfinite(overhead) or overhead < 0:
        raise ValueError("Observation overhead must be finite and nonnegative.")

    if not np.isfinite(multiplier) or multiplier < 1:
        raise ValueError("timeMultiplier must be finite and at least one.")

    reference = TL.int_tmin if reference_times is None else reference_times
    times = np.asarray(reference.to_value(u.day), dtype=float)

    if times.shape != (TL.nStars,):
        raise ValueError("Reference integration times must match the target list.")

    if visibility_caps is not None:
        times = np.minimum(times, visibility_caps)
    allocation = np.zeros(TL.nStars)
    costs = times * multiplier + overhead
    cutoff = OS.intCutoff.to_value(u.day)

    valid = (
        np.isfinite(times)
        & (times > 0)
        & (times * multiplier <= cutoff)
        & (costs <= total)
    )

    sInds = np.flatnonzero(valid)

    if sInds.size == 0:
        return allocation * u.day

    if objective == "E":
        statistics = self.Completeness.get_ppop_detection_statistics(
            times[sInds] * u.day,
            TL,
            sInds,
            mode,
            continuous=False,
        )

        rewards = np.asarray(
            statistics["expected_detections"],
            dtype=float,
        )

    else:
        coverage = thresholds[sInds] <= times[sInds, None]

        rewards = np.mean(coverage, axis=1)

    if (
        rewards.shape != sInds.shape
        or np.any(~np.isfinite(rewards))
        or np.any(rewards < 0)
    ):
        raise ValueError("Invalid LIFE expected detection counts.")

    productive = rewards > 0
    sInds = sInds[productive]
    rewards = rewards[productive]

    if sInds.size == 0:
        return allocation * u.day

    solver = pywraplp.Solver(
        "LIFEBILP",
        pywraplp.Solver.CBC_MIXED_INTEGER_PROGRAMMING,
    )

    variables = [solver.IntVar(0, 1, f"x{index}") for index in sInds]

    constraint = solver.Constraint(
        0.0,
        float(total),
    )

    solver_objective = solver.Objective()

    for variable, index in zip(variables, sInds):
        constraint.SetCoefficient(variable, float(costs[index]))

    if objective == "E":
        for variable, reward in zip(variables, rewards):
            solver_objective.SetCoefficient(variable, float(reward))

    else:
        coverage = thresholds[sInds] <= times[sInds, None]

        # Identical coverage patterns can share one variable.
        patterns, multiplicities = np.unique(
            coverage.T,
            axis=0,
            return_counts=True,
        )

        n_universes = thresholds.shape[1]

        for j, (pattern, count) in enumerate(zip(patterns, multiplicities)):
            if not np.any(pattern):
                continue

            # Continuous y is sufficient because x is binary
            # and every y has a positive objective coefficient.
            y = solver.NumVar(0.0, 1.0, f"coverage{j}")

            constraint_p = solver.Constraint(-solver.infinity(), 0.0)

            constraint_p.SetCoefficient(y, 1.0)

            for i in np.flatnonzero(pattern):
                constraint_p.SetCoefficient(variables[i], -1.0)

            solver_objective.SetCoefficient(y, float(count) / n_universes)

    solver_objective.SetMaximization()
    deadline = getattr(self, "_life_bilp_deadline", None)
    limit_ms = 5 * 60 * 1000
    # Joint coverage can be much harder than additive yield. Reserve time
    # for multiple epsilon trials; leave E and fixed-time BILP unchanged.
    if objective == "P" and reference_times is not None:
        limit_ms = min(limit_ms, 15_000)
    if deadline is not None:
        remaining = deadline - perf_counter()
        if remaining <= 0:
            raise _LIFEBILPDeadline("LIFE initialization time budget exhausted.")
        limit_ms = min(limit_ms, max(1, int(1000 * remaining)))
    solver.SetTimeLimit(limit_ms)
    started = perf_counter()
    cpu_started = process_time()
    status = solver.Solve()
    elapsed = perf_counter() - started
    cpu_elapsed = process_time() - cpu_started
    statuses = {
        pywraplp.Solver.OPTIMAL: "OPTIMAL",
        pywraplp.Solver.FEASIBLE: "FEASIBLE",
        pywraplp.Solver.INFEASIBLE: "INFEASIBLE",
        pywraplp.Solver.UNBOUNDED: "UNBOUNDED",
        pywraplp.Solver.ABNORMAL: "ABNORMAL",
        pywraplp.Solver.NOT_SOLVED: "NOT_SOLVED",
    }
    record = {
        "stage": "fixed_time" if reference_times is None else "fixed_epsilon",
        "objective": objective,
        "status": statuses.get(status, str(status)),
        "solve_seconds": elapsed,
        "solve_cpu_seconds": cpu_elapsed,
        "time_limit_seconds": limit_ms / 1000.0,
        "candidate_targets": int(sInds.size),
        "incumbent": None,
        "best_bound": None,
        "absolute_gap": None,
        "relative_gap": None,
    }
    if getattr(self, "_life_bilp_diagnostics", None) is None:
        self._life_bilp_diagnostics = []
    self._life_bilp_diagnostics.append(record)
    if status == pywraplp.Solver.NOT_SOLVED:
        raise _LIFEBILPNoIncumbent("LIFE BILP found no verified incumbent.")
    if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        raise RuntimeError(f"LIFE BILP failed: {record['status']}.")
    if not solver.VerifySolution(1e-7, False):
        raise RuntimeError("LIFE BILP incumbent failed solver verification.")
    values = np.array([v.solution_value() for v in variables])
    if np.any(~np.isfinite(values)) or np.any(np.abs(values - np.rint(values)) > 1e-7):
        raise RuntimeError("LIFE BILP returned nonintegral target decisions.")
    selected = values > 0.5
    selected_indices = sInds[selected]
    if np.sum(costs[selected_indices]) > total + 1e-10:
        raise RuntimeError("LIFE BILP exceeded the observing budget.")
    allocation[selected_indices] = times[selected_indices]
    # Compute the incumbent value from the returned binary allocation, not
    # solely the auxiliary coverage variables of a time-limited solver.
    incumbent = (
        float(np.sum(rewards[selected]))
        if objective == "E"
        else exact_joint_probability(allocation, thresholds)
    )
    bound = float(solver_objective.BestBound())
    if objective == "P":
        bound = min(bound, 1.0)
    if status == pywraplp.Solver.OPTIMAL:
        bound = incumbent
    record["incumbent"] = incumbent
    if np.isfinite(bound) and bound >= incumbent - 1e-7:
        gap = max(0.0, bound - incumbent)
        record.update(
            best_bound=max(bound, incumbent),
            absolute_gap=gap,
            relative_gap=(
                gap / abs(incumbent) if incumbent else (0.0 if gap == 0 else None)
            ),
        )
    return allocation * u.day


def life_fixed_epsilon_times(curves, epsilon):
    """Numerically invert a common reward gradient for LIFE PCHIP curves.

    Curves have seconds as the independent variable. Epsilon is reward/day.
    Where the inverse is multivalued, select the maximum of C(t)-epsilon*t
    among stationary points and knots; an interior maximum has C'(t)=epsilon.
    Ties choose the shortest time. This is the LIFE-specific replacement for
    the coronagraph analytic inversion, not an additional optimizer stage.

    Args:
        curves (sequence): Per-target PCHIP reward interpolators in seconds.
        epsilon (float): Common reward gradient in reward per day.

    Returns:
        numpy.ndarray: Selected science exposures in days.
    """
    if not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError("Epsilon must be finite and nonnegative.")
    times = []
    for curve in curves:
        roots = curve.derivative().solve(y=epsilon / 86400.0, extrapolate=False)
        roots = roots[np.isfinite(roots)]
        candidates = np.unique(np.concatenate((curve.x, roots)))
        candidates = candidates[(candidates >= 0) & (candidates <= curve.x[-1])]
        values = curve(candidates) - epsilon * (candidates / 86400.0)
        # Prefer the shorter exposure on numerically equal plateaus.
        best = np.flatnonzero(values >= np.max(values) - 1e-12)[0]
        times.append(candidates[best] / 86400.0)
    return np.asarray(times, dtype=float)


def initialize_life_slsqp(
    self, budget, mode, n_bins=400, objective="E", thresholds=None, window_config=None
):
    """Bound the seed search and preserve per-solve diagnostics, even on failure.

    The default total initialization budget is 300 seconds. An individual
    CBC solve receives at most the remaining budget. P=1 is an exact upper
    bound, so no additional seed search is required after it is attained.

    Args:
        self (LIFESurveySimulation):
            Initialized survey providing the planning population and
            mission resources.
        budget (astropy.units.Quantity): Total available mission observing time.
        mode (dict): Detection observing mode.
        n_bins (int, optional):
            Number of completeness interpolation intervals. Defaults to
            400.
        objective (str, optional): E or P. Defaults to E.
        thresholds (numpy.ndarray or None, optional):
            Aligned target-by-universe first-detection times in days for P.
            Defaults to None.
        window_config (tuple or None, optional):
            Visibility intervals, detection matrices, budget, overhead,
            multiplier and cutoff in days except multiplier. Defaults to
            None.

    Returns:
        astropy.units.Quantity:
            Selected initial science exposures in days, using fixed-time or
            common-epsilon BILP seeds.
    """
    started = perf_counter()
    cpu_started = process_time()
    previous_deadline = getattr(self, "_life_bilp_deadline", None)
    self._life_bilp_deadline = started + 300.0
    self._life_bilp_diagnostics = []
    self._life_slsqp_initialization = None
    try:
        return _initialize_life_slsqp_bounded(
            self,
            budget,
            mode,
            n_bins=n_bins,
            objective=objective,
            thresholds=thresholds,
            window_config=window_config,
        )
    finally:
        if self._life_slsqp_initialization is None:
            self._life_slsqp_initialization = {"termination": "failed"}
        self._life_slsqp_initialization.update(
            initialization_wall_seconds=perf_counter() - started,
            initialization_cpu_seconds=process_time() - cpu_started,
            initialization_limit_seconds=300.0,
            fixed_epsilon_p_solve_limit_seconds=15.0 if objective == "P" else None,
            bilp_calls=list(self._life_bilp_diagnostics),
            bilp_solve_seconds=sum(
                r["solve_seconds"] for r in self._life_bilp_diagnostics
            ),
            bilp_solve_cpu_seconds=sum(
                r["solve_cpu_seconds"] for r in self._life_bilp_diagnostics
            ),
        )
        self._life_bilp_deadline = previous_deadline


def _initialize_life_slsqp_bounded(
    self, budget, mode, n_bins=400, objective="E", thresholds=None, window_config=None
):
    """Select the better of fixed-time and fixed-epsilon BILP seeds.

    Follows upstream SLSQPScheduler's two-stage initialization. The epsilon
    inversion and its bounds are determined from LIFE population curves rather
    than the coronagraph count-rate formula. For P the inversion uses marginal
    target probability curves; BILP and seed ranking use exact joint coverage.
    The bounded search is heuristic for empirical, possibly non-unimodal data.

    Args:
        self (LIFESurveySimulation):
            Initialized survey providing the planning population and
            mission resources.
        budget (astropy.units.Quantity): Total available mission observing time.
        mode (dict): Detection observing mode.
        n_bins (int, optional):
            Number of completeness interpolation intervals. Defaults to
            400.
        objective (str, optional): E or P. Defaults to E.
        thresholds (numpy.ndarray or None, optional):
            Aligned target-by-universe first-detection times in days for P.
            Defaults to None.
        window_config (tuple or None, optional):
            Visibility intervals, detection matrices, budget, overhead,
            multiplier and cutoff in days except multiplier. Defaults to
            None.

    Returns:
        astropy.units.Quantity: Selected feasible seed science exposures in days.
    """
    if not isinstance(n_bins, (int, np.integer)) or n_bins < 2:
        raise ValueError("Invalid LIFE completeness resolution.")

    def seed(reference_times=None):
        kwargs = {} if reference_times is None else {"reference_times": reference_times}
        if window_config is None:
            return initialize_life_bilp(
                self, budget, mode, objective=objective, thresholds=thresholds, **kwargs
            )
        w, matrices, total, oh, mult, cutoff = window_config
        caps = window_caps(w, total, oh, mult, cutoff)
        allocation = initialize_life_bilp(
            self,
            budget,
            mode,
            objective=objective,
            thresholds=thresholds,
            visibility_caps=caps,
            **kwargs,
        ).to_value(u.day)
        allocation, _ = repair_window_seed(
            allocation, matrices, w, total, oh, mult, cutoff, objective, thresholds
        )
        return allocation * u.day

    fixed = seed()
    TL = self.TargetList
    comp = self.Completeness
    total = float(budget.to_value(u.day))
    overhead = float(
        (self.Observatory.settlingTime + mode["syst"]["ohTime"]).to_value(u.day)
    )
    multiplier = float(mode["timeMultiplier"])
    upper = min(
        (total - overhead) / multiplier,
        float(self.OpticalSystem.intCutoff.to_value(u.day)) / multiplier,
    )
    if upper <= 0 or TL.nStars == 0:
        self._life_slsqp_initialization = {
            "fixed_time_reward": 0.0,
            "selected_reward": 0.0,
            "selected_seed": "fixed_time",
            "epsilon_per_day": None,
            "epsilon_max_per_day": 0.0,
            "epsilon_search_success": None,
            "epsilon_trials": [],
        }
        return fixed
    matrices = [comp.get_ppop_detection_times(TL, i, mode) for i in range(TL.nStars)]
    if objective == "P" and thresholds is None:
        raise ValueError("Joint probability requires aligned thresholds.")
    name = "expected_detections" if objective == "E" else "probability_at_least_one"
    curves = [
        comp._fit_detection_curves(m, upper * 86400.0, n_bins)[name][0]
        for m in matrices
    ]

    def exact(allocation):
        days = allocation.to_value(u.day)
        if objective == "P":
            return exact_joint_probability(days, thresholds)
        return float(
            np.sum(
                comp.get_ppop_detection_statistics(
                    allocation, TL, np.arange(TL.nStars), mode, continuous=False
                )["expected_detections"]
            )
        )

    fixed_score = exact(fixed)
    best, best_score = fixed.copy(), fixed_score
    records = []
    best_epsilon = None
    cache = {}

    def evaluate(epsilon):
        nonlocal best, best_score, best_epsilon
        epsilon = float(epsilon)
        if perf_counter() >= self._life_bilp_deadline:
            raise _LIFEBILPDeadline("LIFE initialization time budget exhausted.")
        if epsilon not in cache:
            times = life_fixed_epsilon_times(curves, epsilon)
            try:
                allocation = seed(times * u.day)
            except _LIFEBILPNoIncumbent:
                # The fixed-time seed is already feasible. Skip only this
                # unproductive trial, not unexpected solver/model failures.
                cache[epsilon] = 0.0
                records.append(
                    {
                        "epsilon_per_day": epsilon,
                        "reward": None,
                        "targets": None,
                        "status": "no_incumbent",
                    }
                )
                return 0.0
            score = exact(allocation)
            cache[epsilon] = score
            records.append(
                {
                    "epsilon_per_day": epsilon,
                    "reward": score,
                    "targets": int(np.count_nonzero(allocation.value)),
                }
            )
            if score > best_score:
                best, best_score, best_epsilon = allocation.copy(), score, epsilon
            if objective == "P" and best_score == 1.0:
                raise _LIFEPSeedSaturated
        return -cache[epsilon]

    # Upstream uses [0,7], empirically chosen for its coronagraph. For LIFE,
    # use a data-derived upper bound reachable by at least two productive stars
    # when possible. Include derivative extrema as well as interval endpoints.
    peaks = []
    for curve in curves:
        derivative = curve.derivative()
        roots = derivative.derivative().roots(extrapolate=False)
        points = np.unique(np.concatenate((curve.x, roots[np.isfinite(roots)])))
        points = points[(points >= 0) & (points <= curve.x[-1])]
        peaks.append(max(0.0, float(np.max(derivative(points))) * 86400.0))
    positive = sorted(p for p in peaks if p > 0)
    epsilon_max = (
        positive[-2] if len(positive) >= 2 else (positive[-1] if positive else 0.0)
    )
    result = None
    termination = "no_positive_gradient"
    try:
        if objective == "P" and best_score == 1.0:
            raise _LIFEPSeedSaturated
        if epsilon_max > 0:
            if objective == "E":
                evaluate(0.0)
                evaluate(epsilon_max)
            # Start P with an interior trial rather than the expensive
            # longest-exposure endpoint. The exact best seed is retained.
            result = minimize_scalar(
                evaluate,
                method="bounded",
                bounds=(0.0, epsilon_max),
                options={"xatol": 1e-3, "maxiter": 60},
            )
            evaluate(result.x)
            if objective == "P":
                evaluate(epsilon_max)
                evaluate(0.0)
            termination = (
                "scalar_converged" if result.success else "scalar_iteration_limit"
            )
    except _LIFEPSeedSaturated:
        termination = "probability_saturated"
    except _LIFEBILPDeadline:
        termination = "time_budget"
    self._life_slsqp_initialization = {
        "fixed_time_reward": fixed_score,
        "selected_reward": best_score,
        "selected_seed": "fixed_epsilon" if best_epsilon is not None else "fixed_time",
        "epsilon_per_day": best_epsilon,
        "epsilon_max_per_day": epsilon_max,
        "epsilon_search_success": None if result is None else bool(result.success),
        "termination": termination,
        "epsilon_trials": records,
    }
    return best


# ------------------------------------------------------------
# Continuous optimization
# ------------------------------------------------------------


def accept_saturated_probability_secondary(primary, candidate, matrices, thresholds):
    """Accept a secondary E allocation only after exact P saturation.

    Args:
        primary (numpy.ndarray): Current P-optimal science allocation in days.
        candidate (numpy.ndarray): Proposed secondary E allocation in days.
        matrices (sequence):
            Per-target universe-by-planet detection-time matrices in days.
        thresholds (numpy.ndarray): Aligned first-detection thresholds in days.

    Returns:
        bool: Whether the proposal preserves saturated P and improves E.
    """
    p0, e0 = exact_window_score(primary, matrices, "P", thresholds)
    p1, e1 = exact_window_score(candidate, matrices, "P", thresholds)
    return bool(p0 == 1.0 and p1 >= p0 and e1 > e0)


def repair_window_seed(
    t,
    matrices,
    windows,
    budget,
    overhead,
    multiplier,
    cutoff,
    objective,
    thresholds=None,
):
    """Clip individual exposures and sacrifice inefficient selected targets.

    Used only to construct a feasible SLSQP seed, not to optimize its times.

    Args:
        t (array-like): Initial per-target science exposures in days.
        matrices (sequence):
            Per-target universe-by-planet detection-time matrices in days.
        windows (sequence): Per-target visibility intervals in days.
        budget (float): Total mission budget in days.
        overhead (float): Overhead charged per observation in days.
        multiplier (float): Dimensionless allocated-time multiplier.
        cutoff (float): Maximum individual science exposure in days.
        objective (str): E or P.
        thresholds (numpy.ndarray or None, optional):
            Aligned first-detection times in days for P. Defaults to None.

    Returns:
        tuple: Feasible science allocation in days and chronological target order.
    """
    t = np.minimum(
        np.asarray(t, dtype=float),
        window_caps(windows, budget, overhead, multiplier, cutoff),
    )
    for i, m in enumerate(matrices):
        if not np.any(m <= t[i]):
            t[i] = 0.0
    while True:
        order = window_order(t, windows, budget, overhead, multiplier)
        if order is not None:
            return t, order
        active = np.flatnonzero(t > 0)
        if not active.size:
            raise RuntimeError("Empty schedule should always be feasible.")
        e = np.array(
            [np.count_nonzero(m <= x) / m.shape[0] for m, x in zip(matrices, t)]
        )
        p = np.zeros_like(e)
        if objective == "P":
            hits = thresholds <= t[:, None]
            p = np.mean(hits & (hits.sum(axis=0) == 1), axis=1)
        victim = min(
            active,
            key=lambda i: (
                p[i] / (overhead + multiplier * t[i]),
                e[i] / (overhead + multiplier * t[i]),
                int(i),
            ),
        )
        t[victim] = 0.0


def refine_windowed_slsqp(
    initial,
    order,
    matrices,
    curves,
    windows,
    budget,
    overhead,
    multiplier,
    cutoff,
    objective="E",
    thresholds=None,
):
    """Continuous joint exposure/start-time solve for reserved windows.

    The seed determines the discrete target order and window assignments.
    A solve may change all science exposures and starts simultaneously.
    No aHGS allocation is used. Fixed windows/active set are an explicit
    heuristic restriction. Exact-score guard retains a feasible incumbent.

    Args:
        initial (array-like): Feasible initial science exposures in days.
        order (sequence): Reserved chronological target order.
        matrices (sequence):
            Per-target universe-by-planet detection-time matrices in days.
        curves (sequence):
            PCHIP expected-count interpolators with exposures in seconds.
        windows (sequence): Per-target visibility intervals in days.
        budget (float): Total mission budget in days.
        overhead (float): Overhead charged per observation in days.
        multiplier (float): Dimensionless allocated-time multiplier.
        cutoff (float): Maximum science exposure per visit in days.
        objective (str, optional): E or P. Defaults to E.
        thresholds (numpy.ndarray or None, optional):
            Aligned first-detection thresholds in days for P. Defaults to
            None.

    Returns:
        tuple:
            Refined science allocation in days, chronological Visit records, and
            solver diagnostics.
    """
    t = np.asarray(initial, dtype=float).copy()
    visits = pack_window_order(t, order, windows, budget, overhead, multiplier)
    if visits is None:
        raise RuntimeError("Infeasible SLSQP seed.")
    if not visits:
        return t, visits, []
    ids = np.array([v.star for v in visits], dtype=int)
    k = ids.size
    lower, upper = [], []
    for v in visits:
        w = windows[v.star]
        j = np.flatnonzero((w[:, 0] <= v.start) & (v.end <= w[:, 1]))[0]
        lower.append(max(overhead, w[j, 0]))
        upper.append(min(budget, w[j, 1]))
    lower, upper = np.array(lower), np.array(upper)
    max_t = np.minimum(cutoff, (upper - lower) / multiplier)
    # x = science exposures followed by science start times (days).
    # Enforce end_i <= window_end_i and end_i + overhead <= start_(i+1).
    A = np.zeros((2 * k - 1, 2 * k))
    A[np.arange(k), np.arange(k)] = -multiplier
    A[np.arange(k), k + np.arange(k)] = -1
    b = np.r_[upper, np.full(k - 1, -overhead)]
    for j in range(k - 1):
        A[k + j, j] = -multiplier
        A[k + j, k + j] = -1
        A[k + j, k + j + 1] = 1
    # Keep the selected visits active during the continuous solve. Inactive
    # targets are handled by the discrete initialization, not by aHGS.
    minimum = np.minimum(t[ids], 1.0 / 86400.0)
    bounds = list(zip(minimum, max_t)) + list(zip(lower, upper))
    step = (curves[0].x[1] - curves[0].x[0]) / 86400.0
    derivatives = [curves[i].derivative() for i in ids]
    local_thresholds = None if thresholds is None else thresholds[ids]

    # For P the input curves must be expected-yield curves, not marginal P.
    def e_fun(x):
        q = x[:k] * 86400.0
        value = sum(float(curves[i](v)) for i, v in zip(ids, q))
        grad = np.array([float(d(v)) * 86400.0 for d, v in zip(derivatives, q)])
        return -value, np.r_[-grad, np.zeros(k)]

    def p_fun(x):
        value, grad, _ = smooth_joint_probability(x[:k], local_thresholds, step)
        return -value, np.r_[-grad, np.zeros(k)]

    records = []

    def solve(kind, current, witness, preserve_p=False):
        x0 = np.r_[current[ids], [v.start for v in witness]]
        constraints = [{"type": "ineq", "fun": lambda x: b + A @ x, "jac": lambda x: A}]
        if preserve_p:
            target = -p_fun(x0)[0]
            constraints.append(
                {
                    "type": "ineq",
                    "fun": lambda x: -p_fun(x)[0] - target + 1e-10,
                    "jac": lambda x: -p_fun(x)[1],
                }
            )
        result = minimize(
            p_fun if kind == "P" else e_fun,
            x0,
            jac=True,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 60, "ftol": 1e-3},
        )
        rec = {
            "objective": kind,
            "success": bool(result.success),
            "iterations": int(result.nit),
            "message": str(result.message),
            "accepted": False,
        }
        records.append(rec)
        if not result.success or not np.all(np.isfinite(result.x)):
            return current, witness
        candidate = current.copy()
        candidate[ids] = np.clip(result.x[:k], minimum, max_t)
        # Repack against the SAME assigned windows, enforcing exact physical
        # feasibility rather than accepting SLSQP's constraint tolerance.
        assigned = list(windows)
        for j, i in enumerate(ids):
            assigned[i] = np.array([[lower[j], upper[j]]])
        new = pack_window_order(candidate, ids, assigned, budget, overhead, multiplier)
        if new is None:
            # Convex backtracking toward feasible seed for numerical residuals.
            for alpha in (0.999999, 0.9999, 0.99, 0.9, 0.5):
                candidate[ids] = current[ids] + alpha * (
                    np.clip(result.x[:k], minimum, max_t) - current[ids]
                )
                new = pack_window_order(
                    candidate, ids, assigned, budget, overhead, multiplier
                )
                if new is not None:
                    break
        if new is None:
            return current, witness
        if exact_window_score(
            candidate, matrices, objective, thresholds
        ) < exact_window_score(current, matrices, objective, thresholds):
            return current, witness
        rec["accepted"] = True
        return candidate, new

    t, visits = solve(objective, t, visits)
    if objective == "P":
        # Secondary E only when no uncovered universe is reachable by extending
        # any active visit in its current schedule. Preserve exact P in guard.
        covered = np.any(thresholds <= t[:, None], axis=0)
        caps = ordered_window_caps(
            t, order, windows, budget, overhead, multiplier, cutoff
        )
        reachable = np.any(thresholds[ids][:, ~covered] <= caps[ids, None])
        if not reachable:
            t, visits = solve("E", t, visits, preserve_p=True)
    # Remove zero-yield reservations (not needed for the scientific objective).
    for i in ids:
        if not np.any(matrices[i] <= t[i]):
            t[i] = 0.0
    visits = pack_window_order(t, order, windows, budget, overhead, multiplier)
    if visits is None:
        raise RuntimeError("SLSQP output lacks a chronological witness.")
    return t, visits, records


def plan_windowed_slsqp(self, config, windows, n_bins):
    """Plan windowed SLSQP including the saturated-P secondary solve.

    Args:
        self (LIFESurveySimulation): Survey with initialized LIFE modules.
        config (dict): Mission planning inputs, with times in days.
        windows (list): Conservative visibility intervals by target, in days.
        n_bins (int): Number of completeness interpolation bins.

    Returns:
        numpy.ndarray: Science exposure by target in days.

    Notes:
        Updates only policy-specific diagnostics and planning state in config.
    """
    TL, comp, mode = self.TargetList, self.Completeness, config["mode"]
    budget, overhead = config["end"], config["overhead"]
    multiplier, objective = config["multiplier"], config["objective"]

    upper = min(config["cutoff"], (budget - overhead) / multiplier)
    allocation, visits = np.zeros(TL.nStars), ()
    if upper > 0:
        matrices = config["planning_matrices"]
        thresholds = config.get("coverage_thresholds")
        fits = [
            comp._fit_detection_curves(
                comp.get_ppop_detection_times(TL, i, mode), upper * 86400.0, n_bins
            )
            for i in range(TL.nStars)
        ]
        wc = (windows, matrices, budget, overhead, multiplier, config["cutoff"])

        def solve_windowed(kind):
            """Initialize and refine one objective under the same windows.

            Args:
                kind (str): Expected yield (E) or joint probability (P).

            Returns:
                tuple: Science allocation in days, chronological visits, and
                    refinement diagnostics.
            """
            local_thresholds = thresholds if kind == "P" else None
            seed = initialize_life_slsqp(
                self,
                budget * u.day,
                mode,
                n_bins=n_bins,
                objective=kind,
                thresholds=local_thresholds,
                window_config=wc,
            ).to_value(u.day)
            seed, order = repair_window_seed(
                seed,
                matrices,
                windows,
                budget,
                overhead,
                multiplier,
                config["cutoff"],
                kind,
                local_thresholds,
            )
            return refine_windowed_slsqp(
                seed,
                order,
                matrices,
                [f["expected_detections"][0] for f in fits],
                windows,
                budget,
                overhead,
                multiplier,
                config["cutoff"],
                kind,
                local_thresholds,
            )

        allocation, visits, records = solve_windowed(objective)
        config["windowed_slsqp_diagnostics"] = records

        if objective == "P":
            primary_score = exact_window_score(allocation, matrices, "P", thresholds)

            if primary_score[0] == 1.0:
                # The probability optimum is already attained.
                # Reopen the full target catalog using native E
                # initialization and refinement, not aHGS.
                primary_init = self._life_slsqp_initialization
                primary_bilp = self._life_bilp_diagnostics

                try:
                    candidate, candidate_visits, secondary_records = solve_windowed("E")
                    secondary_init = self._life_slsqp_initialization
                finally:
                    self._life_slsqp_initialization = primary_init
                    self._life_bilp_diagnostics = primary_bilp

                candidate_score = exact_window_score(
                    candidate, matrices, "P", thresholds
                )

                accepted = (
                    candidate_visits is not None
                    and accept_saturated_probability_secondary(
                        allocation, candidate, matrices, thresholds
                    )
                )

                config["windowed_slsqp_secondary"] = {
                    "primary_score": primary_score,
                    "candidate_score": candidate_score,
                    "accepted": accepted,
                    "initialization": secondary_init,
                    "refinement": secondary_records,
                }

                if accepted:
                    allocation = candidate
                    visits = candidate_visits
        if visits is None:
            raise RuntimeError("Windowed allocation has no schedule witness.")
    config["windowed_visits"] = visits
    return allocation


# ============================================================
# LinearJ
# ============================================================


# ------------------------------------------------------------
# Target selection
# ------------------------------------------------------------


def linearj_joint_probability_choice(candidates, masks, covered, first_visit, rng):
    """Select a LinearJ target using joint mission probability.

    Args:
        candidates (array-like): Feasible target indices.
        masks (array-like): Candidate-by-universe Boolean detection masks.
        covered (array-like): Boolean mask of universes already covered.
        first_visit (bool): Whether this is the first observation.
        rng (numpy.random.Generator): Seeded generator for tie breaking.

    Returns:
        int: Selected target index.
    """
    candidates = np.asarray(candidates, dtype=int)
    masks = np.asarray(masks, dtype=bool)
    covered = np.asarray(covered, dtype=bool)

    if (
        candidates.size == 0
        or covered.ndim != 1
        or covered.size == 0
        or masks.shape != (candidates.size, covered.size)
    ):
        raise ValueError("Invalid LinearJ probability inputs.")

    uncovered = masks & ~covered[None, :]
    gains = uncovered.sum(axis=1)

    if first_visit or candidates.size == 1:
        best = candidates[gains == gains.max()]
        return int(rng.choice(best))

    packed = [
        int.from_bytes(row.tobytes(), "little")
        for row in np.packbits(uncovered, axis=1)
    ]

    best_index = max(
        range(len(candidates)),
        key=lambda i: (
            max(
                (packed[i] | packed[j]).bit_count()
                for j in range(len(candidates))
                if i != j
            ),
            int(gains[i]),
        ),
    )

    return int(candidates[best_index])


def _linearj_reference_cost_choice(candidates, old, counts, reward, epoch, budget, rng):
    """Upstream detection-only cost, no occulter; fixed seeded first tie.

    No slew; omit common normalization of [1,1,1,1,2,1].
    E rewards must already be scaled to [0,1], like P completeness.
    Includes the previous star as the adjacency origin as upstream does.

    Args:
        candidates (array-like): Feasible target indices.
        old (int or None):
            Previous target index, or None before the first observation.
        counts (numpy.ndarray): Per-target visit counts.
        reward (numpy.ndarray):
            Per-target reward normalized to the interval zero to one.
        epoch (float): Current departure epoch in days.
        budget (float): Total mission budget in days.
        rng (numpy.random.Generator): Seeded generator for tie breaking.

    Returns:
        int: Selected target index.
    """
    candidates = np.asarray(candidates, dtype=int)
    if not candidates.size:
        raise ValueError("No feasible candidates.")
    nodes = candidates.copy()
    if old is None or len(candidates) == 1 and candidates[0] == old:
        best = candidates[reward[candidates] == reward[candidates].max()]
        return int(rng.choice(best))
    if old not in nodes:
        nodes = np.append(nodes, old)
    costs = (1 - reward[nodes]) - (counts[nodes] == 0) * (epoch / budget) ** 2
    costs = costs + (counts[nodes] == 0)  # not on revisit list yet
    A = np.broadcast_to(costs, (len(nodes), len(nodes))).copy()
    np.fill_diagonal(A, np.inf)
    origin = int(np.flatnonzero(nodes == old)[0])
    first = A[origin, :, None] + A
    # Only actual feasible candidates may be selected for the first step.
    first[~np.isin(nodes, candidates), :] = np.inf
    if not np.isfinite(first).any():
        return int(candidates[np.argmax(reward[candidates])])
    k, _ = np.unravel_index(np.argmin(first), first.shape)
    return int(nodes[k])


def allocate_linearj_flexible(
    reference,
    windows,
    matrices,
    budget,
    overhead,
    multiplier,
    cutoff,
    objective="E",
    seed=42,
):
    """Allocate independent LinearJ reference exposures.

    Retain the R037 flexible-window allocation principle.
    E uses expected planet counts. P uses joint mission-wide
    coverage of aligned planning universes. No revisits.

    Args:
        reference (array-like): Independent reference science exposures in days.
        windows (sequence): Per-target visibility intervals in days.
        matrices (sequence):
            Per-target universe-by-planet detection-time matrices in days.
        budget (float): Total mission budget in days.
        overhead (float): Overhead per observation in days.
        multiplier (float): Dimensionless allocated-time multiplier.
        cutoff (float): Maximum science exposure in days.
        objective (str, optional): E or P. Defaults to E.
        seed (int, optional): Random seed for initial tie breaking. Defaults to 42.

    Returns:
        tuple:
            Effective exposure-to-reference ratio, chronological Visit records,
            per-visit diagnostics, and per-target science allocation in days.
    """

    reference = np.asarray(reference, dtype=float)
    n = len(reference)

    if (
        n == 0
        or len(windows) != n
        or len(matrices) != n
        or objective not in ("E", "P")
        or budget <= 0
        or overhead < 0
        or multiplier < 1
        or cutoff <= 0
    ):
        raise ValueError("Invalid flexible LinearJ inputs.")

    ws = [np.asarray(w, dtype=float).reshape(-1, 2) for w in windows]

    n_universes = np.asarray(matrices[0]).shape[0]

    if n_universes == 0:
        raise ValueError("Empty planning population.")

    # Sorted thresholds for efficient expected-count evaluation.
    thresholds = []

    # Preserve universe identities for mission-wide probability.
    first_thresholds = []

    for matrix in matrices:
        m = np.asarray(matrix, dtype=float)

        if m.ndim != 2 or m.shape[0] != n_universes:
            raise ValueError("Planning universes are not aligned.")

        valid = np.isfinite(m) & (m > 0)

        thresholds.append(np.sort(m[valid]))

        first_thresholds.append(
            np.min(
                np.where(valid, m, np.inf),
                axis=1,
                initial=np.inf,
            )
        )

    covered = np.zeros(n_universes, dtype=bool)
    counts = np.zeros(n, dtype=int)
    allocation = np.zeros(n, dtype=float)

    rng = np.random.default_rng(seed)

    eligible = np.isfinite(reference) & (reference > 0) & (reference <= cutoff)

    now, old = 0.0, None
    results, records = [], []

    while np.any(eligible & (counts == 0)):

        pool = {}

        for i in np.flatnonzero(eligible & (counts == 0)):
            ref = float(reference[i])

            for lo, hi in ws[i]:
                start = max(now + overhead, float(lo))
                limit = min(float(hi), budget)

                if start + multiplier * ref <= limit:
                    pool[int(i)] = (start, limit)
                    break

        if not pool:
            break

        departure = min(start - overhead for start, _ in pool.values())

        pool_ids = np.array(list(pool), dtype=int)

        reference_charge = overhead * len(pool_ids) + multiplier * float(
            reference[pool_ids].sum()
        )

        share = max(
            0.0,
            (budget - departure - reference_charge) / (multiplier * len(pool_ids)),
        )

        actions = {}
        reward = np.zeros(n, dtype=float)

        for i, (start, limit) in pool.items():
            ref = float(reference[i])

            cap = min(cutoff, (limit - start) / multiplier)
            cap = max(ref, cap)

            t = min(ref + share, cap)
            end = start + multiplier * t

            if end > limit:
                t = max(ref, float(np.nextafter(t, 0.0)))
                end = start + multiplier * t

            if end > limit:
                t = ref
                end = start + multiplier * t

            assert t >= ref and t <= cutoff and end <= limit

            actions[i] = Visit(
                i,
                float(start - overhead),
                float(start),
                float(end),
                float(t),
            )

            reward[i] = np.searchsorted(thresholds[i], t, side="right") / n_universes

        denom = max(float(reward.max()), 1.0)

        candidates = np.array(
            [i for i, visit in actions.items() if visit.departure <= departure + 1e-10],
            dtype=int,
        )

        if objective == "P":

            masks = np.array(
                [first_thresholds[i] <= actions[i].exposure for i in candidates]
            )

            if np.any(masks & ~covered[None, :]):
                star = linearj_joint_probability_choice(
                    candidates,
                    masks,
                    covered,
                    old is None,
                    rng,
                )
            else:
                # Expected-yield fallback when no additional
                # probability gain is currently possible.
                star = _linearj_reference_cost_choice(
                    candidates,
                    old,
                    counts,
                    reward / denom,
                    departure,
                    budget,
                    rng,
                )

        else:
            star = _linearj_reference_cost_choice(
                candidates,
                old,
                counts,
                reward / denom,
                departure,
                budget,
                rng,
            )

        visit = actions[star]

        assert counts[star] == 0
        assert visit.departure >= now - 1e-8
        assert visit.end <= budget

        hit = first_thresholds[star] <= visit.exposure

        marginal_p = float(np.mean(hit & ~covered))

        covered |= hit

        counts[star] = 1
        allocation[star] = visit.exposure

        results.append(visit)

        records.append(
            {
                "star_index": star,
                "departure_day": visit.departure,
                "start_day": visit.start,
                "end_day": visit.end,
                "allocated_days": visit.exposure,
                "reference_days": float(reference[star]),
                "expected_yield": float(reward[star]),
                "marginal_probability": marginal_p,
                "mission_probability": float(np.mean(covered)),
            }
        )

        now, old = visit.end, star

    charged = sum(overhead + multiplier * v.exposure for v in results)

    assert len(results) == np.count_nonzero(counts)
    assert charged <= budget + 1e-8

    selected = np.flatnonzero(allocation)

    effective = (
        float(allocation[selected].sum() / reference[selected].sum())
        if selected.size
        else 1.0
    )

    return effective, tuple(results), records, allocation


# ------------------------------------------------------------
# Cumulative detection and revisit allocation
# ------------------------------------------------------------


def cumulative_detection(previous, information, snr):
    """Combine independent visit information and identify first detections.

    Args:
        previous (numpy.ndarray): Previously accumulated squared SNR per planet.
        information (numpy.ndarray): New independent squared SNR per planet.
        snr (float): Detection threshold.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray]: Cumulative squared SNR and first hits.
    """
    previous = np.asarray(previous, dtype=float)
    information = np.asarray(information, dtype=float)
    if (
        previous.shape != information.shape
        or not np.all(np.isfinite(previous))
        or not np.all(np.isfinite(information))
        or np.any(previous < 0)
        or np.any(information < 0)
        or not np.isfinite(snr)
        or snr <= 0
    ):
        raise ValueError("Invalid visit information.")
    total = previous + information
    threshold = snr**2
    return total, (previous < threshold) & (total >= threshold)


def allocate_linearj_revisits(
    reference,
    windows,
    matrices,
    budget,
    overhead,
    multiplier,
    cutoff,
    *,
    information,
    snr,
    max_visits,
    revisit_delay=0.0,
    objective="E",
    seed=42,
    native_check=None,
):
    """Allocate chronological LinearJ visits with dynamic marginal completeness.

    Args:
        reference (numpy.ndarray): Initial reference exposures, in days.
        windows (list): Native keepout windows, in days.
        matrices (list): Aligned planning-population threshold matrices.
        budget (float): Mission duration in days.
        overhead (float): Per-visit overhead in days.
        multiplier (float): Allocated-time multiplier.
        cutoff (float): Maximum science exposure per visit, in days.
        information (callable): Per-star, start, exposure squared-SNR matrix.
        snr (float): Detection threshold.
        max_visits (int): Maximum number of visits per star.
        revisit_delay (float or numpy.ndarray): Minimum delay after visit end in days.
        objective (str): E or P, using marginal unique detections.
        seed (int): Tie-breaking seed.
        native_check (callable or None): Native visibility predicate for a visit.

    Returns:
        tuple: Reference allocation ratio, chronological visits, diagnostics, and
        total exposure per star.

    Notes:
        Observations and rewards are planned exclusively from the independent
        population. Revisit information is not inferred from the held-out DRM.
        A zero immediate marginal gain may still build useful subthreshold SNR.
        Each visit pays its own overhead. Cutoff applies to each visit.
    """
    reference = np.asarray(reference, dtype=float)
    n = len(reference)
    if (
        not n
        or len(windows) != n
        or len(matrices) != n
        or objective not in ("E", "P")
        or not np.isfinite(budget)
        or budget <= 0
        or not np.isfinite(overhead)
        or overhead < 0
        or not np.isfinite(multiplier)
        or multiplier < 1
        or not np.isfinite(cutoff)
        or cutoff <= 0
        or not np.isfinite(snr)
        or snr <= 0
        or not isinstance(max_visits, (int, np.integer))
        or max_visits < 0
    ):
        raise ValueError("Invalid LinearJ revisit inputs.")
    n_universes = matrices[0].shape[0]
    if not n_universes or any(
        m.ndim != 2 or m.shape[0] != n_universes for m in matrices
    ):
        raise ValueError("Planning universes are not aligned.")
    delay = np.broadcast_to(np.asarray(revisit_delay, dtype=float), (n,))
    if np.any(~np.isfinite(delay)) or np.any(delay < 0):
        raise ValueError("Invalid revisit delay.")
    accumulated = [np.zeros_like(m, dtype=float) for m in matrices]
    covered = np.zeros(n_universes, dtype=bool)
    counts = np.zeros(n, dtype=int)
    allocation = np.zeros(n)
    available_after = np.zeros(n)
    rng = np.random.default_rng(seed)
    eligible = np.isfinite(reference) & (reference > 0) & (reference <= cutoff)
    now, old = 0.0, None
    visits, records = [], []
    mission_e = 0.0
    while np.any(eligible & (counts < max_visits)):
        pool = {}
        for i in np.flatnonzero(eligible & (counts < max_visits)):
            # Fully detected target rows cannot provide additional reward.
            if accumulated[i].size == 0:
                continue
            candidates_i = []
            for lo, hi in windows[i]:
                start = max(now + overhead, available_after[i] + overhead, lo)
                limit = min(hi, budget)
                capacity = (limit - start) / multiplier
                if capacity >= reference[i] or (counts[i] > 0 and capacity > 1e-10):
                    candidates_i.append((start, limit))
            if candidates_i:
                pool[int(i)] = candidates_i
        if not pool:
            break
        # Preserve the original equal-share principle for feasible targets.
        first_departure = min(options[0][0] - overhead for options in pool.values())
        charge = overhead * len(pool) + multiplier * reference[list(pool)].sum()
        share = max(0.0, (budget - first_departure - charge) / (multiplier * len(pool)))
        actions, additions, masks = {}, {}, {}
        reward, progress = np.zeros(n), np.zeros(n)
        for i, options in pool.items():
            for start, limit in options:
                exposure = min(
                    reference[i] + share, cutoff, (limit - start) / multiplier
                )
                end = start + multiplier * exposure
                if end > limit:
                    exposure = np.nextafter(exposure, 0.0)
                    end = start + multiplier * exposure
                if exposure <= 1e-10 or end > limit:
                    continue
                visit = Visit(i, start - overhead, start, end, exposure)
                if native_check is not None and not native_check(visit):
                    continue
                total, new = cumulative_detection(
                    accumulated[i], information(i, start, exposure), snr
                )
                # No reward, nor progress, for already-detected or missing planets.
                increment = np.minimum(total, snr**2) - np.minimum(
                    accumulated[i], snr**2
                )
                progress[i] = increment.sum() / (n_universes * snr**2)
                if progress[i] <= 0:
                    continue
                actions[i], additions[i], masks[i] = visit, total, new.any(axis=1)
                reward[i] = new.sum() / n_universes
                break
        if not actions:
            break
        departure = min(v.departure for v in actions.values())
        candidates = np.array(
            [i for i, v in actions.items() if v.departure <= departure + 1e-10]
        )
        if objective == "P" and any(np.any(masks[i] & ~covered) for i in candidates):
            star = linearj_joint_probability_choice(
                candidates,
                np.array([masks[i] for i in candidates]),
                covered,
                old is None,
                rng,
            )
        else:
            # Use E as the secondary objective for saturated P. When there
            # is no threshold crossing, use information progress to break ties.
            values = reward if np.any(reward[candidates] > 0) else progress
            star = _linearj_reference_cost_choice(
                candidates,
                old,
                counts,
                values / max(values.max(), 1.0),
                departure,
                budget,
                rng,
            )
        visit = actions[star]
        marginal_p = float(np.mean(masks[star] & ~covered))
        covered |= masks[star]
        accumulated[star] = additions[star]
        counts[star] += 1
        allocation[star] += visit.exposure
        available_after[star] = visit.end + delay[star]
        visits.append(visit)
        mission_e += float(reward[star])
        records.append(
            {
                "star_index": star,
                "departure_day": visit.departure,
                "start_day": visit.start,
                "end_day": visit.end,
                "allocated_days": visit.exposure,
                "visit_number": int(counts[star]),
                "mission_expected_yield": mission_e,
                "reference_days": float(reference[star]),
                "expected_yield": float(reward[star]),
                "marginal_probability": marginal_p,
                "mission_probability": float(covered.mean()),
            }
        )
        now, old = visit.end, star
        logging.getLogger(__name__).info(
            "LinearJ visit %d: star %d, mission day %.3f/%.3f, E=%.6f, P=%.6f",
            len(visits),
            star,
            now,
            budget,
            mission_e,
            covered.mean(),
        )
    charged = sum(overhead + multiplier * v.exposure for v in visits)
    if charged > budget + 1e-8:
        raise RuntimeError("LinearJ revisit allocation exceeded budget.")
    chosen = counts > 0
    ratio = allocation[chosen].sum() / reference[chosen].sum() if chosen.any() else 1.0
    return float(ratio), tuple(visits), records, allocation


def plan_linearj(self, config, reference, windows, random_seed):
    """Plan the LinearJ schedule with optional cumulative revisits.

    Args:
        self (LIFESurveySimulation): Survey with initialized LIFE modules.
        config (dict): Mission planning inputs, with times in days.
        reference (numpy.ndarray): Reference science exposures in days.
        windows (list): Conservative visibility intervals by target, in days.
        random_seed (int): Tie-breaking random seed.

    Returns:
        numpy.ndarray: Science exposure by target in days.

    Notes:
        Updates only policy-specific diagnostics and planning state in config.
    """
    TL, comp, mode = self.TargetList, self.Completeness, config["mode"]
    budget, overhead = config["end"], config["overhead"]
    multiplier, objective = config["multiplier"], config["objective"]

    if getattr(self, "life_linearj_revisits", True):
        delay = 0.0 if self.revisit_wait is None else self.revisit_wait.to_value(u.day)
        # Reuse invariant optical inputs across candidate evaluations,
        # and reuse exactly identical candidate exposures when possible.
        prepared = {}
        started = last_report = perf_counter()
        evaluations = 0

        @lru_cache(maxsize=256)
        def information(star, start, exposure):
            """Return one exact visit's integrated planning information.

            Args:
                star (int): Target index.
                start (float): Science start in days.
                exposure (float): Science exposure in days.

            Returns:
                numpy.ndarray: Aligned per-planet squared SNR.
            """
            nonlocal evaluations, last_report
            if star not in prepared:
                prepared[star] = BatchedPlanningStar(comp, TL, star, mode)
            result = self._life_planning_information(
                star, start, exposure, prepared=prepared[star]
            )
            evaluations += 1
            now = perf_counter()
            if now - last_report >= 15:
                logging.getLogger(__name__).info(
                    "LinearJ planning: %d candidate evaluations, %d stars, %.1fs",
                    evaluations,
                    len(prepared),
                    now - started,
                )
                last_report = now
            return result

        ratio, visits, records, allocation = allocate_linearj_revisits(
            reference,
            windows,
            config["planning_matrices"],
            budget,
            overhead,
            multiplier,
            config["cutoff"],
            objective=objective,
            seed=random_seed,
            information=information,
            snr=float(mode["SNR"]),
            max_visits=self.nVisitsMax,
            revisit_delay=delay,
            native_check=self._life_native_visit,
        )
        config["linearj_planning_diagnostics"] = dict(
            evaluations=evaluations,
            cache_hits=information.cache_info().hits,
            stars=len(prepared),
            seconds=perf_counter() - started,
        )
        information.cache_clear()
        prepared.clear()
        config["linearj_revisits"] = True
        config["visit_cursor"] = 0
        # The planning records carry the correct cumulative E/P rewards.
        # Single-exposure coverage masks must not overwrite them.
        config.pop("covered", None)
    else:
        ratio, visits, records, allocation = allocate_linearj_flexible(
            reference,
            windows,
            config["planning_matrices"],
            budget,
            overhead,
            multiplier,
            config["cutoff"],
            objective=objective,
            seed=random_seed,
        )

    config["windowed_visits"] = visits
    config["linearj_reference_times"] = reference
    config["linearj_reference_ratio"] = ratio
    config["linearj_diagnostics"] = records
    return allocation
