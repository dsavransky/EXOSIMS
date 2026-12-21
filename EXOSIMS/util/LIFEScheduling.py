"""LIFE-specific scheduling and allocation algorithms."""

from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
import inspect
import json
import logging
from pathlib import Path
from time import perf_counter, process_time

import astropy.units as u
from astropy.coordinates import BarycentricMeanEcliptic
import numpy as np
from ortools.linear_solver import pywraplp
from scipy.optimize import minimize, minimize_scalar

from EXOSIMS.util.eccanom import eccanom
from EXOSIMS.util.LIFEDetectionCache import (
    LIFETemporalDetectionCache,
    TemporalWindow,
    file_sha256,
)

# ============================================================
# Shared mission-wide detection objectives
# ============================================================


def mission_reward(counts, objective="E", covered=None):
    """Return exact mission reward or marginal reward.

    Counts contain the detectable planet counts per aligned
    planning universe. Covered identifies universes already
    covered by the current schedule.

    E counts additional planets on previously unvisited targets.
    P counts only newly covered universes.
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
    """Validate integration times and aligned universe thresholds."""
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

    Returns:
        probability: scalar smooth mission-wide probability.
        gradient: derivative with respect to each exposure.
        losses: probability reduction from removing each target.

    Prefix and suffix products avoid division by zero when
    individual detection indicators reach unity.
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


# ============================================================
# LIFEsimFT Greedy - E/P allocation
# ============================================================


def allocate_greedy(
    matrices,
    budget,
    objective="E",
    overhead=0.0,
    multiplier=1.0,
    cutoff=np.inf,
    star_ids=None,
):
    """Allocate observing time using the original LIFEsimFT Greedy rule.

    Adapted from lifesimft.optimization.greedy_optimize at 4c4e813c.

    Each matrix contains detection thresholds for aligned planning
    universes and one target. All time arguments must use the same
    unit; chronological EXOSIMS scheduling uses days.

    Overhead is charged once per selected target. Subsequent increases
    in exposure incur only the additional multiplied science time.

    Returns science integration times in target-list order.
    Visibility and chronological dispatch are handled separately.
    """
    if objective not in ("E", "P"):
        raise ValueError("Objective must be E or P.")

    if not np.isfinite(budget) or budget < 0:
        raise ValueError("Invalid Greedy budget.")

    if not np.isfinite(overhead) or overhead < 0:
        raise ValueError("Invalid Greedy overhead.")

    if not np.isfinite(multiplier) or multiplier < 1:
        raise ValueError("Invalid Greedy multiplier.")

    if np.isnan(cutoff) or cutoff <= 0:
        raise ValueError("Invalid Greedy exposure cutoff.")

    matrices = tuple(matrices)
    n = len(matrices)

    if not n:
        raise ValueError("At least one target is required.")

    if star_ids is None:
        star_ids = np.arange(n)

    star_ids = np.asarray(star_ids)

    if star_ids.shape != (n,) or np.unique(star_ids).size != n:
        raise ValueError("Invalid Greedy star identifiers.")

    order = np.argsort(star_ids)
    options = []
    n_universes = None

    for matrix in matrices:
        matrix = np.asarray(matrix, dtype=float)

        if matrix.ndim != 2 or matrix.shape[0] == 0:
            raise ValueError("Invalid Greedy detection-time matrix.")

        if np.any(np.isnan(matrix) | (matrix <= 0)):
            raise ValueError("Detection thresholds must be positive.")

        if n_universes is None:
            n_universes = matrix.shape[0]

        if matrix.shape[0] != n_universes:
            raise ValueError("Planning universes are not aligned.")

        finite = matrix[np.isfinite(matrix) & (matrix <= cutoff)]

        times, counts = np.unique(finite, return_counts=True)

        first = np.min(matrix, axis=1, initial=np.inf)

        options.append((times, np.cumsum(counts), first))

    allocation = np.zeros(n)
    covered = np.zeros(n_universes, dtype=bool)

    while True:
        used = multiplier * np.sum(allocation) + overhead * np.count_nonzero(allocation)

        remaining = budget - used

        best_key = None
        best_star = None
        best_time = None

        for i in order:
            times, cumulative, first = options[i]
            old = allocation[i]

            costs = multiplier * (times - old)

            if old == 0:
                costs = costs + overhead

            eligible = (times > old) & (costs <= remaining)

            if not np.any(eligible):
                continue

            previous = np.searchsorted(times, old, side="right")

            old_count = cumulative[previous - 1] if previous else 0

            candidate_times = times[eligible]
            cost = costs[eligible]

            e_gain = cumulative[eligible] - old_count

            if objective == "P":
                uncovered = np.sort(first[~covered])

                p_gain = np.searchsorted(
                    uncovered,
                    candidate_times,
                    side="right",
                )

                # Preserve the original E fallback when P cannot improve.
                priority = (p_gain > 0).astype(int)
                gain = np.where(p_gain > 0, p_gain, e_gain)

            else:
                priority = np.ones_like(e_gain)
                gain = e_gain

            rates = gain / cost

            # Original tie-breaking:
            # priority, efficiency, gain, smaller additional cost,
            # smaller star ID, then smaller exposure threshold.
            j = np.lexsort(
                (
                    candidate_times,
                    cost,
                    -gain,
                    -rates,
                    -priority,
                )
            )[0]

            key = (
                int(priority[j]),
                float(rates[j]),
                int(gain[j]),
                -float(cost[j]),
            )

            if gain[j] > 0 and (best_key is None or key > best_key):
                best_key = key
                best_star = i
                best_time = candidate_times[j]

        if best_star is None:
            break

        allocation[best_star] = best_time
        covered |= options[best_star][2] <= best_time

    used = multiplier * np.sum(allocation) + overhead * np.count_nonzero(allocation)

    if used > budget + 1e-9:
        raise RuntimeError("Greedy exceeded its observing budget.")

    return allocation


# ============================================================
# Visibility-aware aHGS - Chronological allocation
# ============================================================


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
    """Individual science exposure caps, including all future windows."""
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
    """Earliest feasible witness for a fixed order; None if infeasible."""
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
    """Maximum extension per active visit with every other exposure fixed."""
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


def accept_saturated_probability_secondary(primary, candidate, matrices, thresholds):
    """Accept a secondary E allocation only after exact P saturation."""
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

    def pack():
        """Earliest feasible schedule of the current fixed visit order."""
        result = []
        now = 0.0
        for i in order:
            w = windows[i]
            starts = np.maximum(now + overhead, w[:, 0])
            ends = starts + multiplier * allocation[i]
            valid = np.flatnonzero(ends <= np.minimum(w[:, 1], budget))
            if not valid.size:
                raise RuntimeError("Accepted increment has no schedule witness.")
            j = valid[0]
            result.append(
                Visit(i, starts[j] - overhead, starts[j], ends[j], allocation[i])
            )
            now = ends[j]
        return result

    while True:
        # Earliest completion of each prefix; latest departure of each suffix.
        prefix = np.r_[0.0, [v.end for v in visits]]
        suffix = np.empty(len(order) + 1)
        suffix[-1] = budget
        for pos in range(len(order) - 1, -1, -1):
            i = order[pos]
            w = windows[i]
            starts = np.minimum(w[:, 1], suffix[pos + 1]) - multiplier * allocation[i]
            valid = np.flatnonzero(starts >= np.maximum(w[:, 0], overhead))
            if not valid.size:
                raise RuntimeError("Invalid suffix of schedule witness.")
            suffix[pos] = starts[valid[-1]] - overhead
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
        visits = pack()
    return allocation, tuple(visits)


# ============================================================
# BILP - Initial allocation
# ============================================================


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


# ============================================================
# SLSQP - Continuous optimization
# ============================================================


def life_expected_yield_objective(self, t, sInds, mode):
    """Return the LIFE SLSQP objective and analytical Jacobian.

    Args:
        self (LIFESurveySimulation):
            Survey simulation providing the configured LIFE modules.
        t (numpy.ndarray):
            Science integration times in days, without units.
        sInds (numpy.ndarray):
            Target-star indices aligned with the integration times.
        mode (dict):
            LIFE reference detection observing mode.

    Returns:
        tuple:
            Negative expected detection count and its gradient
            with respect to integration times in days.

    Notes:
        Adapted from the EXOSIMS SLSQPScheduler
        objective and Jacobian. Both are evaluated together to
        avoid redundant completeness calculations.

        Continuous completeness must be configured before use.
        Zero-time targets are retained in the gradient.
    """
    TL = self.TargetList

    if mode is not TL.filter_mode:
        raise ValueError("SLSQP requires the LIFE reference observing mode.")

    t = np.asarray(t, dtype=float)
    sInds = np.asarray(sInds)

    if t.ndim != 1 or t.shape != sInds.shape:
        raise ValueError("Integration times must match the target indices.")

    statistics = self.Completeness.get_ppop_detection_statistics(
        t * u.day,
        TL,
        sInds,
        mode,
        continuous=True,
    )

    expected = np.asarray(
        statistics["expected_detections"],
        dtype=float,
    )

    derivative = np.asarray(
        statistics["d_expected_detections_dt"].to_value(1 / u.day),
        dtype=float,
    )

    if (
        expected.shape != t.shape
        or derivative.shape != t.shape
        or np.any(~np.isfinite(expected))
        or np.any(~np.isfinite(derivative))
    ):
        raise ValueError("Invalid continuous LIFE objective or gradient.")

    return -float(np.sum(expected)), -derivative


def life_fixed_epsilon_times(curves, epsilon):
    """Numerically invert a common reward gradient for LIFE PCHIP curves.

    Curves have seconds as the independent variable. Epsilon is reward/day.
    Where the inverse is multivalued, select the maximum of C(t)-epsilon*t
    among stationary points and knots; an interior maximum has C'(t)=epsilon.
    Ties choose the shortest time. This is the LIFE-specific replacement for
    the coronagraph analytic inversion, not an additional optimizer stage.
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


class _LIFEBILPDeadline(RuntimeError):
    """Overall initialization deadline reached."""


class _LIFEBILPNoIncumbent(RuntimeError):
    """CBC has not returned a feasible incumbent."""


class _LIFEPSeedSaturated(Exception):
    """Exact empirical probability has reached its upper bound."""


def initialize_life_slsqp(
    self, budget, mode, n_bins=400, objective="E", thresholds=None, window_config=None
):
    """Bound the seed search and preserve per-solve diagnostics, even on failure.

    The default total initialization budget is 300 seconds. An individual
    CBC solve receives at most the remaining budget. P=1 is an exact upper
    bound, so no additional seed search is required after it is attained.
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
    """
    if not isinstance(n_bins, (int, np.integer)) or n_bins < 2:
        raise ValueError("Invalid LIFE completeness resolution.")

    def seed(reference_times=None):
        kwargs = {} if reference_times is None else {"reference_times": reference_times}
        if window_config is None:
            return self.initialize_life_bilp(
                budget, mode, objective=objective, thresholds=thresholds, **kwargs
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


def optimize_life_expected_yield(
    self,
    budget,
    mode,
    n_bins=400,
    objective="E",
    thresholds=None,
):
    """Upstream-style all-target SLSQP with LIFE E or joint P.

    Preserve upstream active-time masking, overhead constraint, all-target
    bounds, and default SLSQP settings. LIFE uses charged integration time
    (timeMultiplier) and its instrument cutoff. Exact scoring guards against
    loss from empirical completeness smoothing. Fixed reference physics only.
    """
    if objective not in ("E", "P"):
        raise ValueError("Objective must be E or P.")
    if not isinstance(n_bins, (int, np.integer)) or n_bins < 2:
        raise ValueError("Invalid LIFE completeness resolution.")
    TL = self.TargetList
    comp = self.Completeness
    sInds = np.arange(TL.nStars)
    if objective == "P":
        if thresholds is None:
            thresholds = np.stack(
                [
                    np.min(
                        comp.get_ppop_detection_times(TL, i, mode).to_value(u.day),
                        axis=1,
                        initial=np.inf,
                    )
                    for i in sInds
                ]
            )
        _, thresholds = _joint_probability_inputs(np.zeros(TL.nStars), thresholds)
        initial = self.initialize_life_slsqp(
            budget, mode, n_bins=n_bins, objective="P", thresholds=thresholds
        )
    else:
        initial = self.initialize_life_slsqp(budget, mode, n_bins=n_bins)

    return refine_life_slsqp(
        self,
        budget,
        mode,
        initial,
        n_bins=n_bins,
        objective=objective,
        thresholds=thresholds,
    )


def refine_life_slsqp(
    self,
    budget,
    mode,
    initial,
    n_bins=400,
    objective="E",
    thresholds=None,
):
    """Refine a static all-target LIFE allocation using SLSQP.

    Optimize expected yield or joint detection probability using
    fixed-reference planning physics and exact allocation scoring.
    Reject allocations that violate the physical mission budget.
    """
    TL = self.TargetList
    comp = self.Completeness
    sInds = np.arange(TL.nStars)
    if objective not in ("E", "P"):
        raise ValueError("Objective must be E or P.")
    if objective == "P":
        _, thresholds = _joint_probability_inputs(np.zeros(TL.nStars), thresholds)
        thresholds = thresholds.copy()
    allocation = np.zeros(TL.nStars)
    total = float(budget.to_value(u.day))
    overhead = float(
        (self.Observatory.settlingTime + mode["syst"]["ohTime"]).to_value(u.day)
    )
    multiplier = float(mode["timeMultiplier"])
    upper = min(
        (total - overhead) / multiplier,
        float(self.OpticalSystem.intCutoff.to_value(u.day)) / multiplier,
    )
    # Upstream objective uses >=0.1 s; use the same boundary for charging
    # and final cleanup to avoid a zero-cost observation at exactly 0.1 s.
    active_min = (0.1 * u.s).to_value(u.day)
    full = initial.to_value(u.day).copy()
    if full.shape != (TL.nStars,) or np.any(~np.isfinite(full)) or np.any(full < 0):
        raise RuntimeError("Invalid initial LIFE allocation.")
    t0 = full[sInds].copy()
    if not np.any(t0 > 0):
        return allocation * u.day
    if upper <= 0:
        raise RuntimeError("Initial LIFE allocation is infeasible.")
    if np.any(t0 > upper + 1e-10):
        raise RuntimeError("Initial LIFE allocation is infeasible.")
    t0 = np.minimum(t0, upper)

    def cost(t):
        active = t >= active_min
        return float(
            multiplier * np.sum(t[active]) + overhead * np.count_nonzero(active)
        )

    # Apply upstream minimum exposure before exact seed comparison.
    t0[t0 < active_min] = 0.0
    seed_feasible = cost(t0) <= total + 1e-10
    if not seed_feasible:
        raise RuntimeError("Initial LIFE allocation exceeds budget.")

    def objective_function(t):
        active = t >= active_min
        gradient = np.zeros_like(t)
        if not np.any(active):
            return 0.0, gradient
        if objective == "E":
            value, grad = self.life_expected_yield_objective(
                t[active], sInds[active], mode
            )
            gradient[active] = grad
            return value, gradient
        value, grad, _ = smooth_joint_probability(
            t[active], thresholds[active], upper / n_bins
        )
        gradient[active] = -grad
        return -value, gradient

    constraints = {
        "type": "ineq",
        "fun": lambda t: total - cost(t),
        # Upstream uses a constant Jacobian despite the active-time step.
        "jac": lambda t: -np.full_like(t, multiplier),
    }
    previous_config = getattr(comp, "_continuous_completeness_config", None)
    try:
        if objective == "E":
            comp.configure_continuous_completeness(
                max_time=upper * u.day, n_bins=n_bins
            )
        result = minimize(
            objective_function,
            np.minimum(t0, upper),
            jac=True,
            method="SLSQP",
            bounds=[(0.0, upper)] * sInds.size,
            constraints=constraints,
            options={"maxiter": 60, "ftol": 1e-3},
        )
    finally:
        if objective == "E":
            if previous_config is None:
                comp.configure_continuous_completeness()
            else:
                seconds, previous_bins = previous_config
                comp.configure_continuous_completeness(
                    max_time=seconds * u.s, n_bins=previous_bins
                )

    if not result.success:
        raise RuntimeError(f"LIFE SLSQP optimization failed: {result.message}")
    optimized = np.asarray(result.x, dtype=float).copy()
    if (
        optimized.shape != t0.shape
        or np.any(~np.isfinite(optimized))
        or np.any(optimized < -1e-10)
        or np.any(optimized > upper + 1e-10)
    ):
        raise RuntimeError("LIFE SLSQP returned invalid integration times.")
    optimized = np.clip(optimized, 0.0, upper)
    optimized[optimized < active_min] = 0.0
    # Upstream ftol permits small constraint residuals. Enforce the hard
    # physical budget, rather than silently accepting a time overrun.
    excess = cost(optimized) - total
    if excess > 1e-3 + 1e-10:
        raise RuntimeError("LIFE SLSQP exceeded budget beyond solver tolerance.")
    if excess > 0:
        available = total - overhead * np.count_nonzero(optimized)
        if available < 0:
            raise RuntimeError("LIFE SLSQP overhead exceeds budget.")
        optimized *= available / (multiplier * optimized.sum())
        optimized[optimized < active_min] = 0.0
    if cost(optimized) > total + 1e-9:
        raise RuntimeError("LIFE SLSQP budget repair failed.")

    def exact(t):
        if objective == "P":
            return exact_joint_probability(t, thresholds)
        return float(
            np.sum(
                comp.get_ppop_detection_statistics(
                    t * u.day, TL, sInds, mode, continuous=False
                )["expected_detections"]
            )
        )

    initial_score = exact(t0)
    final_score = exact(optimized)
    fallback = seed_feasible and final_score < initial_score
    self._life_slsqp_optimization = {
        "solver_success": bool(result.success),
        "solver_iterations": int(result.nit),
        "solver_message": str(result.message),
        "initial_reward": initial_score,
        "optimized_reward": final_score,
        "returned_seed": bool(fallback),
        "n_variables": int(sInds.size),
        "budget_repair_days": max(0.0, excess),
    }
    allocation[sInds] = t0 if fallback else optimized
    return allocation * u.day


# ============================================================
# AYO - Sacrifice and redistribution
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


# ============================================================
# Greedy - Reference policy
# ============================================================


def linearj_joint_probability_choice(candidates, masks, covered, first_visit, rng):
    """Select a LinearJ target using joint mission probability."""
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


def planning_orbital_positions(system, epoch):
    """Propagate independent P-Pop catalog orbits to a planning epoch.

    Args:
        system (dict): One catalog planetary system in stable row order.
        epoch (float): Days since the initial catalog snapshot.

    Returns:
        astropy.units.Quantity: Projected planet positions in radians.

    Notes:
        Uses the catalog Keplerian periods, not the realized mission planets.
        The initial rounded radius is retained at epoch zero.
    """
    if epoch == 0:
        return system["planet_sky_positions"]
    e = system["e"]
    nu = system["nu"].to_value(u.rad)
    E0 = 2 * np.arctan2(
        np.sqrt(1 - e) * np.sin(nu / 2),
        np.sqrt(1 + e) * np.cos(nu / 2),
    )
    M = E0 - e * np.sin(E0) + 2 * np.pi * epoch / system["Porb"].to_value(u.day)
    E = eccanom(np.mod(M, 2 * np.pi), e)
    nu = 2 * np.arctan2(
        np.sqrt(1 + e) * np.sin(E / 2),
        np.sqrt(1 - e) * np.cos(E / 2),
    )
    r = system["a"].to_value(u.AU) * (1 - e * np.cos(E))
    arg = system["w"].to_value(u.rad) + nu
    node = system["O"].to_value(u.rad)
    ci = np.cos(system["I"].to_value(u.rad))
    x = r * (np.cos(node) * np.cos(arg) - np.sin(node) * np.sin(arg) * ci)
    y = r * (np.sin(node) * np.cos(arg) + np.cos(node) * np.sin(arg) * ci)
    distance = system["star_distance"].to_value(u.pc)
    return (np.column_stack((x / distance, y / distance)) * u.arcsec).to(u.rad)


def planning_information_rate(comp, TL, sInd, mode, coordinates, epoch=None):
    """Calculate per-planet squared-SNR rates over aligned planning universes.

    Args:
        comp (LIFECompleteness): Independent planning completeness module.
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
    pop = comp.PlanetPopulation
    os = TL.OpticalSystem
    systems = pop.get_ppop_systems(pop.get_ppop_star_id(TL.Name[sInd]))
    wavelengths, widths = os.get_spectral_bins_from_mode(mode)
    context = dict(TL.life_reference_context(TL, sInd, None, None, mode, None))
    for key in ("temperature", "position_angle", "nEZ"):
        context.pop(key)
    context["local_zodi_longitude"], context["local_zodi_latitude"] = coordinates
    stellar_spectrum = TL.blackbody_photon_flux_density(
        wavelengths, TL.Teff[sInd], TL.radius[sInd], TL.dist[sInd]
    )[0]
    inputs = dict(
        TL=TL,
        sInd=int(sInd),
        wavelengths=wavelengths,
        bin_widths=widths,
        stellar_angular_radius=TL.diameter[sInd] / 2,
        stellar_spectral_flux=stellar_spectrum,
        mode=mode,
        **context,
    )
    universes = []
    for system in systems:
        if not np.allclose(
            system["star_distance"].to_value(u.pc),
            TL.dist[sInd].to_value(u.pc),
            rtol=1e-4,
            atol=1e-4,
        ):
            raise ValueError("P-Pop and TargetList stellar distances disagree.")
        spectra = comp.PlanetPhysicalModel.get_thermal_spectrum(
            wavelengths=wavelengths,
            temperatures=system["Tp"],
            radii=system["Rp"],
            distances=system["star_distance"],
        )
        positions = system["planet_sky_positions"]
        if epoch is not None and len(system["Rp"]):
            positions = planning_orbital_positions(system, epoch)
        universe = dict(planet_sky_positions=positions, planet_spectral_fluxes=spectra)
        dust = np.asarray(system["nEZ"], dtype=float)
        if dust.size:
            if (
                np.any(~np.isfinite(dust))
                or np.any(dust < 0)
                or not np.all(dust == dust[0])
            ):
                raise ValueError("P-Pop requires one unambiguous system-level nEZ.")
            universe["nEZ"] = float(dust[0])
        universes.append(universe)
    times = comp.detection_times_from_evaluator(
        os.get_life_reference_detection_metrics, inputs, universes, 1 * u.s
    ).to_value(u.day)
    return np.divide(
        float(mode["SNR"]) ** 2,
        times,
        out=np.zeros_like(times),
        where=np.isfinite(times) & (times > 0),
    )


class BatchedPlanningStar:
    """Evaluate one star's independent planning planets in bounded batches.

    Args:
        comp (LIFECompleteness): Planning population and physical model.
        TL (TargetList): Target catalog.
        star (int): Target index.
        mode (dict): Detection mode.

    Attributes:
        shape (tuple): Universe-by-planet matrix dimensions.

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
        self._rotation_fractions = context["rotation_fractions"]
        if self._rotation_fractions is None:
            self._rotation_fractions = np.full(len(positions), 1.0 / len(positions))
        else:
            self._rotation_fractions = np.asarray(self._rotation_fractions, dtype=float)
            if (
                self._rotation_fractions.shape != (len(positions),)
                or not np.all(np.isfinite(self._rotation_fractions))
                or np.any(self._rotation_fractions < 0)
                or not np.isclose(self._rotation_fractions.sum(), 1, rtol=0, atol=1e-12)
            ):
                raise ValueError("Invalid rotation fractions.")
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
        self._incident = (
            flux
            * widths
            * os.total_collecting_area
            * mode["attenuation"]
            * mode["inst"]["QE"](wl)
        ).to_value(1 / u.s)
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
            ecliptic = TL.coords[star].transform_to(BarycentricMeanEcliptic())
            self._absolute_coordinates = (ecliptic.lon, ecliptic.lat)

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
                if (
                    np.any(~np.isfinite(variance) | (variance < 0))
                    or np.any(~np.isfinite(squared))
                    or np.any((variance[:, :, None, :] == 0) & (squared > 0))
                ):
                    raise ValueError("Invalid planning signal or noise.")
                # SNR squared = time * sum_r,lambda(f_r * signal^2 / variance).
                np.divide(
                    squared,
                    variance[:, :, None, :],
                    out=squared,
                    where=variance[:, :, None, :] > 0,
                )
                result[ids, :count] = (
                    squared * self._rotation_fractions[:, None, None, None]
                ).sum(axis=(0, 3)) * 86400.0
        return result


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
        """Return interpolated rate windows, evaluating them on first use."""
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


def _linearj_reference_cost_choice(candidates, old, counts, reward, epoch, budget, rng):
    """Upstream detection-only cost, no occulter; fixed seeded first tie.

    No slew; omit common normalization of [1,1,1,1,2,1].
    E rewards must already be scaled to [0,1], like P completeness.
    Includes the previous star as the adjacency origin as upstream does.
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


# ============================================================
# Chronological scheduling and target dispatch
# ============================================================


def configure_life_chronological_policy(
    self,
    policy="mgg",
    ayo_candidate_limit=8,
    random_seed=42,
    n_bins=400,
    objective="E",
    recover_unused_time=False,
):
    """Configure MGG-W, AYO, SLSQP-W or LinearJ for objective E or P."""
    if policy not in (
        "mgg",
        "ayo",
        "slsqp",
        "linearj",
    ):
        raise ValueError("Unknown LIFE scheduling policy.")

    if objective not in ("E", "P"):
        raise ValueError("Objective must be E or P.")

    if self.TimeKeeping.currentTimeNorm != 0 * u.day:
        raise ValueError("Configure the policy at mission start.")

    if np.any(self.starVisits):
        raise ValueError("Configure the policy before observations.")

    self._initialize_life_planning(
        ayo_candidate_limit=ayo_candidate_limit,
    )

    config = self._life_scheduling_config
    config["policy"] = policy
    config["objective"] = objective

    if objective == "P":
        thresholds = np.stack(
            [
                np.min(matrix, axis=1, initial=np.inf)
                for matrix in config["planning_matrices"]
            ]
        )

        config["coverage_thresholds"] = thresholds
        config["covered"] = np.zeros(thresholds.shape[1], dtype=bool)

    if not isinstance(recover_unused_time, (bool, np.bool_)):
        raise ValueError("Recovery configuration must be boolean.")

    if recover_unused_time:
        if policy != "ayo":
            raise ValueError("Recovery is supported only for AYO.")

        config["recovery_options"] = config["options"].copy()
        config["recovery_visits"] = []

        if objective == "P":
            thresholds = np.stack(
                [
                    np.min(matrix, axis=1, initial=np.inf)
                    for matrix in config["planning_matrices"]
                ]
            )

            config["coverage_thresholds"] = thresholds
            config["recovery_covered"] = np.zeros(thresholds.shape[1], dtype=bool)

    TL = self.TargetList
    comp = self.Completeness
    mode = config["mode"]

    budget = config["end"]
    overhead = config["overhead"]
    multiplier = config["multiplier"]

    if policy == "linearj":
        sInds = np.arange(TL.nStars)

        reference = (
            self.calc_targ_intTime(
                sInds,
                self.TimeKeeping.currentTimeAbs + np.full(TL.nStars, overhead) * u.day,
                mode,
            )
            .to_value(u.day)
            .copy()
        )

        reference[~np.isin(sInds, self.intTimeFilterInds)] = np.nan

        windows = windows_from_keepout(
            config["grid"],
            self.koMaps[mode["syst"]["name"]],
        )

        if getattr(self, "life_linearj_revisits", True):
            delay = (
                0.0 if self.revisit_wait is None else self.revisit_wait.to_value(u.day)
            )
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

    elif policy == "mgg":
        windows = windows_from_keepout(
            config["grid"],
            self.koMaps[mode["syst"]["name"]],
        )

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
                    intersect_windows(w, star.windows)
                    for w, star in zip(windows, stars)
                ]
                config["temporal_cache_hash"] = fingerprint
            else:
                stars = tuple(
                    LiveTemporalStar(self, i, w, m)
                    for i, (w, m) in enumerate(
                        zip(windows, config["planning_matrices"])
                    )
                )
                common = windows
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

    elif policy == "slsqp":
        windows = windows_from_keepout(
            config["grid"], self.koMaps[mode["syst"]["name"]]
        )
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
                primary_score = exact_window_score(
                    allocation, matrices, "P", thresholds
                )

                if primary_score[0] == 1.0:
                    # The probability optimum is already attained.
                    # Reopen the full target catalog using native E
                    # initialization and refinement, not aHGS.
                    primary_init = self._life_slsqp_initialization
                    primary_bilp = self._life_bilp_diagnostics

                    try:
                        candidate, candidate_visits, secondary_records = solve_windowed(
                            "E"
                        )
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

    elif budget <= overhead:
        allocation = np.zeros(TL.nStars)

    else:
        upper = min(
            config["cutoff"],
            (budget - overhead) / multiplier,
        )

        curves = []

        for sInd in range(TL.nStars):
            matrix = comp.get_ppop_detection_times(
                TL,
                sInd,
                mode,
            )

            fitted = comp._fit_detection_curves(
                matrix,
                upper * 86400.0,
                n_bins,
            )

            curve_name = (
                "expected_detections"
                if objective == "E"
                else "probability_at_least_one"
            )

            curves.append(fitted[curve_name][0])

        thresholds = None

        if objective == "P":
            thresholds = np.stack(
                [
                    np.min(matrix, axis=1, initial=np.inf)
                    for matrix in config["planning_matrices"]
                ]
            )

        allocation = allocate_ayo(
            curves,
            config["options"],
            budget,
            overhead,
            multiplier,
            objective=objective,
            thresholds=thresholds,
        )

    if (
        allocation.shape != (TL.nStars,)
        or np.any(~np.isfinite(allocation))
        or np.any(allocation < 0)
        or (
            not config.get("linearj_revisits")
            and np.any(allocation > config["cutoff"] + 1e-9)
        )
    ):
        raise RuntimeError("Invalid LIFE allocation.")

    if config.get("linearj_revisits"):
        charged = sum(overhead + multiplier * v.exposure for v in visits)
    else:
        charged = multiplier * np.sum(allocation) + overhead * np.count_nonzero(
            allocation
        )

    if charged > budget + 1e-9:
        raise RuntimeError("LIFE allocation exceeded the budget.")

    config["planned_allocation"] = allocation.copy()

    if config.get("linearj_revisits"):
        yields = np.zeros(TL.nStars)
        for record in records:
            yields[record["star_index"]] += record["expected_yield"]
        statistics = {"expected_detections": yields}
    else:
        statistics = comp.get_ppop_detection_statistics(
            allocation * u.day,
            TL,
            np.arange(TL.nStars),
            mode,
        )

    options = []

    for exposure, reward in zip(
        allocation,
        statistics["expected_detections"],
    ):
        if exposure > 0 and reward > 0:
            rate = reward / (overhead + multiplier * exposure)

            options.append(
                (
                    np.array([exposure]),
                    np.array([reward]),
                    np.array([rate]),
                )
            )

        else:
            options.append(
                (
                    np.empty(0),
                    np.empty(0),
                    np.empty(0),
                )
            )

    config["options"] = options


def recovery_future_actions(self, now, visited, *, objective=None):
    """Find productive observations outside the initial allocation."""
    config = self._life_scheduling_config

    options = config.get("recovery_options")

    if options is None:
        return None, []

    if not any(
        i not in visited and option[0].size > 0 for i, option in enumerate(options)
    ):
        return None, []

    grid = config["grid"]

    epochs = np.concatenate(
        (
            [now],
            grid[(grid > now + 1e-9) & (grid < config["end"])],
        )
    )

    covered = config.get("recovery_covered")

    if objective != "E" and covered is not None and not np.all(covered):
        for epoch in epochs:
            actions = self._life_candidate_actions(
                float(epoch),
                visited,
                covered=covered,
                options=options,
            )

            if actions:
                return float(epoch), actions

    if objective == "P":
        return None, []

    for epoch in epochs:
        actions = self._life_candidate_actions(
            float(epoch),
            visited,
            expected_yield=True,
            options=options,
        )

        if actions:
            return float(epoch), actions

    return None, []


def static_probability_actions(self, now, visited):
    """Search allocated and recovery exposures in objective order."""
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
    """Return the next reserved visit, respecting repeated visit order."""
    if "visit_cursor" in config:
        cursor = config["visit_cursor"]
        visits = config["windowed_visits"]
        return visits[cursor] if cursor < len(visits) else None
    return next(
        (visit for visit in config["windowed_visits"] if visit.star not in visited),
        None,
    )


def _select_life_action(self, now, visited):
    """Select the next feasible scheduled observation."""
    config = self._life_scheduling_config
    config["recovery_active"] = False

    if config["policy"] in WINDOWED_POLICIES:
        visit = next_windowed_visit(config, visited)

        if visit is None:
            return None

        if now < visit.departure - 1e-10:
            return None

        if now > visit.departure + 1e-9:
            raise RuntimeError("Visibility-aware scheduler missed a reserved visit.")

        if config.get("linearj_revisits"):
            record = config["linearj_diagnostics"][config["visit_cursor"]]
            reward = record["expected_yield"]
            if config["objective"] == "P" and record["marginal_probability"] > 0:
                reward = record["marginal_probability"]
        else:
            if "temporal_counts" in config:
                counts = config["temporal_counts"][visit.star]
            else:
                matrix = config["planning_matrices"][visit.star]
                counts = np.count_nonzero(matrix <= visit.exposure, axis=1)
            reward = mission_reward(counts)
            if config["objective"] == "P":
                marginal = mission_reward(counts, "P", config["covered"])
                if marginal > 0:
                    reward = marginal

        return (
            visit.star,
            visit.exposure,
            config["overhead"] + config["multiplier"] * visit.exposure,
            reward,
        )

    if config["policy"] != "ayo":
        raise ValueError("Invalid LIFE scheduling policy.")

    if config["objective"] == "P":
        epoch, actions, recovered = static_probability_actions(self, now, visited)

        if not actions or epoch > now + 1e-9:
            return None

        config["recovery_active"] = recovered
        return actions[0]

    actions = self._life_candidate_actions(now, visited)

    if not actions:
        if "recovery_options" in config:
            _, planned = self._life_future_actions(now, visited)

            if not planned:
                epoch, recovered = recovery_future_actions(self, now, visited)

                if recovered and epoch <= now + 1e-9:
                    config["recovery_active"] = True
                    return recovered[0]

        return None

    epoch, actions = self._life_future_actions(now, visited)

    return min(
        actions[: config["ayo_candidate_limit"]],
        key=lambda a: (
            -a[3] / (epoch + a[2] - now),
            -a[3],
            a[0],
            a[1],
        ),
    )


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


_RUNTIME_KEYS = {
    "verbose",
    "logfile",
    "loglevel",
    "nopar",
    "checkInputs",
    "logger",
    "seed",
    "ppop_universe_id",
    "LIFE_local_zodi_planning",
    "life_temporal_cache_dir",
    "life_temporal_cache_config_hash",
    "life_mgg_top3",
    "life_linearj_revisits",
    "cachedir",
    "life_detection_cache_dir",
}


def _validate_specs(original, current, inputs=None):
    """Require archived input specs, apart from explicit run-only keys.

    Duration and target-subset changes require separate geometry checks.
    File-backed settings may move only when their content hashes agree.

    Args:
        original (dict): Archived mission inputs.
        current (dict): Live mission inputs.
        inputs (dict or None): Archived input file checksums.
    """
    from EXOSIMS.Prototypes.SurveySimulation import SurveySimulation

    # The LIFE constructor explicitly forwards inherited defaults. Compare
    # them by their effective values, not by whether JSON supplied each key.
    defaults = {
        k: p.default
        for k, p in inspect.signature(SurveySimulation.__init__).parameters.items()
        if k not in ("self", "scriptfile") and p.default is not inspect.Parameter.empty
    }

    def relevant(specs):
        result = {k: v for k, v in specs.items() if k not in _RUNTIME_KEYS}
        for key, value in defaults.items():
            if key not in _RUNTIME_KEYS:
                result.setdefault(key, value)
        if "completeness_specs" in result:
            result["completeness_specs"] = {
                k: v
                for k, v in result["completeness_specs"].items()
                if k not in ("cachedir", "verbose")
            }
        if current.get("nopar") and "modules" in result:
            # MissionSim may replace only the nonphysical ensemble driver.
            result["modules"] = dict(result["modules"])
            result["modules"].pop("SurveyEnsemble", None)
        return result

    original, current = deepcopy(original), deepcopy(current)
    for key, entry in (inputs or {}).items():
        if not key.startswith("specs."):
            continue
        parts = key.split(".")[1:]

        def location(specs):
            parent = specs
            for part in parts[:-1]:
                parent = parent[int(part) if isinstance(parent, list) else part]
            leaf = int(parts[-1]) if isinstance(parent, list) else parts[-1]
            return parent, leaf

        try:
            old, old_key = location(original)
            live, live_key = location(current)
            path = Path(live[live_key]).expanduser()
            digest = entry["sha256"]
            if not path.is_file() or file_sha256(path) != digest:
                raise ValueError(f"Temporal input content differs: {key}.")
        except (KeyError, IndexError, TypeError, OSError) as exc:
            raise ValueError(f"Temporal input unavailable: {key}.") from exc
        old[old_key] = live[live_key] = digest

    if relevant(original) != relevant(current):
        a, b = relevant(original), relevant(current)
        changed = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        raise ValueError("Temporal cache mission specs differ: " + ", ".join(changed))


def _load_temporal_planning(
    ss, current_specs, directory, *, expected_config_hash, progress=None
):
    """Bind a verified temporal cache to a survey's planning inputs.

    Args:
        ss (LIFESurveySimulation): Initialized survey.
        current_specs (dict): Current input configuration.
        directory (str or pathlib.Path): Cache root.
        expected_config_hash (str): Expected archive fingerprint.
        progress (callable or None): Optional progress callback.

    Returns:
        tuple: Ordered temporal stars, verified cache fingerprint and callback.
    """
    tl = ss.TargetList
    cache = LIFETemporalDetectionCache(
        directory,
        expected_config_hash=expected_config_hash,
        max_loaded_stars=max(1, int(tl.nStars)),
    )
    cache.validate_physics()
    cache.geometry_support(tl.Name, ss.TimeKeeping.missionLife.to_value(u.day))
    original = json.loads((cache.directory / "input_specs.json").read_text())
    current_specs = dict(current_specs)
    # The full catalog and geometry identities are verified independently.
    # Only the mission horizon and explicit target selection may differ.
    for key in ("missionLife", "cherryPickStars"):
        current_specs.pop(key, None)
        original.pop(key, None)
    _validate_specs(original, current_specs, cache.provenance["inputs"])

    import astropy
    import scipy
    import sys

    versions = cache.provenance["versions"]
    if (
        sys.version.split()[0] != versions["python"].split()[0]
        or np.__version__ != versions["numpy"]
        or astropy.__version__ != versions["astropy"]
        or scipy.__version__ != versions["scipy"]
    ):
        raise ValueError("Temporal cache dependency versions differ.")
    pop = ss.Completeness.PlanetPopulation
    catalog = getattr(tl, "StarCatalog", None)
    catalog_hash = getattr(catalog, "_outspec", {}).get("catalog_sha256")
    if catalog_hash is None:
        catalog_hash = file_sha256(current_specs["catalogpath"])
    if (
        pop.ppop_sha256 != cache.population_sha256
        or pop.ppop_total_universes != cache.n_universes
        or catalog_hash != cache.catalog_sha256
        or tl.filter_mode.get("LIFE_local_zodi_model")
        != cache.provenance["local_zodi_model"]
    ):
        raise ValueError(
            "Live population, catalog or zodiacal model differs from cache."
        )
    ids = [pop.get_ppop_star_id(name) for name in tl.Name]
    if len(set(ids)) != len(ids) or not set(ids) <= set(cache.star_ids):
        raise ValueError(
            "Live target identity missing or duplicated in temporal cache."
        )
    stars = tuple(cache.load(sid, name=str(name)) for sid, name in zip(ids, tl.Name))
    return stars, cache.config_hash, progress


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
