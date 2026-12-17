"""LIFE-specific scheduling and allocation algorithms."""

from dataclasses import dataclass
from time import perf_counter, process_time

import astropy.units as u
import numpy as np
from ortools.linear_solver import pywraplp
from scipy.optimize import minimize, minimize_scalar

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
    "linearj_native",
    "linearj_scaled",
    "linearj_native_revisit",
    "linearj_scaled_revisit",
    "linearj_exosims",
    "lifesimft_greedy_window",
    "ayo_window",
    "slsqp_window",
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
    candidate_indices=None,
    covered=None,
):
    """Run the upstream-style continuous solve with a supplied warm start.

    Initial optimization includes every target. Dynamic optimization includes
    only the unvisited initially eligible targets visible at the exposure start.
    No BILP is rerun here. Planning curves retain fixed reference backgrounds.
    LIFE charges remaining mission time, including its integration multiplier;
    unlike upstream's dynamic full-mission constraint, this prevents overruns.
    A dynamic warm start may be infeasible after waiting; pass it (clipped to
    bounds) to SLSQP as upstream does. Never return an infeasible fallback.
    Covered planning universes contribute zero marginal P, with the original
    universe denominator retained. This is a P-specific extension.
    """
    TL = self.TargetList
    comp = self.Completeness
    dynamic = candidate_indices is not None
    sInds = (
        np.arange(TL.nStars)
        if not dynamic
        else np.asarray(candidate_indices, dtype=int)
    )
    if (
        sInds.ndim != 1
        or np.any(sInds < 0)
        or np.any(sInds >= TL.nStars)
        or np.unique(sInds).size != sInds.size
    ):
        raise ValueError("Invalid LIFE SLSQP candidate indices.")
    if objective not in ("E", "P"):
        raise ValueError("Objective must be E or P.")
    if objective == "P":
        _, thresholds = _joint_probability_inputs(np.zeros(TL.nStars), thresholds)
        thresholds = thresholds[sInds].copy()
        if covered is not None:
            mask = np.asarray(covered, dtype=bool)
            if mask.shape != (thresholds.shape[1],):
                raise ValueError("Invalid covered planning universe mask.")
            thresholds[:, mask] = np.inf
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
        if dynamic:
            return allocation * u.day
        raise RuntimeError("Initial LIFE allocation is infeasible.")
    if not dynamic and np.any(t0 > upper + 1e-10):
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
    if not dynamic and not seed_feasible:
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
        "warm_start_feasible": bool(seed_feasible),
        "dynamic": bool(dynamic),
    }
    allocation[sInds] = t0 if fallback else optimized
    return allocation * u.day


# ============================================================
# AYO - Sacrifice and redistribution
# ============================================================


def refine_probability_allocation(self, budget, mode, initial, thresholds, n_bins=400):
    """Improve expected yield while preserving probability coverage."""
    TL = self.TargetList
    comp = self.Completeness

    initial_days, thresholds = _joint_probability_inputs(
        initial.to_value(u.day), thresholds
    )

    indices = np.flatnonzero(initial_days > 0)

    diagnostics = {
        "solver_attempted": False,
        "solver_success": None,
        "solver_iterations": 0,
        "solver_message": None,
        "accepted": False,
        "reason": None,
        "n_variables": int(indices.size),
    }

    self._life_slsqp_secondary_optimization = diagnostics

    def retain_initial(reason):
        diagnostics["reason"] = reason
        return initial.copy()

    if indices.size == 0:
        return retain_initial("no_active_targets")

    total = float(budget.to_value(u.day))

    overhead = float(
        (self.Observatory.settlingTime + mode["syst"]["ohTime"]).to_value(u.day)
    )

    multiplier = float(mode["timeMultiplier"])

    available = (total - overhead * indices.size) / multiplier

    upper = min(
        available,
        self.OpticalSystem.intCutoff.to_value(u.day) / multiplier,
    )

    t0 = initial_days[indices].copy()

    if t0.sum() > available + 1e-9:
        raise RuntimeError("Probability allocation exceeds budget.")

    active_thresholds = thresholds[indices]

    detected = active_thresholds <= t0[:, None]

    minimum_times = np.max(
        np.where(detected, active_thresholds, 0.0),
        axis=1,
        initial=0.0,
    )

    minimum = (0.1 * u.s).to_value(u.day)

    lower = np.maximum(
        minimum_times,
        np.minimum(t0, minimum),
    )

    if available - lower.sum() <= 1e-10:
        return retain_initial("no_redistributable_time")

    previous_config = getattr(comp, "_continuous_completeness_config", None)

    try:
        comp.configure_continuous_completeness(
            max_time=upper * u.day,
            n_bins=n_bins,
        )

        result = minimize(
            lambda t: self.life_expected_yield_objective(t, indices, mode),
            t0,
            jac=True,
            method="SLSQP",
            bounds=[(float(lo), upper) for lo in lower],
            constraints={
                "type": "ineq",
                "fun": lambda t: available - t.sum(),
                "jac": lambda t: -np.ones_like(t),
            },
            options={
                "maxiter": 60,
                "ftol": 1e-3,
            },
        )

    finally:
        if previous_config is None:
            comp.configure_continuous_completeness()
        else:
            seconds, previous_bins = previous_config

            comp.configure_continuous_completeness(
                max_time=seconds * u.s,
                n_bins=previous_bins,
            )

    diagnostics.update(
        solver_attempted=True,
        solver_success=bool(result.success),
        solver_iterations=int(result.nit),
        solver_message=str(result.message),
    )

    if not result.success:
        return retain_initial("solver_failure")

    optimized = np.asarray(result.x, dtype=float)

    if (
        optimized.shape != t0.shape
        or np.any(~np.isfinite(optimized))
        or np.any(optimized < lower)
        or np.any(optimized > upper)
        or optimized.sum() > available + 1e-10
    ):
        return retain_initial("infeasible_solution")

    candidate = initial_days.copy()
    candidate[indices] = optimized

    original_probability = exact_joint_probability(initial_days, thresholds)

    candidate_probability = exact_joint_probability(candidate, thresholds)

    diagnostics["initial_probability"] = original_probability
    diagnostics["candidate_probability"] = candidate_probability

    if candidate_probability < original_probability:
        return retain_initial("probability_loss")

    def exact_expected_yield(times):
        statistics = comp.get_ppop_detection_statistics(
            times * u.day,
            TL,
            indices,
            mode,
            continuous=False,
        )

        return float(np.sum(statistics["expected_detections"]))

    initial_yield = exact_expected_yield(t0)
    candidate_yield = exact_expected_yield(optimized)

    diagnostics["initial_expected_yield"] = initial_yield
    diagnostics["candidate_expected_yield"] = candidate_yield

    if candidate_yield <= initial_yield:
        return retain_initial("no_exact_yield_improvement")

    diagnostics["accepted"] = True
    diagnostics["reason"] = "accepted"

    return candidate * u.day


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


def select_greedy_reference(actions, config):
    """Select a target by the existing Greedy reference policy."""

    def greedy_rank(action):
        sInd, exposure, cost, reward = action

        first = config["first_detection_times"][sInd]

        probability = (
            np.searchsorted(
                first,
                exposure,
                side="right",
            )
            / first.size
        )

        return (
            -probability,
            cost,
            sInd,
            exposure,
        )

    return min(actions, key=greedy_rank)


# ============================================================
# Random - Reference policy
# ============================================================


def select_random_reference(actions, config):
    """Select a feasible target using randomized priority."""
    priority = config["random_priority"]

    return min(
        actions,
        key=lambda action: priority[action[0]],
    )


# ============================================================
# LinearJ - Detection-only cumulative transition cost
# ============================================================


def select_linearj(
    allocation,
    visits,
    windows,
    matrices,
    budget,
    overhead,
    multiplier,
    objective="E",
    depth=2,
    beam_width=8,
):
    """Resequence fixed exposures without sacrificing their feasible witness.

    Use bounded cumulative-reward traversal over target permutations, not
    exposure choices. Each candidate prefix must admit the entire remaining
    witness order. The original feasible order is always a fallback.
    """
    if objective not in ("E", "P"):
        raise ValueError("Invalid LinearJ objective.")
    if isinstance(depth, bool) or not isinstance(depth, (int, np.integer)) or depth < 1:
        raise ValueError("Invalid LinearJ depth.")
    if beam_width < 1:
        raise ValueError("Invalid LinearJ beam width.")
    order = tuple(v.star for v in visits)
    if not order:
        return ()
    rewards = {
        i: float(np.count_nonzero(matrices[i] <= allocation[i]) / matrices[i].shape[0])
        for i in order
    }
    masks = {i: np.any(matrices[i] <= allocation[i], axis=1) for i in order}
    covered = np.zeros(matrices[order[0]].shape[0], dtype=bool)
    result = []
    now = 0.0

    def pack(remaining, epoch):
        return pack_window_order(
            allocation, remaining, windows, budget, overhead, multiplier, now=epoch
        )

    while order:
        # State: prefix, remaining witness, end, cumulative P/E, coverage.
        beam = [((), order, now, 0.0, 0.0, covered)]
        for _ in range(min(depth, len(order))):
            expanded = []
            for prefix, remaining, epoch, pg, eg, cov in beam:
                ranked = sorted(
                    remaining,
                    key=lambda i: (
                        -float(np.mean(masks[i] & ~cov)) if objective == "P" else 0.0,
                        -rewards[i],
                        i,
                    ),
                )
                # Include witness head even if outside the bounded candidate set.
                candidates = list(dict.fromkeys(ranked[:beam_width] + [remaining[0]]))
                for i in candidates:
                    tail = tuple(j for j in remaining if j != i)
                    witness = pack((i,) + tail, epoch)
                    if witness is None:
                        continue
                    v = witness[0]
                    expanded.append(
                        (
                            prefix + (v,),
                            tail,
                            v.end,
                            pg + float(np.mean(masks[i] & ~cov)),
                            eg + rewards[i],
                            cov | masks[i],
                        )
                    )
            if not expanded:
                raise RuntimeError("LinearJ lost its feasible witness.")
            expanded.sort(
                key=lambda x: (
                    -x[3] if objective == "P" else 0.0,
                    -x[4],
                    (
                        -float(np.mean(masks[x[0][0].star] & ~covered))
                        if objective == "P"
                        else 0.0
                    ),
                    -rewards[x[0][0].star],
                    x[2],
                    tuple(v.star for v in x[0]),
                )
            )
            beam = expanded[:beam_width]
        v = beam[0][0][0]
        result.append(v)
        order = tuple(i for i in order if i != v.star)
        now = v.end
        covered |= masks[v.star]
    return tuple(result)


def select_linearj_native(
    reference_times, windows, matrices, budget, overhead, multiplier,
    cutoff, objective="E", depth=2, beam_width=8,
):
    """Select single visits with independent, fixed physical reference times.

    Unlike select_linearj, no aHGS allocation or complete feasible witness is
    passed in. Candidate reference exposures need not fit the budget together.
    The first target maximizes the objective. Later choices use bounded
    cumulative-reward traversal and commit only the first visit. When there
    is no feasible immediate candidate, wait for the earliest feasible window.
    P scores exact newly covered planning universes, with E as a tie-breaker.
    All inputs are fixed-reference planning data, never held-out detections.
    """
    t = np.asarray(reference_times, dtype=float)
    if objective not in ("E", "P"):
        raise ValueError("Invalid LinearJ-native objective.")
    if (isinstance(depth, bool) or not isinstance(depth, (int, np.integer))
            or depth < 1 or beam_width < 1):
        raise ValueError("Invalid LinearJ-native traversal.")
    if t.ndim != 1 or len(t) != len(windows) or len(t) != len(matrices):
        raise ValueError("Inconsistent LinearJ-native candidate arrays.")
    if not len(t):
        return ()
    n = matrices[0].shape[0]
    if n <= 0 or any(m.ndim != 2 or m.shape[0] != n for m in matrices):
        raise ValueError("Unaligned planning populations.")
    if (not all(np.isfinite(x) for x in (budget, overhead, multiplier, cutoff))
            or budget < 0 or overhead < 0 or multiplier < 1 or cutoff < 0):
        raise ValueError("Invalid LinearJ-native mission resources.")

    eligible = np.flatnonzero(
        np.isfinite(t) & (t > 0) & (t <= cutoff)
        & (overhead + multiplier * t <= budget)
    )
    masks = {}
    rewards = {}
    feasible_windows = {}
    for i in eligible:
        i = int(i)
        # Only finite positive physical detection thresholds count.
        m = np.asarray(matrices[i])
        detected = np.isfinite(m) & (m > 0) & (m <= t[i])
        reward = float(np.count_nonzero(detected) / n)
        if reward <= 0:
            continue
        w = np.asarray(windows[i], dtype=float).reshape(-1, 2)
        valid = (np.maximum(w[:, 0], overhead) + multiplier * t[i]
                 <= np.minimum(w[:, 1], budget))
        if not np.any(valid):
            continue
        feasible_windows[i] = w[valid]
        rewards[i] = reward
        masks[i] = np.any(detected, axis=1)

    def candidates(epoch, remaining, covered):
        # Rank currently feasible actions (or earliest feasible delayed actions)
        # by marginal P, E and deterministic tie-breaks, not by gain/time.
        ready = []
        future = []
        for i in remaining:
            w = feasible_windows[i]
            starts = np.maximum(epoch + overhead, w[:, 0])
            ends = starts + multiplier * t[i]
            good = np.flatnonzero(ends <= np.minimum(w[:, 1], budget))
            if not good.size:
                continue
            j = good[0]
            v = Visit(i, float(starts[j] - overhead), float(starts[j]),
                      float(ends[j]), float(t[i]))
            if v.departure <= epoch + 1e-10:
                ready.append(v)
            else:
                future.append(v)
        if not ready and future:
            earliest = min(v.departure for v in future)
            ready = [v for v in future if v.departure <= earliest + 1e-10]
        ranked = []
        for v in ready:
            pg = (float(np.count_nonzero(masks[v.star] & ~covered) / n)
                  if objective == "P" else 0.0)
            ranked.append((v, pg, rewards[v.star]))
        ranked.sort(key=lambda a: (-a[1], -a[2], a[0].end, a[0].star))
        return ranked[:beam_width]

    remaining = frozenset(rewards)
    now = 0.0
    covered = np.zeros(n, dtype=bool)
    result = []
    while remaining:
        actions = candidates(now, remaining, covered)
        if not actions:
            break
        if not result or depth == 1:
            # Original LinearJ chooses maximum completeness on the first visit.
            choice = actions[0][0]
        else:
            # prefix, remaining, end, cumulative P, cumulative E, coverage
            beam = [((), remaining, now, 0.0, 0.0, covered)]
            terminal = []

            def rank(state):
                prefix, _, end, pg, eg, _ = state
                first = prefix[0]
                first_p = (float(np.count_nonzero(masks[first.star] & ~covered) / n)
                           if objective == "P" else 0.0)
                return (-pg, -eg, -first_p, -rewards[first.star], end,
                        tuple(v.star for v in prefix))

            for _ in range(depth):
                expanded = []
                for prefix, left, epoch, pg, eg, cov in beam:
                    next_actions = (actions if not prefix
                                    else candidates(epoch, left, cov))
                    if not next_actions and prefix:
                        terminal.append((prefix, left, epoch, pg, eg, cov))
                    for v, dp, de in next_actions:
                        expanded.append((prefix + (v,), left - {v.star}, v.end,
                                         pg + dp, eg + de, cov | masks[v.star]))
                if not expanded:
                    beam = []
                    break
                beam = sorted(expanded, key=rank)[:beam_width]
            choice = min(beam + terminal, key=rank)[0][0]
        result.append(choice)
        remaining = remaining - {choice.star}
        now = choice.end
        covered |= masks[choice.star]
    return tuple(result)


def select_linearj_revisit(
    reference_times, windows, matrices, budget, overhead, multiplier,
    cutoff, objective="E", depth=2, beam_width=8,
    max_visits=5, revisit_wait=91.25,
):
    """Experimental repeated fixed-exposure traversal.

    First-visit reference rewards are reused as scheduling proxies, not
    epoch-dependent revisit completeness. P keeps a conservative static
    coverage union; E ranks visit opportunities, not predicted unique yield.
    A strict fixed cooldown and visit cap are enforced. This is a
    LIFE-specific approximation, not a literal upstream revisit policy.
    """
    if (isinstance(max_visits, bool) or not isinstance(max_visits, (int, np.integer))
            or max_visits < 1 or not np.isfinite(revisit_wait) or revisit_wait < 0):
        raise ValueError("Invalid revisit limit or delay.")
    t = np.asarray(reference_times, dtype=float)
    if objective not in ("E", "P"):
        raise ValueError("Invalid LinearJ-native objective.")
    if (isinstance(depth, bool) or not isinstance(depth, (int, np.integer))
            or depth < 1 or beam_width < 1):
        raise ValueError("Invalid LinearJ-native traversal.")
    if t.ndim != 1 or len(t) != len(windows) or len(t) != len(matrices):
        raise ValueError("Inconsistent LinearJ-native candidate arrays.")
    if not len(t):
        return ()
    n = matrices[0].shape[0]
    if n <= 0 or any(m.ndim != 2 or m.shape[0] != n for m in matrices):
        raise ValueError("Unaligned planning populations.")
    if (not all(np.isfinite(x) for x in (budget, overhead, multiplier, cutoff))
            or budget < 0 or overhead < 0 or multiplier < 1 or cutoff < 0):
        raise ValueError("Invalid LinearJ-native mission resources.")

    eligible = np.flatnonzero(
        np.isfinite(t) & (t > 0) & (t <= cutoff)
        & (overhead + multiplier * t <= budget)
    )
    masks = {}
    rewards = {}
    feasible_windows = {}
    for i in eligible:
        i = int(i)
        # Only finite positive physical detection thresholds count.
        m = np.asarray(matrices[i])
        detected = np.isfinite(m) & (m > 0) & (m <= t[i])
        reward = float(np.count_nonzero(detected) / n)
        if reward <= 0:
            continue
        w = np.asarray(windows[i], dtype=float).reshape(-1, 2)
        valid = (np.maximum(w[:, 0], overhead) + multiplier * t[i]
                 <= np.minimum(w[:, 1], budget))
        if not np.any(valid):
            continue
        feasible_windows[i] = w[valid]
        rewards[i] = reward
        masks[i] = np.any(detected, axis=1)

    def candidates(epoch, counts, ready_after, covered):
        ready, future = [], []
        for i in rewards:
            if counts[i] >= max_visits:
                continue
            w = feasible_windows[i]
            depart = max(epoch, ready_after[i])
            starts = np.maximum(depart + overhead, w[:, 0])
            ends = starts + multiplier * t[i]
            good = np.flatnonzero(ends <= np.minimum(w[:, 1], budget))
            if not good.size:
                continue
            j = good[0]
            v = Visit(i, float(starts[j]-overhead), float(starts[j]),
                      float(ends[j]), float(t[i]))
            (ready if v.departure <= epoch + 1e-10 else future).append(v)
        if not ready and future:
            earliest = min(v.departure for v in future)
            ready = [v for v in future if v.departure <= earliest + 1e-10]
        if not ready:
            return []
        # Prefer least-visited targets among feasible actions. Unlike upstream,
        # the strict cooldown applies also when all targets have been visited.
        least = min(counts[v.star] for v in ready)
        ranked = []
        for v in ready:
            if counts[v.star] != least:
                continue
            pg = (float(np.count_nonzero(masks[v.star] & ~covered) / n)
                  if objective == "P" else 0.)
            ranked.append((v, pg, rewards[v.star]))
        ranked.sort(key=lambda a:(-a[1],-a[2],a[0].end,a[0].star))
        return ranked[:beam_width]

    counts = np.zeros(len(t), dtype=int)
    ready_after = np.zeros(len(t))
    covered = np.zeros(n, dtype=bool)
    result = []
    now = 0.
    while True:
        actions = candidates(now, counts, ready_after, covered)
        if not actions:
            break
        if not result or depth == 1:
            choice = actions[0][0]
        else:
            # prefix, counts, next-eligible epochs, end, P, E, coverage
            beam = [((), counts, ready_after, now, 0., 0., covered)]
            terminal = []

            def rank(state):
                prefix, _, _, end, pg, eg, _ = state
                first = prefix[0]
                first_p = (float(np.count_nonzero(masks[first.star] & ~covered) / n)
                           if objective == "P" else 0.)
                return (-pg,-eg,-first_p,-rewards[first.star],end,
                        tuple(v.star for v in prefix))

            for _ in range(depth):
                expanded = []
                for prefix, c, ra, epoch, pg, eg, cov in beam:
                    next_actions = actions if not prefix else candidates(epoch,c,ra,cov)
                    if not next_actions and prefix:
                        terminal.append((prefix,c,ra,epoch,pg,eg,cov))
                    for v, dp, de in next_actions:
                        cc=c.copy(); rr=ra.copy()
                        cc[v.star]+=1; rr[v.star]=v.end+revisit_wait
                        expanded.append((prefix+(v,),cc,rr,v.end,pg+dp,eg+de,cov|masks[v.star]))
                if not expanded:
                    beam=[]
                    break
                beam=sorted(expanded,key=rank)[:beam_width]
            choice=min(beam+terminal,key=rank)[0][0]
        result.append(choice)
        counts[choice.star]+=1
        ready_after[choice.star]=choice.end+revisit_wait
        now=choice.end
        covered |= masks[choice.star]
    return tuple(result)


def accumulate_revisit_snr(indices, snr, threshold, independent, combined, total_snr):
    """Update unique independent and ideal trajectory-aligned SNR detections.

    This is evaluation/postprocessing only: no held-out planet enters planning.
    total_snr stores per-planet quadrature across independent visits.
    Returns newly detected independent/combined counts and raw visit count.
    """
    ids=np.asarray(indices)
    values=np.asarray(snr,dtype=float)
    if (ids.ndim!=1 or values.shape!=ids.shape or len(np.unique(ids))!=len(ids)
            or not np.issubdtype(ids.dtype,np.integer)
            or not np.isfinite(values).all() or np.any(values<0)
            or not np.isfinite(threshold) or threshold<=0):
        raise ValueError("Invalid per-visit SNR/planet identity.")
    raw=set(map(int,ids[values>=threshold]))
    new=raw-independent
    independent.update(raw)
    new_combined=set()
    for i,v in zip(ids,values):
        i=int(i)
        total_snr[i]=float(np.hypot(total_snr.get(i,0.),v))
        if total_snr[i]>=threshold and i not in combined:
            new_combined.add(i)
    combined.update(new_combined)
    if not independent.issubset(combined):
        raise RuntimeError("Independent detections must be included in combined detections.")
    return len(new),len(new_combined),len(raw)



def select_linearj_scaled(
    reference_times, windows, matrices, budget, overhead, multiplier,
    cutoff, objective="E", depth=2, beam_width=8,
):
    """Calibrate one common reference-exposure multiplier before evaluation.

    Keep the native LinearJ traversal and relative physical reference times.
    The scale search ranks feasible schedules by science integration days,
    NOT their expected yield or held-out detections. The unscaled schedule
    is always a candidate. Visibility can make utilization nonmonotone, so
    use a bounded explicit grid rather than a monotonic root finder.

    Returns (scale, visits, trial_records). No per-target exposure optimizer.
    """
    reference = np.asarray(reference_times, dtype=float)
    records = []

    def trial(alpha):
        alpha = float(alpha)
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("Invalid LinearJ scale.")
        with np.errstate(over="ignore", invalid="ignore"):
            scaled = reference * alpha
        visits = select_linearj_native(
            scaled, windows, matrices, budget, overhead, multiplier, cutoff,
            objective=objective, depth=depth, beam_width=beam_width,
        )
        science = float(sum(v.exposure for v in visits))
        observation = float(multiplier * science + overhead * len(visits))
        final = float(visits[-1].end) if visits else 0.0
        row = dict(
            alpha=alpha, targets=len(visits), science_days=science,
            observation_days=observation, idle_days=max(0., final-observation),
            tail_days=max(0., budget-final),
        )
        records.append(row)
        return visits, row

    baseline, base = trial(1.0)
    if budget <= overhead:
        base["selected"] = True
        return 1.0, baseline, records

    # Anchor: science time that could be spent if the unscaled target count
    # were preserved. This is an estimate, not an assertion of feasibility.
    if base["science_days"] > 0:
        available = max(0., budget - overhead * base["targets"])
        anchor = available / (multiplier * base["science_days"])
    else:
        valid = reference[np.isfinite(reference) & (reference > 0)]
        anchor = (min(1., (budget-overhead)/(multiplier*float(valid.min())))
                  if valid.size else 1.)
    if not np.isfinite(anchor) or anchor <= 0:
        anchor = 1.
    # Nine log-spaced scales within a factor two of the anchor, plus alpha=1.
    # A bounded scale range avoids an unconstrained search that could select
    # a single arbitrarily long observation just to fill the mission.
    scales = np.unique(np.r_[1., np.geomspace(anchor/2., anchor*2., 9)])
    best_visits, best = baseline, base

    def rank(row):
        # Primary: more actual science integration; tie: closest to native.
        return (-row["science_days"], abs(np.log(row["alpha"])),
                row["alpha"])

    for alpha in scales:
        if alpha == 1.:
            continue
        visits, row = trial(alpha)
        if rank(row) < rank(best):
            best_visits, best = visits, row

    # Refine locally between neighbouring tested scales; no assumption of
    # monotonic feasibility. Use the same selection criterion.
    pos = int(np.flatnonzero(scales == best["alpha"])[0])
    refine = []
    if pos:
        refine.append(float(np.exp((np.log(scales[pos-1])+np.log(scales[pos]))/2)))
    if pos+1 < len(scales):
        refine.append(float(np.exp((np.log(scales[pos])+np.log(scales[pos+1]))/2)))
    for alpha in refine:
        if any(row["alpha"] == alpha for row in records):
            continue
        visits, row = trial(alpha)
        if rank(row) < rank(best):
            best_visits, best = visits, row

    for row in records:
        row["selected"] = row is best
        row["anchor"] = float(anchor)
    return best["alpha"], best_visits, records


# ============================================================
# Lookahead - Bounded beam search
# ============================================================


def select_lookahead(self, now, visited, config, *, expected_yield=False):
    """Run bounded beam search for expected yield or joint probability."""
    # State: time, visited targets, reward, first action, coverage.
    coverage = None if expected_yield else config.get("covered")

    beam = [(now, frozenset(visited), 0.0, None, coverage)]

    terminal = []

    def rank(state):
        end, _, reward, first, _ = state

        return (
            -reward / (end - now),
            -reward,
            first[0],
            first[1],
        )

    for _ in range(config["depth"]):
        expanded = []

        for current, used, reward, first, covered in beam:
            epoch, actions = self._life_future_actions(
                current,
                used,
                covered=covered,
                expected_yield=expected_yield,
            )

            if not actions:
                if first is not None:
                    terminal.append((current, used, reward, first, covered))

                continue

            for action in actions[: config["beam_width"]]:
                sInd, exposure, cost, gain = action

                next_covered = covered

                if covered is not None:
                    detected = config["coverage_thresholds"][sInd] <= exposure

                    gain = mission_reward(detected, "P", covered)

                    # Each hypothetical branch receives its own mask.
                    next_covered = covered | detected

                expanded.append(
                    (
                        epoch + cost,
                        used | {sInd},
                        reward + gain,
                        action if first is None else first,
                        next_covered,
                    )
                )

        if not expanded:
            beam = []
            break

        expanded.sort(key=rank)

        beam = expanded[: config["beam_width"]]

    candidates = beam + terminal

    if not candidates:
        return None

    return min(candidates, key=rank)[3]


# ============================================================
# Shared chronological policy configuration
# ============================================================


def configure_life_chronological_policy(
    self,
    policy="lookahead",
    depth=1,
    beam_width=8,
    random_seed=42,
    n_bins=400,
    objective="E",
    slsqp_static_opt_times=False,
    recover_unused_time=False,
    linearj_depth=2,
):
    """Configure a chronological LIFE scheduling policy.

    Greedy and randomized scheduling use fixed reference integration times.
    LinearJ uses windowed aHGS allocation followed by bounded resequencing.
    LinearJ-native uses independent physical reference integration times.
    LinearJ-scaled calibrates a single common multiplier on those times.

    LinearJ maximizes cumulative reward over feasible fixed-exposure prefixes. Its traversal depth is controlled by
    linearj_depth, which defaults to two as in upstream EXOSIMS.
    Allocation-based policies use common visibility and resource
    filtering.
    SLSQP defaults to dynamic warm-start reoptimization, as upstream does.
    Set slsqp_static_opt_times=True to retain fixed integration times.
    Both modes use fixed-reference LIFE planning physics and maxC dispatch
    (marginal joint P for the extension).
    """
    if policy not in (
        "greedy",
        "lookahead",
        "random",
        "linearj",
        "linearj_native",
        "linearj_scaled",
        "linearj_native_revisit",
        "linearj_scaled_revisit",
        "linearj_exosims",
        "slsqp",
        "ayo",
        "lifesimft_greedy",
        "lifesimft_greedy_window",
        "ayo_window",
        "slsqp_window",
    ):
        raise ValueError("Unknown LIFE scheduling policy.")

    if objective not in ("E", "P"):
        raise ValueError("Objective must be E or P.")

    if objective == "P" and policy not in (
        "lifesimft_greedy",
        "lookahead",
        "slsqp",
        "ayo",
        "lifesimft_greedy_window",
        "ayo_window",
        "slsqp_window",
        "linearj",
        "linearj_native",
        "linearj_scaled",
        "linearj_native_revisit",
        "linearj_scaled_revisit",
        "linearj_exosims",
    ):
        raise NotImplementedError(
            "P optimization is not yet implemented for this policy."
        )

    if self.TimeKeeping.currentTimeNorm != 0 * u.day:
        raise ValueError("Configure the policy at mission start.")

    if np.any(self.starVisits):
        raise ValueError("Configure the policy before observations.")

    self.configure_life_lookahead(
        depth=depth if policy == "lookahead" else 1,
        beam_width=beam_width,
    )

    config = self._life_lookahead_config
    config["policy"] = policy
    config["objective"] = objective

    if policy in ("linearj", "linearj_native", "linearj_scaled",
                  "linearj_native_revisit", "linearj_scaled_revisit", "linearj_exosims"):
        if (
            isinstance(linearj_depth, bool)
            or not isinstance(linearj_depth, (int, np.integer))
            or linearj_depth < 1
        ):
            raise ValueError("LinearJ traversal depth must be a positive integer.")

        config["linearj_depth"] = int(linearj_depth)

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
        if not (
            policy in ("ayo", "lifesimft_greedy")
            or (policy == "slsqp" and not slsqp_static_opt_times)
        ):
            raise ValueError("Recovery is not supported for this policy.")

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

    if policy == "lookahead":
        return

    if policy in ("greedy", "random"):
        if policy == "random":
            rng = np.random.default_rng(random_seed)
            config["random_priority"] = rng.permutation(TL.nStars)

        first_detection_times = []
        options = []

        reference_times = TL.int_tmin.to_value(u.day)

        for sInd, matrix in enumerate(config["planning_matrices"]):
            first = np.min(
                matrix,
                axis=1,
                initial=np.inf,
            )

            first_detection_times.append(np.sort(first))

            exposure = float(reference_times[sInd])

            if (
                not np.isfinite(exposure)
                or exposure <= 0
                or exposure > config["cutoff"]
            ):
                options.append((np.empty(0), np.empty(0), np.empty(0)))
                continue

            reward = float(np.count_nonzero(matrix <= exposure) / matrix.shape[0])

            if reward <= 0:
                options.append((np.empty(0), np.empty(0), np.empty(0)))
                continue

            cost = config["overhead"] + config["multiplier"] * exposure

            options.append(
                (
                    np.array([exposure]),
                    np.array([reward]),
                    np.array([reward / cost]),
                )
            )

        config["first_detection_times"] = first_detection_times
        config["options"] = options

        return

    budget = config["end"]
    overhead = config["overhead"]
    multiplier = config["multiplier"]

    if policy == "linearj_exosims":
        from EXOSIMS.util.LIFELinearJReference import select_reference_visits
        tables = getattr(self, "_life_reference_visit_tables", None)
        if tables is None:
            raise ValueError("Prepare independent dynamic completeness tables first.")
        if linearj_depth != 2:
            raise ValueError("The upstream LinearJ reference uses two traversal steps.")
        sInds = np.arange(TL.nStars)
        reference = self.calc_targ_intTime(
            sInds, self.TimeKeeping.currentTimeAbs + np.full(TL.nStars, overhead)*u.day, mode
        ).to_value(u.day).copy()
        reference[~np.isin(sInds,self.intTimeFilterInds)] = np.nan
        np.testing.assert_array_equal(reference, tables["reference"])
        windows = windows_from_keepout(config["grid"],self.koMaps[mode["syst"]["name"]])
        wait = 91.25 if self.revisit_wait is None else float(self.revisit_wait.to_value(u.day))
        cap = int(self.nVisitsMax)
        config["windowed_visits"] = select_reference_visits(
            reference, windows, tables["counts"], tables["first"], budget, overhead,
            multiplier, config["cutoff"], objective, cap=cap, revisit_wait=wait,
            seed=random_seed,
        )
        config["linearj_reference_times"] = reference
        config["linearj_scale"] = 1.0
        config["linearj_scale_trials"] = []
        config["linearj_revisit_wait"] = wait
        config["linearj_revisit_cap"] = cap
        # The P reference cost is star-local completeness, not joint mission P.
        config.pop("covered", None)
        config.pop("coverage_thresholds", None)
        return

    if policy in ("linearj_native_revisit", "linearj_scaled_revisit"):
        sInds=np.arange(TL.nStars)
        reference=self.calc_targ_intTime(
            sInds,self.TimeKeeping.currentTimeAbs+np.full(TL.nStars,overhead)*u.day,mode
        ).to_value(u.day)
        reference=np.asarray(reference,dtype=float).copy()
        reference[~np.isin(sInds,self.intTimeFilterInds)]=np.nan
        windows=windows_from_keepout(config["grid"],self.koMaps[mode["syst"]["name"]])
        alpha=1.0
        trials=[]
        if policy=="linearj_scaled_revisit":
            # Retain the original single-visit calibration, not a new revisit
            # optimized scale. This isolates the effect of enabling revisits.
            alpha, _, trials=select_linearj_scaled(
                reference,windows,config["planning_matrices"],budget,overhead,
                multiplier,config["cutoff"],objective=objective,
                depth=config["linearj_depth"],beam_width=beam_width,
            )
        wait=91.25 if self.revisit_wait is None else float(self.revisit_wait.to_value(u.day))
        cap=int(self.nVisitsMax)
        visits=select_linearj_revisit(
            alpha*reference,windows,config["planning_matrices"],budget,overhead,
            multiplier,config["cutoff"],objective=objective,
            depth=config["linearj_depth"],beam_width=beam_width,
            max_visits=cap,revisit_wait=wait,
        )
        config["linearj_reference_times"]=reference
        config["linearj_scale"]=float(alpha)
        config["linearj_scale_trials"]=trials
        config["linearj_revisit_wait"]=wait
        config["linearj_revisit_cap"]=cap
        config["windowed_visits"]=visits
        # No single-visit planned_allocation or planned E/P: that accounting
        # would treat repeats incorrectly. The explicit schedule is the plan.
        return

    if policy in ("linearj_native", "linearj_scaled"):
        # Same physical reference-planet time API as the unconfigured
        # LIFE native survey. Candidate times are not a global allocation.
        sInds = np.arange(TL.nStars)
        reference_times = self.calc_targ_intTime(
            sInds,
            self.TimeKeeping.currentTimeAbs + np.full(TL.nStars, overhead) * u.day,
            mode,
        ).to_value(u.day)
        # Preserve the existing reference-time eligibility filter.
        reference_times = np.asarray(reference_times, dtype=float).copy()
        require_ref = np.isin(sInds, self.intTimeFilterInds)
        reference_times[~require_ref] = np.nan
        windows = windows_from_keepout(
            config["grid"], self.koMaps[mode["syst"]["name"]]
        )
        if policy == "linearj_scaled":
            alpha, visits, trials = select_linearj_scaled(
                reference_times, windows, config["planning_matrices"], budget,
                overhead, multiplier, config["cutoff"], objective=objective,
                depth=config["linearj_depth"], beam_width=beam_width,
            )
            config["linearj_scale"] = float(alpha)
            config["linearj_scale_trials"] = trials
        else:
            visits = select_linearj_native(
                reference_times, windows, config["planning_matrices"], budget,
                overhead, multiplier, config["cutoff"], objective=objective,
                depth=config["linearj_depth"], beam_width=beam_width,
            )
        # Record executed reservations after independent selection; there
        # was no budget-wide optimizer before the selection.
        allocation = np.zeros(TL.nStars)
        for visit in visits:
            allocation[visit.star] = visit.exposure
        config["linearj_reference_times"] = reference_times
        config["windowed_visits"] = visits

    elif policy in ("lifesimft_greedy_window", "linearj"):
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

        if policy == "linearj":
            visits = select_linearj(
                allocation,
                visits,
                windows,
                matrices,
                budget,
                overhead,
                multiplier,
                objective,
                depth=config["linearj_depth"],
                beam_width=beam_width,
            )
        config["windowed_visits"] = visits

    elif policy in ("ayo_window", "slsqp_window"):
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
            if policy == "ayo_window":
                name = (
                    "expected_detections"
                    if objective == "E"
                    else "probability_at_least_one"
                )
                allocation, visits = allocate_ayo(
                    [f[name][0] for f in fits],
                    config["options"],
                    budget,
                    overhead,
                    multiplier,
                    objective=objective,
                    thresholds=thresholds,
                    windows=windows,
                )
                # Zero exact-reward reservations are not dispatched.
                for i, m in enumerate(matrices):
                    if not np.any(m <= allocation[i]):
                        allocation[i] = 0.0
                visits = pack_window_order(
                    allocation,
                    [v.star for v in visits],
                    windows,
                    budget,
                    overhead,
                    multiplier,
                )
            else:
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
                            candidate, candidate_visits, secondary_records = (
                                solve_windowed("E")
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

    elif policy == "lifesimft_greedy":
        # Use the same threshold margin as chronological Lookahead
        # to avoid losing detections through unit-conversion roundoff.
        matrices = [matrix + 1e-10 for matrix in config["planning_matrices"]]

        allocation = allocate_greedy(
            matrices,
            budget,
            objective=objective,
            overhead=overhead,
            multiplier=multiplier,
            cutoff=config["cutoff"],
            star_ids=[comp.PlanetPopulation.get_ppop_star_id(name) for name in TL.Name],
        )

    elif policy == "slsqp":
        if objective == "E":
            allocation = self.optimize_life_expected_yield(
                budget * u.day,
                mode,
                n_bins=n_bins,
            ).to_value(u.day)

        else:
            thresholds = np.stack(
                [
                    np.min(matrix, axis=1, initial=np.inf)
                    for matrix in config["planning_matrices"]
                ]
            )

            allocation = self.optimize_life_expected_yield(
                budget * u.day,
                mode,
                n_bins=n_bins,
                objective="P",
                thresholds=thresholds,
            )

            allocation = refine_probability_allocation(
                self,
                budget * u.day,
                mode,
                allocation,
                thresholds,
                n_bins=n_bins,
            ).to_value(u.day)

            matrices = config["planning_matrices"]
            primary_score = exact_window_score(allocation, matrices, "P", thresholds)

            if primary_score[0] == 1.0:
                diagnostic_names = (
                    "_life_slsqp_initialization",
                    "_life_bilp_diagnostics",
                    "_life_slsqp_optimization",
                    "_life_slsqp_secondary_optimization",
                )

                missing = object()
                primary_diagnostics = {
                    name: getattr(self, name, missing) for name in diagnostic_names
                }

                try:
                    candidate = self.optimize_life_expected_yield(
                        budget * u.day,
                        mode,
                        n_bins=n_bins,
                    ).to_value(u.day)

                    secondary_diagnostics = {
                        name: getattr(self, name, None) for name in diagnostic_names
                    }

                finally:
                    for name, value in primary_diagnostics.items():
                        if value is missing:
                            if hasattr(self, name):
                                delattr(self, name)
                        else:
                            setattr(self, name, value)

                candidate_score = exact_window_score(
                    candidate, matrices, "P", thresholds
                )

                accepted = accept_saturated_probability_secondary(
                    allocation, candidate, matrices, thresholds
                )

                config["slsqp_full_catalog_secondary"] = {
                    "primary_score": primary_score,
                    "candidate_score": candidate_score,
                    "accepted": accepted,
                    "diagnostics": secondary_diagnostics,
                }

                if accepted:
                    allocation = candidate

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
        or np.any(allocation > config["cutoff"] + 1e-9)
    ):
        raise RuntimeError("Invalid LIFE allocation.")

    charged = multiplier * np.sum(allocation) + overhead * np.count_nonzero(allocation)

    if charged > budget + 1e-9:
        raise RuntimeError("LIFE allocation exceeded the budget.")

    config["planned_allocation"] = allocation.copy()

    if policy == "slsqp":
        if not isinstance(slsqp_static_opt_times, (bool, np.bool_)):
            raise ValueError("slsqp_static_opt_times must be boolean.")
        config["slsqp_static_opt_times"] = bool(slsqp_static_opt_times)
        config["slsqp_n_bins"] = n_bins
        config["slsqp_warm_allocation"] = allocation.copy()
        # Upstream intTimeFilterInds is fixed from the initial optimized t0.
        config["slsqp_eligible"] = allocation > 0
        if not isinstance(random_seed, (int, np.integer)) or random_seed < 0:
            raise ValueError("SLSQP tie seed must be a nonnegative integer.")
        config["slsqp_random_seed"] = int(random_seed)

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
        minimum = (1.0 * u.s).to_value(u.day) if policy == "slsqp" else 0.0
        if exposure > 0 and exposure >= minimum and reward > 0:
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


def select_slsqp_target(actions, config, visited):
    """Upstream maxC dispatch, adapted to LIFE E and conditional joint P.

    The input actions are already visibility- and resource-filtered. E uses
    absolute expected count; P uses marginal coverage of planning universes
    not yet covered. Neither divides reward by observing time. Upstream
    randomly breaks maximum-completeness ties; use a dedicated reproducible
    per-decision RNG so independent evaluation universes cannot affect ties.
    Reject exposures below the upstream one-second observation minimum before
    ranking, rather than rejecting a selected short exposure after ranking.
    """
    minimum = (1.0 * u.s).to_value(u.day)
    candidates = [a for a in actions if a[1] >= minimum and a[3] > 0]
    if not candidates:
        return None
    maximum = max(a[3] for a in candidates)
    ties = sorted(
        (a for a in candidates if a[3] == maximum), key=lambda a: (a[0], a[1])
    )
    if len(ties) == 1:
        return ties[0]
    rng = np.random.default_rng(
        np.random.SeedSequence(
            [config["slsqp_random_seed"], *sorted(int(i) for i in visited)]
        )
    )
    return ties[int(rng.integers(len(ties)))]


def slsqp_dynamic_actions(self, now, visited, *, commit=False, expected_yield=False):
    """Reoptimize eligible start-visible targets, then apply full keepout.

    This mirrors upstream calc_targ_intTime's warm-start solve. Previewing a
    future epoch never updates warm times, visited targets or coverage. The
    reference population and all threshold matrices remain unchanged.
    """
    config = self._life_lookahead_config
    grid = config["grid"]
    overhead = config["overhead"]
    multiplier = config["multiplier"]
    start = now + overhead
    remaining = config["end"] - now
    if start < grid[0] or start >= config["end"] or remaining <= overhead:
        return []
    lo = max(np.searchsorted(grid, start - 1e-9) - 1, 0)
    last_good = config["next_bad"][:, lo] - 1
    covered = None if expected_yield else config.get("covered")
    objective = "E" if expected_yield else config["objective"]

    if covered is not None and np.all(covered):
        return []
    warm = config["slsqp_warm_allocation"]
    eligible = config["slsqp_eligible"]
    indices = np.array(
        [
            i
            for i in np.flatnonzero(eligible)
            if i not in visited and last_good[i] >= lo
        ],
        dtype=int,
    )
    if indices.size == 0 or not np.any(warm[indices] > 0):
        return []
    # Keep preview metadata private as well as warm-start state. A failed solve
    # remains an explicit error, not a silent switch to a different scheduler.
    sentinel = object()
    previous = getattr(self, "_life_slsqp_optimization", sentinel)
    try:
        refined = refine_life_slsqp(
            self,
            remaining * u.day,
            config["mode"],
            warm * u.day,
            n_bins=config["slsqp_n_bins"],
            objective=objective,
            thresholds=config.get("coverage_thresholds"),
            candidate_indices=indices,
            covered=covered,
        ).to_value(u.day)
    finally:
        if not commit:
            if previous is sentinel:
                if hasattr(self, "_life_slsqp_optimization"):
                    del self._life_slsqp_optimization
            else:
                self._life_slsqp_optimization = previous
    actions = []
    minimum = (1.0 * u.s).to_value(u.day)
    for i in indices:
        exposure = float(refined[i])
        end = min(config["end"], grid[last_good[i]])
        capacity = min(config["cutoff"], (end - start - 1e-9) / multiplier)
        if exposure < minimum or exposure > capacity:
            continue
        if covered is None:
            matrix = config["planning_matrices"][i]
            reward = float(np.count_nonzero(matrix <= exposure) / matrix.shape[0])
        else:
            reward = mission_reward(
                config["coverage_thresholds"][i] <= exposure, "P", covered
            )
        if reward > 0:
            actions.append((int(i), exposure, overhead + multiplier * exposure, reward))

    if commit and (
        actions or (config["objective"] == "E" and "recovery_options" not in config)
    ):
        warm[indices] = refined[indices]

    return actions


def slsqp_probability_gain_possible(self, now, visited):
    """Check reachable probability gain within eligible visibility windows."""
    config = self._life_lookahead_config
    covered = config.get("covered")

    if covered is None or np.all(covered):
        return False

    indices = np.array(
        [i for i in np.flatnonzero(config["slsqp_eligible"]) if i not in visited],
        dtype=int,
    )

    if indices.size == 0:
        return False

    thresholds = config["coverage_thresholds"][indices]

    required = np.min(
        thresholds[:, ~covered],
        axis=1,
        initial=np.inf,
    )

    minimum = (1.0 * u.s).to_value(u.day)
    required = np.maximum(required, minimum)

    grid = config["grid"]
    overhead = config["overhead"]
    multiplier = config["multiplier"]

    epochs = np.concatenate(
        (
            [now],
            grid[(grid > now + 1e-9) & (grid < config["end"])],
        )
    )

    for epoch in epochs:
        start = epoch + overhead

        if start < grid[0] or start >= config["end"]:
            continue

        lo = max(
            np.searchsorted(grid, start - 1e-9) - 1,
            0,
        )

        last_good = config["next_bad"][indices, lo] - 1

        end = np.minimum(
            config["end"],
            grid[np.maximum(last_good, 0)],
        )

        capacity = np.minimum(
            config["cutoff"],
            (end - start - 1e-9) / multiplier,
        )

        if np.any((last_good >= lo) & (required <= capacity)):
            return True

    return False


def slsqp_future_actions(self, now, visited, *, expected_yield=False):
    """Preview only strictly future epochs after the actual failed decision."""
    config = self._life_lookahead_config
    remaining = config["slsqp_eligible"] & (config["slsqp_warm_allocation"] > 0)
    if not any(i not in visited for i in np.flatnonzero(remaining)):
        return None, []
    if not expected_yield and "covered" in config:
        if not slsqp_probability_gain_possible(self, now, visited):
            return None, []
    for epoch in config["grid"]:
        if epoch <= now + 1e-9:
            continue
        if epoch >= config["end"]:
            break
        actions = slsqp_dynamic_actions(
            self,
            float(epoch),
            visited,
            commit=False,
            expected_yield=expected_yield,
        )
        if actions:
            return float(epoch), actions
    return None, []


def recovery_future_actions(self, now, visited, *, objective=None):
    """Find productive observations outside the initial allocation."""
    config = self._life_lookahead_config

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
            actions = self._life_lookahead_actions(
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
        actions = self._life_lookahead_actions(
            float(epoch),
            visited,
            expected_yield=True,
            options=options,
        )

        if actions:
            return float(epoch), actions

    return None, []


def slsqp_recovery_actions(self, now, visited, *, commit=False):
    """Search primary and recovery actions in objective order."""
    config = self._life_lookahead_config

    def primary(expected_yield):
        actions = slsqp_dynamic_actions(
            self,
            now,
            visited,
            commit=commit,
            expected_yield=expected_yield,
        )

        if actions:
            return now, actions

        return slsqp_future_actions(
            self,
            now,
            visited,
            expected_yield=expected_yield,
        )

    if config["objective"] == "P":
        epoch, actions = primary(False)

        if actions:
            return epoch, actions, False

        epoch, actions = recovery_future_actions(
            self,
            now,
            visited,
            objective="P",
        )

        if actions:
            return epoch, actions, True

    epoch, actions = primary(True)

    if actions:
        return epoch, actions, False

    epoch, actions = recovery_future_actions(
        self,
        now,
        visited,
        objective="E",
    )

    return epoch, actions, bool(actions)


def static_probability_actions(self, now, visited):
    """Search allocated and recovery exposures in objective order."""
    config = self._life_lookahead_config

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


def next_windowed_visit(config, visited, completed_visits=None):
    """Return the next reservation, by visit index for revisit policies."""
    if config.get("policy") in ("linearj_native_revisit", "linearj_scaled_revisit", "linearj_exosims"):
        if completed_visits is None or completed_visits < 0:
            raise ValueError("Revisit dispatch requires completed observation count.")
        visits=config["windowed_visits"]
        return visits[completed_visits] if completed_visits < len(visits) else None
    return next(
        (visit for visit in config["windowed_visits"] if visit.star not in visited),
        None,
    )


def _life_lookahead_search(self, now, visited):
    """Return the first action of a bounded lookahead search."""
    config = self._life_lookahead_config
    config["recovery_active"] = False

    if config["policy"] in WINDOWED_POLICIES:
        visit = next_windowed_visit(config, visited, int(np.sum(self.starVisits)))

        if visit is None:
            return None

        if now < visit.departure - 1e-10:
            return None

        if now > visit.departure + 1e-9:
            raise RuntimeError("Visibility-aware scheduler missed a reserved visit.")

        if config["policy"] == "linearj_exosims":
            # Only exposure is executed by _next_life_lookahead_target;
            # the precomputed reference traversal already chose this action.
            return (visit.star, visit.exposure, visit.end-visit.departure, 0.)

        matrix = config["planning_matrices"][visit.star]

        reward = float(np.count_nonzero(matrix <= visit.exposure) / matrix.shape[0])

        if config["objective"] == "P":
            marginal = mission_reward(
                config["coverage_thresholds"][visit.star] <= visit.exposure,
                "P",
                config["covered"],
            )

            if marginal > 0:
                reward = marginal

        return (
            visit.star,
            visit.exposure,
            config["overhead"] + config["multiplier"] * visit.exposure,
            reward,
        )

    if config.get("policy") == "slsqp" and not config.get(
        "slsqp_static_opt_times", True
    ):

        if "recovery_options" in config:
            epoch, actions, recovered = slsqp_recovery_actions(
                self,
                now,
                visited,
                commit=True,
            )

            if not actions or epoch > now + 1e-9:
                return None

            config["recovery_active"] = recovered

            if recovered:
                return actions[0]

            return select_slsqp_target(actions, config, visited)
        actions = slsqp_dynamic_actions(self, now, visited, commit=True)

        if (
            not actions
            and config["objective"] == "P"
            and not slsqp_probability_gain_possible(self, now, visited)
        ):
            actions = slsqp_dynamic_actions(
                self,
                now,
                visited,
                commit=True,
                expected_yield=True,
            )

        return select_slsqp_target(actions, config, visited)

    policy = config.get("policy", "lookahead")

    if config["objective"] == "P" and policy in ("ayo", "lifesimft_greedy", "slsqp"):
        epoch, actions, recovered = static_probability_actions(self, now, visited)

        if not actions or epoch > now + 1e-9:
            return None

        config["recovery_active"] = recovered

        if policy == "slsqp" and not recovered:
            return select_slsqp_target(actions, config, visited)

        return actions[0]

    actions = self._life_lookahead_actions(
        now,
        visited,
    )

    if not actions:
        if policy == "lookahead" and config.get("objective") == "P":
            _, future_actions = self._life_future_actions(
                now,
                visited,
            )

            if not future_actions:
                return (
                    select_lookahead(
                        self,
                        now,
                        visited,
                        config,
                        expected_yield=True,
                    )
                    if self._life_lookahead_actions(
                        now,
                        visited,
                        expected_yield=True,
                    )
                    else None
                )

        if "recovery_options" in config:
            _, planned_actions = self._life_future_actions(now, visited)

            if not planned_actions:
                epoch, recovery_actions = recovery_future_actions(self, now, visited)

                if recovery_actions and epoch <= now + 1e-9:
                    config["recovery_active"] = True
                    return recovery_actions[0]

        return None

    if policy == "greedy":
        return select_greedy_reference(actions, config)

    if policy == "random":
        return select_random_reference(actions, config)

    if policy == "slsqp":
        return select_slsqp_target(actions, config, visited)

    return select_lookahead(self, now, visited, config)
