"""Unit tests for LIFE scheduling algorithms."""

import unittest

from types import SimpleNamespace
from unittest.mock import Mock, patch

import astropy.units as u
from scipy.interpolate import PchipInterpolator

from EXOSIMS.Completeness.LIFECompleteness import LIFECompleteness
from EXOSIMS.SurveySimulation.LIFESurveySimulation import LIFESurveySimulation
from EXOSIMS.util import LIFEScheduling as scheduling
from EXOSIMS.util.LIFEScheduling import life_fixed_epsilon_times

import numpy as np

from EXOSIMS.util.LIFEScheduling import (
    allocate_ayo,
    allocate_greedy,
    allocate_windowed_greedy,
    windows_from_keepout,
    exact_joint_probability,
    mission_reward,
    smooth_joint_probability,
    linearj_joint_probability_choice,
    allocate_linearj_flexible,
    pack_window_order,
)


class TestLinearJJointProbability(unittest.TestCase):

    def test_previously_covered_universes(self):
        candidates = np.array([1, 2])

        masks = np.array(
            [
                [1, 1, 1, 1, 0, 0],
                [0, 0, 0, 0, 1, 1],
            ],
            dtype=bool,
        )

        covered = np.array([1, 1, 1, 0, 0, 0], dtype=bool)

        selected = linearj_joint_probability_choice(
            candidates,
            masks,
            covered,
            False,
            np.random.default_rng(42),
        )

        self.assertEqual(selected, 2)

    def test_two_step_joint_probability(self):
        candidates = np.array([0, 1, 2])

        masks = np.array(
            [
                [1, 1, 1, 1, 0, 0],
                [1, 1, 0, 0, 1, 0],
                [0, 0, 1, 1, 0, 1],
            ],
            dtype=bool,
        )

        selected = linearj_joint_probability_choice(
            candidates,
            masks,
            np.zeros(6, dtype=bool),
            False,
            np.random.default_rng(42),
        )

        self.assertIn(selected, [1, 2])


class TestLinearJFlexible(unittest.TestCase):

    def test_mission_probability(self):
        reference = np.ones(3)

        windows = [
            np.array([[0.0, 1.0]]),
            np.array([[1.0, 2.0]]),
            np.array([[1.0, 2.0]]),
        ]

        matrices = [
            np.array([[1], [1], [1], [np.inf], [np.inf], [np.inf]]),
            np.array([[1], [1], [1], [1], [np.inf], [np.inf]]),
            np.array([[np.inf], [np.inf], [np.inf], [np.inf], [1], [1]]),
        ]

        _, visits, records, allocation = allocate_linearj_flexible(
            reference,
            windows,
            matrices,
            2.0,
            0.0,
            1.0,
            1.0,
            "P",
        )

        self.assertEqual([v.star for v in visits], [0, 2])

        self.assertAlmostEqual(records[-1]["mission_probability"], 5.0 / 6.0)

        self.assertAlmostEqual(allocation.sum(), 2.0)

    def test_expected_yield(self):
        reference = np.ones(3)

        windows = [
            np.array([[0.0, 1.0]]),
            np.array([[1.0, 2.0]]),
            np.array([[1.0, 2.0]]),
        ]

        matrices = [
            np.array([[1], [1], [1], [np.inf], [np.inf], [np.inf]]),
            np.array([[1], [1], [1], [1], [np.inf], [np.inf]]),
            np.array([[np.inf], [np.inf], [np.inf], [np.inf], [1], [1]]),
        ]

        _, visits, records, allocation = allocate_linearj_flexible(
            reference,
            windows,
            matrices,
            2.0,
            0.0,
            1.0,
            1.0,
            "E",
        )

        self.assertEqual([v.star for v in visits], [0, 1])

        self.assertAlmostEqual(
            sum(r["expected_yield"] for r in records),
            7.0 / 6.0,
        )


class TestLIFEScheduling(unittest.TestCase):

    def test_mission_objectives(self):
        a = np.array([1, 1, 0, 0, 0])
        b = np.array([1, 1, 0, 0, 0])
        c = np.array([0, 0, 1, 1, 0])

        self.assertAlmostEqual(mission_reward(a + b, "E"), 0.8)
        self.assertAlmostEqual(mission_reward(a + c, "E"), 0.8)

        self.assertAlmostEqual(mission_reward(a + b, "P"), 0.4)
        self.assertAlmostEqual(mission_reward(a + c, "P"), 0.8)

    def test_marginal_rewards(self):
        covered = np.array([True, True, False, False, False])

        b = np.array([1, 1, 0, 0, 0])
        c = np.array([0, 0, 1, 1, 0])

        self.assertAlmostEqual(mission_reward(b, "E", covered), 0.4)
        self.assertAlmostEqual(mission_reward(c, "E", covered), 0.4)

        self.assertAlmostEqual(mission_reward(b, "P", covered), 0.0)
        self.assertAlmostEqual(mission_reward(c, "P", covered), 0.4)

    def test_zero_and_multiple_detections(self):
        self.assertEqual(mission_reward(np.zeros(5, dtype=int), "P"), 0.0)

        counts = np.array([3, 2, 0, 0, 0])

        self.assertAlmostEqual(mission_reward(counts, "E"), 1.0)
        self.assertAlmostEqual(mission_reward(counts, "P"), 0.4)

    def test_invalid_inputs(self):
        for counts in (
            np.array([]),
            np.array([-1, 0]),
            np.array([[1, 0]]),
            np.array([np.nan, 0]),
        ):
            with self.subTest(counts=counts):
                with self.assertRaises(ValueError):
                    mission_reward(counts)

        with self.assertRaises(ValueError):
            mission_reward([1, 0], "invalid")

        with self.assertRaises(ValueError):
            mission_reward([1, 0], "P", [True])


class TestLIFEGreedy(unittest.TestCase):

    def test_distinct_E_and_P_allocations(self):
        matrices = [
            np.array([[1], [1], [np.inf], [np.inf]]),
            np.array([[1], [1], [np.inf], [np.inf]]),
            np.array([[np.inf], [np.inf], [1], [1]]),
        ]

        e = allocate_greedy(matrices, 2.0, "E")
        p = allocate_greedy(matrices, 2.0, "P")

        np.testing.assert_array_equal(e, [1, 1, 0])
        np.testing.assert_array_equal(p, [1, 0, 1])

    def test_incremental_exposure_and_E_fallback(self):
        matrices = [
            np.array([[1, 2], [np.inf, np.inf]]),
            np.array([[np.inf], [1]]),
        ]

        allocation = allocate_greedy(matrices, 3.0, "P")

        np.testing.assert_array_equal(allocation, [2, 1])

    def test_overhead_charged_only_once(self):
        matrices = [
            np.array([[1, 2], [np.inf, np.inf]]),
            np.array([[np.inf], [1]]),
        ]

        allocation = allocate_greedy(
            matrices,
            5.5,
            "P",
            overhead=0.5,
            multiplier=1.5,
        )

        np.testing.assert_array_equal(allocation, [2, 1])

    def test_original_star_ID_tie_breaking(self):
        matrices = [
            np.array([[1]]),
            np.array([[1]]),
        ]

        allocation = allocate_greedy(
            matrices,
            1.0,
            "E",
            star_ids=[20, 10],
        )

        np.testing.assert_array_equal(allocation, [0, 1])

    def test_cutoff_and_empty_populations(self):
        matrices = [
            np.array([[1, 2]]),
            np.empty((1, 0)),
        ]

        allocation = allocate_greedy(matrices, 10.0, "E", cutoff=1.5)

        np.testing.assert_array_equal(allocation, [1, 0])

        allocation = allocate_greedy(matrices, 0.0, "E")
        np.testing.assert_array_equal(allocation, [0, 0])

    def test_invalid_population(self):
        with self.assertRaises(ValueError):
            allocate_greedy(
                [np.ones((2, 1)), np.ones((3, 1))],
                10.0,
            )

        with self.assertRaises(ValueError):
            allocate_greedy([np.array([[0]])], 10.0)


class TestLIFEJointProbability(unittest.TestCase):

    def test_exact_joint_coverage(self):
        thresholds = np.array(
            [
                [1, 1, np.inf, np.inf],
                [1, 1, np.inf, np.inf],
                [np.inf, np.inf, 1, 1],
            ]
        )

        self.assertEqual(
            exact_joint_probability([1, 1, 0], thresholds),
            0.5,
        )

        self.assertEqual(
            exact_joint_probability([1, 0, 1], thresholds),
            1.0,
        )

    def test_analytical_probability_and_gradient(self):
        thresholds = np.array([[2.0], [2.0]])

        p, gradient, losses = smooth_joint_probability(
            [2.0, 2.0], thresholds, width=1.0
        )

        self.assertAlmostEqual(p, 0.75)

        np.testing.assert_allclose(gradient, [0.75, 0.75])

        np.testing.assert_allclose(losses, [0.25, 0.25])

    def test_gradient_against_finite_differences(self):
        thresholds = np.array(
            [
                [1.0, 2.0, np.inf],
                [1.4, 1.6, 2.5],
                [2.1, np.inf, 1.9],
            ]
        )

        t = np.array([1.2, 1.7, 2.0])
        width = 1.0
        eps = 1e-6

        p, gradient, losses = smooth_joint_probability(t, thresholds, width)

        numerical = np.zeros(t.size)

        for i in range(t.size):
            plus = t.copy()
            minus = t.copy()

            plus[i] += eps
            minus[i] -= eps

            p_plus = smooth_joint_probability(plus, thresholds, width)[0]

            p_minus = smooth_joint_probability(minus, thresholds, width)[0]

            numerical[i] = (p_plus - p_minus) / (2.0 * eps)

            removed = t.copy()
            removed[i] = 0.0

            p_removed = smooth_joint_probability(removed, thresholds, width)[0]

            self.assertAlmostEqual(losses[i], p - p_removed)

        np.testing.assert_allclose(
            gradient,
            numerical,
            rtol=1e-6,
            atol=1e-8,
        )

    def test_saturation_and_zero_survival(self):
        thresholds = np.array([[1.0], [2.0]])

        p, gradient, losses = smooth_joint_probability(
            [3.0, 2.0], thresholds, width=1.0
        )

        self.assertAlmostEqual(p, 1.0)

        np.testing.assert_allclose(gradient, [0.0, 0.0])

        np.testing.assert_allclose(losses, [0.5, 0.0])

        p, gradient, losses = smooth_joint_probability(
            [3.0, 3.0], thresholds, width=1.0
        )

        self.assertAlmostEqual(p, 1.0)

        np.testing.assert_allclose(losses, [0, 0])

    def test_exact_limit_and_empty_populations(self):
        thresholds = np.array(
            [
                [1.0, 2.0, np.inf],
                [np.inf, 0.5, 2.0],
            ]
        )

        t = np.array([1.25, 0.75])

        p, gradient, losses = smooth_joint_probability(t, thresholds, width=0.1)

        self.assertAlmostEqual(p, exact_joint_probability(t, thresholds))

        p, gradient, losses = smooth_joint_probability([0, 0], thresholds, width=1.0)

        self.assertEqual(p, 0.0)
        np.testing.assert_array_equal(gradient, [0, 0])

        p, gradient, losses = smooth_joint_probability([], np.empty((0, 3)), width=1.0)

        self.assertEqual(p, 0.0)
        self.assertEqual(gradient.size, 0)
        self.assertEqual(losses.size, 0)

    def test_invalid_joint_probability_inputs(self):
        for t, thresholds in (
            ([-1], [[1]]),
            ([1], [[0]]),
            ([1], [[np.nan]]),
            ([1], [[-np.inf]]),
            ([1], [[1], [2]]),
            ([1], np.empty((1, 0))),
        ):
            with self.subTest(t=t, thresholds=thresholds):
                with self.assertRaises(ValueError):
                    exact_joint_probability(t, thresholds)

        for width in (0, -1, np.inf, np.nan):
            with self.subTest(width=width):
                with self.assertRaises(ValueError):
                    smooth_joint_probability([1], [[1]], width)


class TestLIFEAYO(unittest.TestCase):

    @staticmethod
    def make_inputs(thresholds):
        """Build aligned single-planet completeness curves."""
        from scipy.interpolate import PchipInterpolator

        edges = np.linspace(0.0, 3.0, 13)

        curves = []
        options = []

        for row in thresholds:
            times = np.sort(row[np.isfinite(row)])

            rewards = np.arange(1, times.size + 1) / row.size

            cumulative = np.searchsorted(times, edges, side="right") / row.size

            curves.append(
                PchipInterpolator(
                    edges * 86400.0,
                    cumulative,
                    extrapolate=False,
                )
            )

            options.append((times, rewards, rewards / times))

        return curves, options

    def test_ayo_joint_probability_sacrifice(self):
        """Sacrifice redundant rather than complementary targets."""
        thresholds = np.array(
            [
                [np.inf, np.inf, 1.1, 1.1],
                [1.1, 1.1, np.inf, np.inf],
                [1.1, 1.1, np.inf, np.inf],
            ]
        )

        curves, options = self.make_inputs(thresholds)

        e = allocate_ayo(
            curves,
            options,
            budget=2.7,
            overhead=0.05,
            multiplier=1.0,
        )

        p = allocate_ayo(
            curves,
            options,
            budget=2.7,
            overhead=0.05,
            multiplier=1.0,
            objective="P",
            thresholds=thresholds,
        )

        self.assertEqual(np.count_nonzero(e), 2)

        self.assertEqual(np.count_nonzero(p), 2)

        self.assertAlmostEqual(
            exact_joint_probability(e, thresholds),
            0.5,
        )

        self.assertAlmostEqual(
            exact_joint_probability(p, thresholds),
            1.0,
        )

        self.assertGreater(p[0], 0)

        for allocation in (e, p):
            charged = np.sum(allocation) + 0.05 * np.count_nonzero(allocation)

            self.assertLessEqual(charged, 2.7 + 1e-9)

    def test_ayo_expected_yield_fallback(self):
        """Extend exposures without reducing joint probability."""
        for thresholds, expected_probability in (
            (np.array([[1.1, 1.1]]), 1.0),
            (np.array([[1.1, np.inf]]), 0.5),
        ):
            with self.subTest(probability=expected_probability):
                curves, options = self.make_inputs(thresholds)

                times = np.array([1.1, 2.0])

                rewards = np.array(
                    [
                        expected_probability,
                        2.0 * expected_probability,
                    ]
                )

                options[0] = (
                    times,
                    rewards,
                    rewards / times,
                )

                allocation = allocate_ayo(
                    curves,
                    options,
                    budget=2.4,
                    overhead=0.1,
                    multiplier=1.0,
                    objective="P",
                    thresholds=thresholds,
                )

                self.assertAlmostEqual(allocation[0], 2.0)

                self.assertAlmostEqual(
                    exact_joint_probability(allocation, thresholds),
                    expected_probability,
                )

                charged = np.sum(allocation) + 0.1 * np.count_nonzero(allocation)

                self.assertLessEqual(charged, 2.4)

    def test_ayo_gradient_plateau(self):
        """Do not terminate before reachable detection thresholds."""
        thresholds = np.array([[0.25, 2.0]])

        curves, options = self.make_inputs(thresholds)

        for objective in ("E", "P"):
            for budget, expected_probability in (
                (3.4, 1.0),
                (1.4, 0.5),
            ):
                with self.subTest(
                    objective=objective,
                    budget=budget,
                ):
                    allocation = allocate_ayo(
                        curves,
                        options,
                        budget=budget,
                        overhead=0.1,
                        multiplier=1.5,
                        objective=objective,
                        thresholds=(thresholds if objective == "P" else None),
                    )

                    self.assertAlmostEqual(
                        exact_joint_probability(allocation, thresholds),
                        expected_probability,
                    )

                    charged = 1.5 * allocation.sum() + 0.1 * np.count_nonzero(
                        allocation
                    )

                    self.assertLessEqual(charged, budget + 1e-9)

    def test_ayo_probability_empty_population(self):
        thresholds = np.full((3, 4), np.inf)

        curves, options = self.make_inputs(thresholds)

        allocation = allocate_ayo(
            curves,
            options,
            budget=2.0,
            overhead=0.1,
            multiplier=1.0,
            objective="P",
            thresholds=thresholds,
        )

        np.testing.assert_array_equal(allocation, np.zeros(3))

    def test_ayo_probability_overhead_and_multiplier(self):
        thresholds = np.array(
            [
                [1.1, np.inf],
                [np.inf, 1.1],
            ]
        )

        curves, options = self.make_inputs(thresholds)

        allocation = allocate_ayo(
            curves,
            options,
            budget=4.2,
            overhead=0.2,
            multiplier=1.5,
            objective="P",
            thresholds=thresholds,
        )

        charged = 1.5 * np.sum(allocation) + 0.2 * np.count_nonzero(allocation)

        self.assertLessEqual(charged, 4.2 + 1e-9)

        self.assertAlmostEqual(
            exact_joint_probability(allocation, thresholds),
            1.0,
        )

    def test_ayo_probability_invalid_inputs(self):
        thresholds = np.array([[1.0], [2.0]])

        curves, options = self.make_inputs(thresholds)

        with self.assertRaises(ValueError):
            allocate_ayo(
                curves,
                options,
                2.0,
                0.0,
                1.0,
                objective="P",
            )

        with self.assertRaises(ValueError):
            allocate_ayo(
                curves,
                options,
                2.0,
                0.0,
                1.0,
                objective="invalid",
            )


def check_witness(allocation, visits, windows, budget, overhead=0, multiplier=1):
    assert len(visits) == np.count_nonzero(allocation)
    assert len({v.star for v in visits}) == len(visits)
    last = 0
    for v in visits:
        assert v.departure >= last - 1e-10
        assert abs(v.start - (v.departure + overhead)) <= max(
            1e-12, 1e-6 * abs(v.departure + overhead)
        )
        assert abs(v.end - (v.start + multiplier * v.exposure)) <= max(
            1e-12, 1e-6 * abs(v.start + multiplier * v.exposure)
        )
        assert v.exposure == allocation[v.star]
        assert any(
            a <= v.start + 1e-10 and v.end <= b + 1e-10 for a, b in windows[v.star]
        )
        last = v.end
    assert last <= budget + 1e-10


class TestLIFEWindowedScheduling(unittest.TestCase):
    """Regression tests for visibility-constrained LIFE scheduling."""

    def test_competing_windows_and_later_insertion(self):
        # A is most efficient, but B cannot share its 4-hour window.
        # C can be placed in a later window instead.
        matrices = [np.full((4, 1), 4.0), np.full((3, 1), 3.0), np.full((2, 1), 2.0)]
        # Aligned planning universe count.
        matrices[1] = np.r_[matrices[1], [[np.inf]]]
        matrices[2] = np.r_[matrices[2], [[np.inf], [np.inf]]]
        windows = [[(0, 4)], [(0, 4)], [(6, 10)]]
        a, v = allocate_windowed_greedy(matrices, windows, 10)
        # Tied efficiency: larger gain wins, as in original aHGS.
        np.testing.assert_array_equal(a, [4, 0, 2])
        check_witness(a, v, windows, 10)

    def test_extension_is_one_visit_and_repacking_shifts_other_star(self):
        matrices = [np.array([[1, 3], [1, 3]]), np.array([[2], [2]])]
        windows = [[(0, 5)], [(0, 5)]]
        a, v = allocate_windowed_greedy(matrices, windows, 5)
        np.testing.assert_array_equal(a, [3, 2])
        check_witness(a, v, windows, 5)

    def test_p_coverage_and_fallback(self):
        matrices = [
            np.array([[1, 2], [np.inf, np.inf]]),
            np.array([[1], [np.inf]]),
            np.array([[np.inf], [1]]),
        ]
        windows = [[(0, 3)]] * 3
        a, v = allocate_windowed_greedy(matrices, windows, 3, "P")
        np.testing.assert_array_equal(a, [2, 0, 1])
        check_witness(a, v, windows, 3)

    def test_overhead_multiplier_and_cutoff(self):
        matrices = [np.array([[2, 3]]), np.array([[1]])]
        windows = [[(1, 5)], [(6, 9)]]
        a, v = allocate_windowed_greedy(
            matrices, windows, 9, overhead=1, multiplier=2, cutoff=2
        )
        np.testing.assert_array_equal(a, [2, 1])
        check_witness(a, v, windows, 9, 1, 2)

    def test_keepout_conversion(self):
        w = windows_from_keepout(
            np.arange(7.0), np.array([[1, 1, 0, 1, 1, 0, 1]], dtype=bool), margin=0.01
        )
        np.testing.assert_allclose(w[0], [[0, 0.99], [3.01, 3.99]])

    def test_randomized_feasible_witnesses(self):
        rng = np.random.default_rng(42)
        for objective in ["E", "P"]:
            for _ in range(100):
                matrices = rng.integers(1, 9, (6, 8, 3)).astype(float)
                windows = [
                    [(int(s), int(s + 4)), (int(s + 6), int(s + 10))]
                    for s in rng.integers(0, 5, 6)
                ]
                a, v = allocate_windowed_greedy(
                    matrices, windows, 15, objective, overhead=1, multiplier=1.5
                )
                check_witness(a, v, windows, 15, 1, 1.5)

    def test_insert_urgent_star_before_existing_late_visit(self):
        matrices = [np.array([[2, 2], [2, 2]]), np.array([[2], [np.inf]])]
        windows = [[(6, 10)], [(0, 2)]]
        a, v = allocate_windowed_greedy(matrices, windows, 10)
        np.testing.assert_array_equal(a, [2, 2])
        assert [x.star for x in v] == [1, 0]
        check_witness(a, v, windows, 10)

    def test_original_ahgs_parity_with_unrestricted_visibility(self):
        rng = np.random.default_rng(31)
        for objective in ["E", "P"]:
            for _ in range(50):
                matrices = rng.integers(1, 9, (6, 8, 3)).astype(float)
                budget = 15
                windows = [[(0, budget)]] * len(matrices)
                expected = allocate_greedy(
                    matrices, budget, objective, overhead=1, multiplier=1.5
                )
                a, v = allocate_windowed_greedy(
                    matrices, windows, budget, objective, overhead=1, multiplier=1.5
                )
                np.testing.assert_array_equal(a, expected)
                check_witness(a, v, windows, budget, 1, 1.5)

    def test_windowed_ayo_and_slsqp_witness_E(self):
        """Verify feasible AYO and SLSQP schedules for expected yield."""
        self._check_windowed_ayo_and_slsqp_witness("E")

    def test_windowed_ayo_and_slsqp_witness_P(self):
        """Verify feasible AYO and SLSQP schedules for joint probability."""
        self._check_windowed_ayo_and_slsqp_witness("P")

    def _check_windowed_ayo_and_slsqp_witness(self, objective):
        from scipy.interpolate import PchipInterpolator
        from EXOSIMS.util.LIFEScheduling import (
            repair_window_seed,
            refine_windowed_slsqp,
            exact_window_score,
        )

        matrices = [
            np.array([[1.0, 2.0], [1.0, 3.0], [np.inf, np.inf]]),
            np.array([[1.0, 2.0], [np.inf, np.inf], [1.0, 3.0]]),
            np.array([[np.inf], [2.0], [1.0]]),
        ]
        windows = [
            np.array([[0.0, 3.0]]),
            np.array([[0.0, 3.0]]),
            np.array([[5.0, 8.0]]),
        ]
        thresholds = np.stack([m.min(axis=1) for m in matrices])
        x = np.linspace(0, 6, 61)
        e_curves = [
            PchipInterpolator(x * 86400.0, [np.count_nonzero(m <= t) / 3 for t in x])
            for m in matrices
        ]
        p_curves = [
            PchipInterpolator(x * 86400.0, [(r <= t).mean() for t in x])
            for r in thresholds
        ]
        options = []
        for m in matrices:
            ts = np.unique(m[np.isfinite(m)])
            rewards = np.array([np.count_nonzero(m <= t) / 3 for t in ts])
            options.append((ts, rewards, rewards / (0.2 + 1.5 * ts)))
        a, v = allocate_ayo(
            e_curves if objective == "E" else p_curves,
            options,
            8.0,
            0.2,
            1.5,
            objective=objective,
            thresholds=thresholds,
            windows=windows,
        )
        check_witness(a, v, windows, 8.0, 0.2, 1.5)
        assert np.any(a > 0)
        seed, order = repair_window_seed(
            np.array([2.0, 2.0, 1.0]),
            matrices,
            windows,
            8.0,
            0.2,
            1.5,
            6.0,
            objective,
            thresholds,
        )
        a, v, records = refine_windowed_slsqp(
            seed,
            order,
            matrices,
            e_curves,
            windows,
            8.0,
            0.2,
            1.5,
            6.0,
            objective,
            thresholds,
        )
        check_witness(a, v, windows, 8.0, 0.2, 1.5)
        assert records
        assert exact_window_score(
            a, matrices, objective, thresholds
        ) >= exact_window_score(seed, matrices, objective, thresholds)

    def test_windowed_ayo_empty_windows(self):
        from scipy.interpolate import PchipInterpolator

        c = PchipInterpolator([0.0, 86400.0, 172800.0], [0.0, 1.0, 1.0])
        a, v = allocate_ayo(
            [c],
            [(np.array([1.0]), np.array([1.0]), np.array([1.0]))],
            2.0,
            0.0,
            1.0,
            windows=[np.empty((0, 2))],
        )
        np.testing.assert_array_equal(a, [0.0])
        assert v == ()

    def test_ordered_window_caps_saturated_boundary_roundoff(self):
        from EXOSIMS.util.LIFEScheduling import (
            ordered_window_caps,
            pack_window_order,
        )

        overhead = 0.3
        multiplier = 1.5
        budget = 10.0

        start = 4.292989599556912
        exposure = 3.4898664650062257
        end = start + multiplier * exposure

        windows = [
            np.array([[0.0, 4.0]]),
            np.array([[start, end]]),
        ]

        t = np.array([1.0, exposure])
        order = [0, 1]

        assert (
            pack_window_order(t, order, windows, budget, overhead, multiplier)
            is not None
        )

        caps = ordered_window_caps(
            t, order, windows, budget, overhead, multiplier, cutoff=10.0
        )

        candidate = t.copy()
        candidate[0] = 2.0

        assert (
            pack_window_order(candidate, order, windows, budget, overhead, multiplier)
            is not None
        )

        assert caps[0] >= candidate[0]
        assert abs(caps[1] - (exposure)) <= max(1e-12, 1e-6 * abs(exposure))

    def test_saturated_probability_secondary_acceptance(self):
        from EXOSIMS.util.LIFEScheduling import (
            accept_saturated_probability_secondary,
            exact_window_score,
        )

        matrices = [
            np.array([[1.0, np.inf], [1.0, np.inf]]),
            np.array([[1.0, 2.0], [np.inf, np.inf]]),
            np.array([[np.inf, np.inf], [1.0, 2.0]]),
            np.array([[1.0, 1.0], [1.0, 1.0]]),
        ]

        thresholds = np.stack([m.min(axis=1) for m in matrices])

        primary = np.array([1.0, 0.0, 0.0, 0.0])
        improved = np.array([0.0, 0.0, 0.0, 1.0])
        equal = primary.copy()
        lower_p = np.array([0.0, 2.0, 0.0, 0.0])
        unsaturated = np.array([0.0, 1.0, 0.0, 0.0])

        assert exact_window_score(primary, matrices, "P", thresholds) == (1.0, 1.0)

        assert exact_window_score(improved, matrices, "P", thresholds) == (1.0, 2.0)

        assert accept_saturated_probability_secondary(
            primary, improved, matrices, thresholds
        )

        assert not accept_saturated_probability_secondary(
            primary, equal, matrices, thresholds
        )

        assert not accept_saturated_probability_secondary(
            primary, lower_p, matrices, thresholds
        )

        assert not accept_saturated_probability_secondary(
            unsaturated, improved, matrices, thresholds
        )


def _make_slsqp_test_sim():
    sim = LIFESurveySimulation.__new__(LIFESurveySimulation)
    mode = {"timeMultiplier": 1.0, "syst": {"ohTime": 0.1 * u.day}}
    sim.TargetList = SimpleNamespace(
        nStars=2, filter_mode=mode, int_tmin=np.ones(2) * u.day
    )
    sim.Observatory = SimpleNamespace(settlingTime=0 * u.day)
    sim.OpticalSystem = SimpleNamespace(intCutoff=3 * u.day)
    thresholds = np.array([[0.5, np.inf], [np.inf, 0.5]])
    sim.Completeness = Mock()
    sim.Completeness._fit_detection_curves.side_effect = (
        LIFECompleteness._fit_detection_curves
    )
    sim.Completeness.get_ppop_detection_times.side_effect = (
        lambda TL, i, mode: thresholds[i, :, None] * u.day
    )
    return sim, mode, thresholds


class TestLIFEBILPTimeout(unittest.TestCase):

    def test_life_bilp_feasible_incumbent(self):
        sim, mode, thresholds = _make_slsqp_test_sim()
        real = scheduling.pywraplp.Solver

        # Run a real CBC solve, then simulate the FEASIBLE return code. This
        # tests acceptance/verification independently of machine-dependent timeouts.
        class Proxy:
            def __init__(self, *args):
                self.inner = real(*args)

            def __getattr__(self, name):
                return getattr(self.inner, name)

            def Solve(self):
                assert self.inner.Solve() == real.OPTIMAL
                return real.FEASIBLE

        for name in (
            "CBC_MIXED_INTEGER_PROGRAMMING",
            "OPTIMAL",
            "FEASIBLE",
            "INFEASIBLE",
            "UNBOUNDED",
            "ABNORMAL",
            "NOT_SOLVED",
        ):
            setattr(Proxy, name, getattr(real, name))
        self.enterContext(patch.object(scheduling.pywraplp, "Solver", Proxy))
        t = sim.initialize_life_bilp(
            2.2 * u.day, mode, objective="P", thresholds=thresholds
        )
        assert scheduling.exact_joint_probability(t.to_value(u.day), thresholds) == 1.0
        row = sim._life_bilp_diagnostics[-1]
        assert row["status"] == "FEASIBLE" and row["incumbent"] == 1.0
        assert row["absolute_gap"] == 0.0
        assert row["solve_seconds"] >= 0 and row["solve_cpu_seconds"] >= 0

    def test_life_bilp_initialization_stops_at_exact_probability_upper_bound(self):
        sim, mode, thresholds = _make_slsqp_test_sim()
        t = sim.initialize_life_slsqp(
            2.2 * u.day, mode, n_bins=100, objective="P", thresholds=thresholds
        )
        assert scheduling.exact_joint_probability(t.to_value(u.day), thresholds) == 1.0
        info = sim._life_slsqp_initialization
        assert info["termination"] == "probability_saturated"
        assert len(info["bilp_calls"]) == 1
        assert info["initialization_limit_seconds"] == 300.0
        assert sim._life_bilp_deadline is None

    def test_life_bilp_deadline_rejects_new_solver(self):
        sim, mode, thresholds = _make_slsqp_test_sim()
        sim._life_bilp_deadline = scheduling.perf_counter() - 1.0
        with self.assertRaises(scheduling._LIFEBILPDeadline):
            sim.initialize_life_bilp(
                2.2 * u.day, mode, objective="P", thresholds=thresholds
            )

    def test_life_initialization_retains_fixed_seed_when_search_deadline_reached(self):
        sim, mode, thresholds = _make_slsqp_test_sim()
        sim.TargetList.int_tmin = np.array([1.0, 0.01]) * u.day

        def deadline(*args, **kwargs):
            raise scheduling._LIFEBILPDeadline("test")

        self.enterContext(
            patch.object(scheduling, "life_fixed_epsilon_times", deadline)
        )
        t = sim.initialize_life_slsqp(
            2.2 * u.day, mode, n_bins=100, objective="P", thresholds=thresholds
        )
        assert scheduling.exact_joint_probability(t.to_value(u.day), thresholds) == 0.5
        assert sim._life_slsqp_initialization["termination"] == "time_budget"
        assert sim._life_slsqp_initialization["selected_seed"] == "fixed_time"

    def test_life_p_fixed_epsilon_solver_has_individual_time_limit(self):
        sim, mode, thresholds = _make_slsqp_test_sim()
        sim.initialize_life_bilp(
            2.2 * u.day,
            mode,
            objective="P",
            thresholds=thresholds,
            reference_times=np.ones(2) * u.day,
        )
        assert sim._life_bilp_diagnostics[-1]["time_limit_seconds"] == 15.0
        sim.initialize_life_bilp(
            2.2 * u.day, mode, objective="P", thresholds=thresholds
        )
        assert sim._life_bilp_diagnostics[-1]["time_limit_seconds"] == 300.0

    def test_life_p_epsilon_search_starts_inside_interval(self):
        sim, mode, thresholds = _make_slsqp_test_sim()
        sim.TargetList.int_tmin = np.array([1.0, 0.01]) * u.day
        real = scheduling.life_fixed_epsilon_times
        trials = []

        def capture(curves, epsilon):
            trials.append(epsilon)
            return real(curves, epsilon)

        self.enterContext(patch.object(scheduling, "life_fixed_epsilon_times", capture))
        t = sim.initialize_life_slsqp(
            2.2 * u.day, mode, n_bins=100, objective="P", thresholds=thresholds
        )
        info = sim._life_slsqp_initialization
        assert trials and 0.0 < trials[0] < info["epsilon_max_per_day"]
        assert info["fixed_epsilon_p_solve_limit_seconds"] == 15.0
        assert scheduling.exact_joint_probability(t.to_value(u.day), thresholds) >= 0.5
        for row in info["bilp_calls"]:
            if row["stage"] == "fixed_epsilon":
                assert row["time_limit_seconds"] <= 15.0


class TestLIFESLSQPInitialization(unittest.TestCase):

    def test_fixed_epsilon_inverse_and_plateau(self):
        curve = PchipInterpolator(
            np.array([0.0, 1.0, 2.0, 3.0]) * 86400,
            [0.0, 0.5, 1.0, 1.0],
            extrapolate=False,
        )
        assert np.isclose(life_fixed_epsilon_times([curve], 0.0)[0], 2.0)
        assert life_fixed_epsilon_times([curve], 10.0)[0] == 0.0
        t = life_fixed_epsilon_times([curve], 0.25)[0]
        assert 1.0 < t < 2.0
        assert np.isclose(curve.derivative()(t * 86400) * 86400, 0.25)

    def test_two_stage_seed_improves_empty_fixed_time_for_E_and_P(self):
        sim = LIFESurveySimulation.__new__(LIFESurveySimulation)
        mode = {"timeMultiplier": 1.0, "syst": {"ohTime": 0.1 * u.day}}
        sim.TargetList = SimpleNamespace(
            nStars=3, filter_mode=mode, int_tmin=np.full(3, 0.01) * u.day
        )
        sim.Observatory = SimpleNamespace(settlingTime=0.0 * u.day)
        sim.OpticalSystem = SimpleNamespace(intCutoff=3.0 * u.day)
        arrays = [
            np.array([[0.4], [0.8], [np.inf], [np.inf]]),
            np.array([[np.inf], [np.inf], [0.4], [0.8]]),
            np.array([[2.8], [np.inf], [np.inf], [np.inf]]),
        ]
        comp = sim.Completeness = Mock()
        comp._fit_detection_curves.side_effect = LIFECompleteness._fit_detection_curves
        comp.get_ppop_detection_times.side_effect = (
            lambda TL, i, mode: arrays[i] * u.day
        )

        def stats(t, TL, indices, mode, *, continuous):
            assert not continuous
            return {
                "expected_detections": np.array(
                    [
                        np.sum(arrays[i] <= ti) / 4
                        for ti, i in zip(t.to_value(u.day), indices)
                    ]
                )
            }

        comp.get_ppop_detection_statistics.side_effect = stats
        thresholds = np.stack([a[:, 0] for a in arrays])
        budget = 2.1 * u.day
        for objective in ("E", "P"):
            kw = dict(
                objective=objective, thresholds=thresholds if objective == "P" else None
            )
            fixed = sim.initialize_life_bilp(budget, mode, **kw)
            assert not np.any(fixed.value)
            chosen = sim.initialize_life_slsqp(budget, mode, n_bins=100, **kw)
            t = chosen.to_value(u.day)
            assert t.sum() + 0.1 * np.count_nonzero(t) <= 2.1 + 1e-10
            assert sim._life_slsqp_initialization["selected_seed"] == "fixed_epsilon"
            assert sim._life_slsqp_initialization["selected_reward"] > 0
            if objective == "P":
                assert exact_joint_probability(t, thresholds) > 0


class TestLIFESLSQPContinuous(unittest.TestCase):

    def test_slsqp_all_targets_active_overhead_and_upstream_defaults(self):
        sim = LIFESurveySimulation.__new__(LIFESurveySimulation)
        mode = {"timeMultiplier": 2.0, "syst": {"ohTime": 0.125 * u.day}}
        sim.TargetList = SimpleNamespace(nStars=3, filter_mode=mode)
        sim.OpticalSystem = SimpleNamespace(intCutoff=10 * u.day)
        sim.Observatory = SimpleNamespace(settlingTime=0.125 * u.day)
        sim.initialize_life_slsqp = Mock(return_value=np.array([1.0, 1.0, 0.0]) * u.day)
        sim.Completeness = Mock()
        sim.Completeness._continuous_completeness_config = None
        weights = np.array([1.0, 2.0, 10.0])

        def statistics(times, TL, indices, mode, *, continuous):
            days = times.to_value(u.day)
            return {
                "expected_detections": weights[indices] * (1 - np.exp(-days)),
                "d_expected_detections_dt": weights[indices] * np.exp(-days) / u.day,
            }

        sim.Completeness.get_ppop_detection_statistics.side_effect = statistics

        def fake_minimize(fun, x0, **kwargs):
            np.testing.assert_array_equal(x0, [1.0, 1.0, 0.0])
            assert len(kwargs["bounds"]) == 3
            assert kwargs["options"] == {"maxiter": 60, "ftol": 1e-3}
            assert kwargs["method"] == "SLSQP"
            _, gradient = fun(np.array([1.0, 1.0, 0.0]))
            assert gradient[2] == 0
            assert gradient[0] < 0
            constraint = kwargs["constraints"]["fun"]
            np.testing.assert_allclose(constraint(np.array([1.0, 1.0, 0.0])), 2.0)
            np.testing.assert_allclose(constraint(np.array([2.0, 0.0, 0.0])), 2.25)
            np.testing.assert_allclose(constraint(np.array([1.0, 1.0, 1.0])), -0.25)
            np.testing.assert_array_equal(
                kwargs["constraints"]["jac"](x0), [-2.0, -2.0, -2.0]
            )
            # Verify a feasible optimizer output can include a formerly unselected target.
            return SimpleNamespace(
                success=True, x=np.array([0.0, 1.0, 2.0]), nit=1, message="test"
            )

        self.enterContext(patch.object(scheduling, "minimize", fake_minimize))
        result = sim.optimize_life_expected_yield(6.5 * u.day, mode)
        np.testing.assert_array_equal(result.to_value(u.day), [0.0, 1.0, 2.0])
        assert sim._life_slsqp_optimization["n_variables"] == 3


class TestLinearJRevisits(unittest.TestCase):
    """Check independent information accumulation and marginal mission rewards."""

    def test_quadrature_and_unique_planets(self):
        previous = np.array([0.0, 16.0, 25.0])
        total, new = scheduling.cumulative_detection(previous, [9.0, 9.0, 4.0], 5.0)
        np.testing.assert_array_equal(total, [9.0, 25.0, 29.0])
        np.testing.assert_array_equal(new, [False, True, False])
        np.testing.assert_array_equal(previous, [0.0, 16.0, 25.0])

    def test_repeated_visit_rewards_and_budget(self):
        for objective in ("E", "P"):
            with self.subTest(objective=objective):
                _, visits, records, allocation = scheduling.allocate_linearj_revisits(
                    np.array([1.0]),
                    [np.array([[0.0, 6.0]])],
                    [np.array([[2.0, 3.0], [2.0, np.inf]])],
                    6.0,
                    0.25,
                    1.0,
                    1.0,
                    information=lambda i, start, exposure: np.array(
                        [[13.0, 9.0], [13.0, 0.0]]
                    ),
                    snr=5.0,
                    max_visits=4,
                    revisit_delay=0.25,
                    objective=objective,
                )
                self.assertEqual([v.star for v in visits], [0, 0, 0])
                np.testing.assert_allclose(allocation, [3.0])
                np.testing.assert_allclose(
                    [r["expected_yield"] for r in records], [0.0, 1.0, 0.5]
                )
                np.testing.assert_allclose(
                    [r["marginal_probability"] for r in records], [0.0, 1.0, 0.0]
                )
                self.assertTrue(
                    all(
                        b.departure >= a.end + 0.25 - 1e-10
                        for a, b in zip(visits, visits[1:])
                    )
                )
                self.assertLessEqual(visits[-1].end, 6.0)

    def test_joint_probability_with_repeated_planet(self):
        _, visits, records, _ = scheduling.allocate_linearj_revisits(
            np.ones(2),
            [np.array([[0.0, 1.0], [2.0, 3.0]]), np.array([[1.0, 2.0]])],
            [np.ones((2, 1)), np.ones((2, 1))],
            3.0,
            0.0,
            1.0,
            1.0,
            information=lambda i, start, exposure: (
                np.array([[30.0], [0.0]]) if i == 0 else np.array([[0.0], [30.0]])
            ),
            snr=5.0,
            max_visits=3,
            objective="P",
        )
        self.assertEqual([v.star for v in visits], [0, 1])
        self.assertEqual(records[-1]["mission_probability"], 1.0)

    def test_planning_orbit_keeps_planet_identity(self):
        """A quarter-period face-on circular orbit rotates by 90 degrees."""
        from EXOSIMS.util.LIFEScheduling import planning_orbital_positions

        system = {
            "e": np.array([0.0, 0.0]),
            "nu": np.array([0.0, 0.0]) * u.rad,
            "Porb": np.array([4.0, 8.0]) * u.day,
            "a": np.array([1.0, 2.0]) * u.AU,
            "w": np.zeros(2) * u.rad,
            "O": np.zeros(2) * u.rad,
            "I": np.zeros(2) * u.rad,
            "star_distance": np.ones(2) * u.pc,
            "planet_sky_positions": np.array([[1.0, 0.0], [2.0, 0.0]]) * u.arcsec,
        }
        positions = planning_orbital_positions(system, 1.0).to_value(u.arcsec)
        np.testing.assert_allclose(
            positions, [[0.0, 1.0], [np.sqrt(2), np.sqrt(2)]], atol=1e-12
        )
        np.testing.assert_array_equal(
            system["planet_sky_positions"].value, [[1.0, 0.0], [2.0, 0.0]]
        )

    def test_batched_planning_information_matches_reference(self):
        """Verify native optical equivalence without remote catalog downloads."""
        from EXOSIMS.Observatory.LIFEObservatory import LIFEObservatory
        from EXOSIMS.OpticalSystem.LIFEOpticalSystem import LIFEOpticalSystem
        from EXOSIMS.PlanetPhysicalModel.LIFEPlanetPhysicalModel import (
            LIFEPlanetPhysicalModel,
        )
        from EXOSIMS.TargetList.LIFETargetList import LIFETargetList
        from EXOSIMS.ZodiacalLight.LIFEZodiacalLight import LIFEZodiacalLight
        from scipy.interpolate import LinearNDInterpolator

        # Only the explicit optical evaluator is needed. Avoid the
        # prototype constructors' unrelated Vega photometry downloads.
        optical = LIFEOpticalSystem.__new__(LIFEOpticalSystem)
        optical.pupilDiam = 3.0 * u.m
        optical.pupilArea = np.pi * optical.pupilDiam**2 / 4
        zodi = LIFEZodiacalLight.__new__(LIFEZodiacalLight)
        zodi.zodi_intens_unit = u.W / (u.m**2 * u.sr * u.um)
        zodi.zodi_intens_unit_photon = u.photon / (u.s * u.m**2 * u.um * u.sr)
        zodi.load_zodi_wavelength_data()
        zodi.load_zodi_spatial_data()
        zodi.zodi_intensity_interp = LinearNDInterpolator(
            zodi.zodi_points.value, zodi.zodi_values.value, fill_value=np.nan
        )
        base_mode = dict(
            SNR=5.0,
            lam=11 * u.um,
            deltaLam=2 * u.um,
            attenuation=0.6,
            inst=dict(
                name="LIFE-spectrometer",
                Rs=33.3,
                QE=lambda wl: np.full(wl.shape, 0.7) / u.photon,
                idark=0.001 / u.s,
                texp=100 * u.s,
                sread=0.1,
            ),
            LIFE_background_method="fourier",
            LIFE_local_zodi_method="analytic",
            LIFE_fov_boundary="circle",
            LIFE_fov_taper="none",
        )
        positions = LIFEObservatory.calculate_collector_positions(
            np.array([0, 60, 120]) * u.deg,
            nulling_baseline=20.0,
            baseline_ratio=6.0,
            nulling_baseline_range=None,
            imaging_baseline_range=None,
        )
        context = dict(
            temperature=288 * u.K,
            position_angle=0 * u.rad,
            nEZ=1.0,
            collector_positions=positions,
            sky_positions=None,
            pixel_solid_angles=None,
            detector_pixels_per_output=3.0,
            rotation_fractions=np.array([0.0, 0.3, 0.7]),
        )
        tl = SimpleNamespace(
            Name=["STAR_A"],
            OpticalSystem=optical,
            ZodiacalLight=zodi,
            Teff=np.array([5772.0]) * u.K,
            radius=np.array([1.0]) * u.solRad,
            diameter=np.array([0.0009301]) * u.arcsec,
            dist=np.array([10.0]) * u.pc,
            L=np.ones(1),
            life_reference_context=lambda *a: context.copy(),
            blackbody_photon_flux_density=LIFETargetList.blackbody_photon_flux_density,
        )

        def system(count, dust):
            """Construct one synthetic universe in stable planet order.

            Args:
                count (int): Number of planets.
                dust (float): System-level exozodi abundance.

            Returns:
                dict: Physical and orbital arrays.
            """
            return {
                "e": np.linspace(0, 0.1, count),
                "nu": np.linspace(0.2, 0.8, count) * u.rad,
                "Porb": np.linspace(40, 365, count) * u.day,
                "a": np.linspace(0.3, 1, count) * u.AU,
                "w": np.linspace(0.1, 0.3, count) * u.rad,
                "O": np.linspace(0.2, 0.5, count) * u.rad,
                "I": np.linspace(0.1, 0.7, count) * u.rad,
                "star_distance": np.full(count, 10.0) * u.pc,
                "planet_sky_positions": (
                    np.column_stack(
                        (np.linspace(0.03, 0.1, count), np.linspace(0.02, 0.06, count))
                    )
                    * u.arcsec
                ),
                "Tp": np.linspace(250, 330, count) * u.K,
                "Rp": np.linspace(0.8, 1.7, count) * u.earthRad,
                "nEZ": np.full(count, dust),
            }

        systems = [system(2, 3.0), system(0, 0.0), system(1, 0.0), system(2, 7.5)]
        comp = LIFECompleteness.__new__(LIFECompleteness)
        comp.PlanetPopulation = SimpleNamespace(
            get_ppop_systems=lambda _: systems, get_ppop_star_id=lambda _: 0
        )
        comp.PlanetPhysicalModel = LIFEPlanetPhysicalModel

        for method in ("hankel_log", "thin_rings"):
            for local in ("mennesson", "darwinsim"):
                mode = dict(
                    base_mode,
                    LIFE_exozodi_method=method,
                    LIFE_local_zodi_model=local,
                )
                prepared = scheduling.BatchedPlanningStar(comp, tl, 0, mode)
                for epoch in (None, 0.0, 5.0, 15.4):
                    coordinates = ((90 + (epoch or 0)) * u.deg, 30 * u.deg)
                    with self.subTest(method=method, local=local, epoch=epoch):
                        direct = scheduling.planning_information_rate(
                            comp, tl, 0, mode, coordinates, epoch=epoch
                        )
                        batched = prepared.rate(coordinates, epoch)
                        self.assertEqual(batched.shape, direct.shape)
                        np.testing.assert_allclose(
                            batched, direct, rtol=1e-9, atol=1e-14
                        )
                        np.testing.assert_array_equal(batched[direct == 0], 0.0)

    def test_repeated_dispatch_cursor(self):
        visits = tuple(scheduling.Visit(0, t, t, t + 1, 1) for t in (0.0, 2.0))
        cfg = dict(windowed_visits=visits, visit_cursor=1)
        self.assertIs(scheduling.next_windowed_visit(cfg, {0}), visits[1])
        cfg["visit_cursor"] = 2
        self.assertIsNone(scheduling.next_windowed_visit(cfg, {0}))


class TestGuidedTop3(unittest.TestCase):
    """Fixed allocation refinement uses exact aligned mission objectives."""

    def test_joint_mission_objective(self):
        stars = [
            SimpleNamespace(
                universe_ids=np.arange(4),
                counts=lambda t, e, s: np.array(
                    [0, 0, 1, 0] if t < 1 else [1, 1, 0, 0]
                ),
            ),
            SimpleNamespace(
                universe_ids=np.arange(4), counts=lambda t, e, s: np.array([1, 1, 0, 0])
            ),
        ]
        windows = [np.array([[0.0, 3.0]])] * 2
        visits = scheduling.pack_window_order(
            np.ones(2), [0, 1], windows, 3.0, 0.0, 1.0
        )
        for objective, expected in (("E", [1, 0]), ("P", [0, 1])):
            plan, _, metrics, _ = scheduling.guided_swap_refinement(
                visits, stars, windows, 3.0, snr=5.0, objective=objective
            )
            self.assertEqual([v.star for v in plan], expected)
            self.assertEqual(
                {v.star: v.exposure for v in visits}, {v.star: v.exposure for v in plan}
            )
            self.assertEqual(metrics["passes"], 3)

    def test_three_feasible_trials_per_target_and_three_passes(self):
        stars = [
            SimpleNamespace(
                universe_ids=np.arange(4), counts=lambda t, e, s: np.array([1, 0, 0, 1])
            )
            for _ in range(6)
        ]
        windows = [np.array([[0.0, 8.0]])] * 6
        visits = scheduling.pack_window_order(
            np.ones(6), list(range(6)), windows, 8.0, 0.0, 1.0
        )
        plan, _, metrics, _ = scheduling.guided_swap_refinement(
            visits, stars, windows, 8.0, snr=5.0
        )
        self.assertEqual(plan, visits)
        self.assertEqual(metrics["full_swap_trials"], 3 * 6 * 3)
        self.assertEqual(metrics["accepted"], 0)
        self.assertEqual(metrics["guide_nodes"], 3 * 6 * 17)

    def test_cache_specs_preserve_physical_identity(self):
        original = {
            "missionLife": 1.0,
            "cachedir": "/old",
            "life_detection_cache_dir": "/old-static",
            "completeness_specs": {"ppop_catalog": "planning.txt", "cachedir": "/old"},
        }
        current = {
            "missionLife": 1.0,
            "cachedir": "/new",
            "life_detection_cache_dir": "/new-static",
            "life_mgg_top3": True,
            "completeness_specs": {"ppop_catalog": "planning.txt", "cachedir": "/new"},
        }
        scheduling._validate_specs(original, current)
        current["completeness_specs"]["ppop_catalog"] = "different.txt"
        with self.assertRaises(ValueError):
            scheduling._validate_specs(original, current)

    def test_native_rejected_order_not_accepted(self):
        stars = [
            SimpleNamespace(
                universe_ids=np.arange(2),
                counts=lambda t, e, s: np.array([0, 0] if t < 2 else [1, 1]),
            ),
            SimpleNamespace(
                universe_ids=np.arange(2), counts=lambda t, e, s: np.array([1, 0])
            ),
        ]
        windows = [np.array([[0.0, 5.0]])] * 2
        visits = scheduling.pack_window_order(
            np.array([1.0, 2.0]), [0, 1], windows, 5.0, 0.25, 1.0
        )
        plan, _, metrics, _ = scheduling.guided_swap_refinement(
            visits,
            stars,
            windows,
            5.0,
            snr=5.0,
            overhead=0.25,
            native_check=lambda v: v.star != 0 or v.start < 2.0,
        )
        self.assertEqual(plan, visits)
        self.assertGreater(metrics["native_rejections"], 0)
        self.assertEqual(metrics["full_swap_trials"], 0)
