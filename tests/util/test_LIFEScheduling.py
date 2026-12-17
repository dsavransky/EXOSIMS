"""Unit tests for LIFE scheduling algorithms."""

import unittest

import numpy as np

from EXOSIMS.util.LIFEScheduling import (
    allocate_ayo,
    allocate_greedy,
    allocate_windowed_greedy,
    windows_from_keepout,
    exact_joint_probability,
    mission_reward,
    smooth_joint_probability,
    select_linearj,
    select_linearj_native,
    select_linearj_scaled,
    select_linearj_revisit,
    accumulate_revisit_snr,
    next_windowed_visit,
    pack_window_order,
)


class TestLinearJRevisitPilot(unittest.TestCase):
    def test_visit_cap_and_delay(self):
        ref=np.array([1., 1.])
        windows=[np.array([[0., 10.]])]*2
        matrices=[np.ones((2, 1))]*2
        visits=select_linearj_revisit(ref,windows,matrices,10.,0.,1.,2.,
                                      max_visits=2,revisit_wait=2.)
        self.assertEqual(len(visits),4)
        self.assertEqual([v.star for v in visits],[0,1,0,1])
        for i in (0,1):
            a,b=[v for v in visits if v.star==i]
            self.assertGreaterEqual(b.departure,a.end+2.)
        cfg=dict(policy="linearj_native_revisit",windowed_visits=visits)
        self.assertEqual(next_windowed_visit(cfg,{0,1},2),visits[2])
        self.assertIsNone(next_windowed_visit(cfg,{0,1},4))

    def test_long_delay_matches_native(self):
        ref=np.array([1.,2.,1.])
        windows=[np.array([[0.,5.]])]*3
        matrices=[np.ones((2,1))]*3
        for o in ("E","P"):
            native=select_linearj_native(ref,windows,matrices,5.,0.,1.,3.,o)
            revisit=select_linearj_revisit(ref,windows,matrices,5.,0.,1.,3.,o,
                                            max_visits=5,revisit_wait=91.25)
            self.assertEqual(native,revisit)

    def test_unique_and_cumulative_accounting(self):
        i,c,t=set(),set(),{}
        self.assertEqual(accumulate_revisit_snr([1,2],[4.,6.],5.,i,c,t),(1,1,1))
        self.assertEqual(accumulate_revisit_snr([1,2],[4.,6.],5.,i,c,t),(0,1,1))
        self.assertEqual(i,{2})
        self.assertEqual(c,{1,2})
        self.assertAlmostEqual(t[1],np.sqrt(32.))
        self.assertEqual(accumulate_revisit_snr([1],[6.],5.,i,c,t),(1,0,1))


class TestLIFELinearJ(unittest.TestCase):
    """Verify fixed-exposure sequencing preserves feasibility and allocation."""

    def test_preserves_allocation(self):
        allocation = np.array([1.0, 1.0, 1.0])
        windows = [np.array([[0.0, 3.0]])] * 3
        matrices = [np.array([[1.0], [np.inf]]), np.ones((2, 1)), np.ones((2, 1))]
        visits = pack_window_order(allocation, [0, 1, 2], windows, 3.0, 0.0, 1.0)
        result = select_linearj(allocation, visits, windows, matrices, 3.0, 0.0, 1.0)
        self.assertEqual([v.star for v in result], [1, 2, 0])
        self.assertEqual(sum(v.exposure for v in result), 3.0)
        self.assertEqual(result[-1].end, 3.0)

    def test_urgent_window(self):
        allocation = np.ones(2)
        windows = [np.array([[0.0, 1.0]]), np.array([[0.0, 2.0]])]
        matrices = [np.array([[1.0], [np.inf]]), np.ones((2, 1))]
        visits = pack_window_order(allocation, [0, 1], windows, 2.0, 0.0, 1.0)
        result = select_linearj(allocation, visits, windows, matrices, 2.0, 0.0, 1.0)
        self.assertEqual(result, visits)

    def test_probability_union(self):
        allocation = np.ones(3)
        windows = [np.array([[0.0, 3.0]])] * 3
        matrices = [
            np.array([[1.0], [1.0], [np.inf], [np.inf]]),
            np.array([[1.0], [1.0], [np.inf], [np.inf]]),
            np.array([[np.inf], [np.inf], [1.0], [1.0]]),
        ]
        visits = pack_window_order(allocation, [0, 1, 2], windows, 3.0, 0.0, 1.0)
        result = select_linearj(
            allocation, visits, windows, matrices, 3.0, 0.0, 1.0, "P"
        )
        self.assertEqual([v.star for v in result], [0, 2, 1])


class TestLIFELinearJNative(unittest.TestCase):
    """Independent reference times need not fit the budget together."""

    def test_candidates_not_global_allocation(self):
        t = np.array([1.0, 1.0, 1.0])
        windows = [np.array([[0., 2.]])] * 3
        matrices = [np.array([[1.], [np.inf]]), np.ones((2, 1)), np.ones((2, 1))]
        visits = select_linearj_native(t, windows, matrices, 2., 0., 1., 2.)
        self.assertEqual([v.star for v in visits], [1, 2])
        self.assertEqual([v.exposure for v in visits], [1., 1.])
        self.assertEqual(visits[-1].end, 2.)

    def test_probability_union_and_saturation(self):
        t = np.ones(3)
        windows = [np.array([[0., 3.]])] * 3
        matrices = [
            np.array([[1.], [1.], [np.inf], [np.inf]]),
            np.array([[1.], [1.], [np.inf], [np.inf]]),
            np.array([[np.inf], [np.inf], [1.], [1.]]),
        ]
        visits = select_linearj_native(t, windows, matrices, 3., 0., 1., 3., "P")
        self.assertEqual([v.star for v in visits], [0, 2, 1])

    def test_wait_and_cutoff(self):
        t = np.array([1., 4., np.nan, .5])
        windows = [np.array([[2., 5.]])] * 4
        matrices = [np.ones((2, 1)), np.ones((2, 1)),
                    np.ones((2, 1)), np.full((2, 1), np.inf)]
        visits = select_linearj_native(t, windows, matrices, 5., .25, 1.5, 2.)
        self.assertEqual(len(visits), 1)
        self.assertEqual(visits[0].star, 0)
        self.assertEqual(visits[0].departure, 1.75)
        self.assertEqual(visits[0].end, 3.5)

    def test_two_step_changes_second_choice(self):
        t = np.ones(4)
        windows = [np.array([[0., 3.]]), np.array([[0., 3.]]),
                   np.array([[0., 2.]]), np.array([[0., 3.]])]
        matrices = [np.ones((4, 2)), np.ones((4, 1)),
                    np.array([[1.], [1.], [1.], [np.inf]]),
                    np.full((4, 1), np.inf)]
        one = select_linearj_native(t, windows, matrices, 3., 0., 1., 1., depth=1)
        two = select_linearj_native(t, windows, matrices, 3., 0., 1., 1., depth=2)
        self.assertEqual([v.star for v in one], [0, 1])
        self.assertEqual([v.star for v in two], [0, 2, 1])

    def test_no_reference_times_fit(self):
        visits = select_linearj_native([np.nan, 10.], [np.array([[0., 2.]])]*2,
                                        [np.ones((2,1))]*2, 2., 0., 1., 2.)
        self.assertEqual(visits, ())


class TestLIFELinearJScaled(unittest.TestCase):
    def test_single_scale_improves_science_time(self):
        refs = np.array([1., 2., 1.])
        windows = [np.array([[0., 12.]])] * 3
        matrices = [np.ones((3, 1))] * 3
        alpha, visits, trials = select_linearj_scaled(
            refs, windows, matrices, 12., .1, 1., 12.
        )
        self.assertGreater(sum(v.exposure for v in visits), 4.)
        for v in visits:
            self.assertEqual(v.exposure, alpha * refs[v.star])
        self.assertLessEqual(visits[-1].end, 12.)
        self.assertEqual(sum(t["selected"] for t in trials), 1)
        self.assertTrue(any(t["alpha"] == 1. for t in trials))
        self.assertEqual(len({v.star for v in visits}), len(visits))

    def test_visibility_nonmonotone_and_deterministic(self):
        refs = np.array([1., 2., np.nan])
        windows = [np.array([[0., 2.], [4., 6.]]),
                   np.array([[0., 6.]]), np.array([[0., 6.]])]
        matrices = [np.ones((4, 1))] * 3
        a = select_linearj_scaled(refs, windows, matrices, 6., .2, 1., 4., "P")
        b = select_linearj_scaled(refs, windows, matrices, 6., .2, 1., 4., "P")
        self.assertEqual(a, b)
        scale, visits, trials = a
        for v in visits:
            self.assertEqual(v.exposure, scale * refs[v.star])
            self.assertTrue(any(start <= v.start and v.end <= end
                                for start, end in windows[v.star]))
        self.assertGreaterEqual(sum(v.exposure for v in visits),
                                next(t["science_days"] for t in trials if t["alpha"]==1.))

    def test_no_budget_for_observation(self):
        alpha, visits, trials = select_linearj_scaled(
            [1.], [np.array([[0., .5]])], [np.ones((2, 1))], .5, 1., 1., 2.
        )
        self.assertEqual(alpha, 1.)
        self.assertEqual(visits, ())
        self.assertTrue(trials[0]["selected"])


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
