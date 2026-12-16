"""Regression tests for LIFE BILP and SLSQP scheduling."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import astropy.units as u
import numpy as np
from scipy.interpolate import PchipInterpolator

from EXOSIMS.Completeness.LIFECompleteness import LIFECompleteness
from EXOSIMS.SurveySimulation.LIFESurveySimulation import LIFESurveySimulation
from EXOSIMS.util import LIFEScheduling as scheduling
from EXOSIMS.util.LIFEScheduling import (
    exact_joint_probability,
    life_fixed_epsilon_times,
)

sched = scheduling


def make_sim():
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


def make_config():
    matrices = [
        np.array([[0.1], [0.1], [np.inf]]),
        np.array([[np.inf], [np.inf], [0.1]]),
        np.array([[0.1], [0.1], [0.1]]),
    ]
    return {
        "policy": "slsqp",
        "objective": "E",
        "slsqp_static_opt_times": False,
        "slsqp_n_bins": 400,
        "slsqp_random_seed": 42,
        "mode": {},
        "grid": np.array([0.0, 1.0, 2.0, 3.0]),
        "end": 3.0,
        "overhead": 0.2,
        "multiplier": 1.0,
        "cutoff": 2.0,
        "next_bad": np.array([[4, 4, 4, 4], [4, 4, 4, 4], [0, 4, 4, 4]]),
        "planning_matrices": matrices,
        "planned_allocation": np.array([0.3, 0.3, 0.3]),
        "slsqp_warm_allocation": np.array([0.3, 0.3, 0.3]),
        "slsqp_eligible": np.ones(3, dtype=bool),
    }


class TestLIFEBILPTimeout(unittest.TestCase):

    def test_life_bilp_feasible_incumbent(self):
        sim, mode, thresholds = make_sim()
        real = sched.pywraplp.Solver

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
        self.enterContext(patch.object(sched.pywraplp, "Solver", Proxy))
        t = sim.initialize_life_bilp(
            2.2 * u.day, mode, objective="P", thresholds=thresholds
        )
        assert sched.exact_joint_probability(t.to_value(u.day), thresholds) == 1.0
        row = sim._life_bilp_diagnostics[-1]
        assert row["status"] == "FEASIBLE" and row["incumbent"] == 1.0
        assert row["absolute_gap"] == 0.0
        assert row["solve_seconds"] >= 0 and row["solve_cpu_seconds"] >= 0

    def test_life_bilp_initialization_stops_at_exact_probability_upper_bound(self):
        sim, mode, thresholds = make_sim()
        t = sim.initialize_life_slsqp(
            2.2 * u.day, mode, n_bins=100, objective="P", thresholds=thresholds
        )
        assert sched.exact_joint_probability(t.to_value(u.day), thresholds) == 1.0
        info = sim._life_slsqp_initialization
        assert info["termination"] == "probability_saturated"
        assert len(info["bilp_calls"]) == 1
        assert info["initialization_limit_seconds"] == 300.0
        assert sim._life_bilp_deadline is None

    def test_life_bilp_deadline_rejects_new_solver(self):
        sim, mode, thresholds = make_sim()
        sim._life_bilp_deadline = sched.perf_counter() - 1.0
        with self.assertRaises(sched._LIFEBILPDeadline):
            sim.initialize_life_bilp(
                2.2 * u.day, mode, objective="P", thresholds=thresholds
            )

    def test_life_initialization_retains_fixed_seed_when_search_deadline_reached(self):
        sim, mode, thresholds = make_sim()
        sim.TargetList.int_tmin = np.array([1.0, 0.01]) * u.day

        def deadline(*args, **kwargs):
            raise sched._LIFEBILPDeadline("test")

        self.enterContext(patch.object(sched, "life_fixed_epsilon_times", deadline))
        t = sim.initialize_life_slsqp(
            2.2 * u.day, mode, n_bins=100, objective="P", thresholds=thresholds
        )
        assert sched.exact_joint_probability(t.to_value(u.day), thresholds) == 0.5
        assert sim._life_slsqp_initialization["termination"] == "time_budget"
        assert sim._life_slsqp_initialization["selected_seed"] == "fixed_time"

    def test_life_p_fixed_epsilon_solver_has_individual_time_limit(self):
        sim, mode, thresholds = make_sim()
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
        sim, mode, thresholds = make_sim()
        sim.TargetList.int_tmin = np.array([1.0, 0.01]) * u.day
        real = sched.life_fixed_epsilon_times
        trials = []

        def capture(curves, epsilon):
            trials.append(epsilon)
            return real(curves, epsilon)

        self.enterContext(patch.object(sched, "life_fixed_epsilon_times", capture))
        t = sim.initialize_life_slsqp(
            2.2 * u.day, mode, n_bins=100, objective="P", thresholds=thresholds
        )
        info = sim._life_slsqp_initialization
        assert trials and 0.0 < trials[0] < info["epsilon_max_per_day"]
        assert info["fixed_epsilon_p_solve_limit_seconds"] == 15.0
        assert sched.exact_joint_probability(t.to_value(u.day), thresholds) >= 0.5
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


class TestLIFESLSQPDispatch(unittest.TestCase):

    def test_slsqp_maximum_reward_not_rate(self):
        actions = [(0, 1.0, 1.5, 0.8), (1, 0.1, 0.6, 0.4)]
        assert actions[0][3] / actions[0][2] < actions[1][3] / actions[1][2]
        assert (
            scheduling.select_slsqp_target(actions, {"slsqp_random_seed": 42}, set())
            == actions[0]
        )
        tiny = (2, (0.5 * u.s).to_value(u.day), 0.5, 10.0)
        assert (
            scheduling.select_slsqp_target(
                [tiny, *actions], {"slsqp_random_seed": 42}, set()
            )
            == actions[0]
        )
        assert (
            scheduling.select_slsqp_target([tiny], {"slsqp_random_seed": 42}, set())
            is None
        )

    def test_slsqp_ties_reproducible_independent_of_action_order(self):
        actions = [(0, 0.1, 0.4, 0.8), (1, 0.2, 0.5, 0.8)]
        config = {"slsqp_random_seed": 42}
        a = scheduling.select_slsqp_target(actions, config, {3, 4})
        assert a in actions
        np.random.seed(1)
        b = scheduling.select_slsqp_target(actions[::-1], config, {4, 3})
        assert a == b

    def test_slsqp_chronological_dispatch_uses_new_coverage_for_p(self):
        sim = LIFESurveySimulation.__new__(LIFESurveySimulation)
        # Star 0 covers two already-covered universes; star 1 covers a new one.
        thresholds = np.array([[0.1, 0.1, np.inf], [np.inf, np.inf, 0.1]])
        options = [
            (np.array([0.2]), np.array([2.0]), np.array([5.0])),
            (np.array([0.2]), np.array([1.0]), np.array([2.5])),
        ]
        cfg = {
            "policy": "slsqp",
            "objective": "P",
            "grid": np.array([0.0, 1.0, 2.0]),
            "end": 2.0,
            "overhead": 0.2,
            "multiplier": 1.0,
            "cutoff": 1.0,
            "next_bad": np.full((2, 3), 3),
            "options": options,
            "coverage_thresholds": thresholds,
            "covered": np.array([True, True, False]),
            "slsqp_random_seed": 42,
        }
        sim._life_lookahead_config = cfg
        a = scheduling._life_lookahead_search(sim, 0.0, frozenset())
        assert a[0] == 1
        assert a[3] == 1 / 3
        cfg["covered"][:] = True

        # After probability saturation, maximize expected yield.
        a = scheduling._life_lookahead_search(sim, 0.0, frozenset())

        assert a[0] == 0
        assert a[3] == 2.0
        assert cfg["objective"] == "P"
        assert np.all(cfg["covered"])

        # Terminate after all allocated targets have been visited.
        assert scheduling._life_lookahead_search(sim, 0.0, frozenset({0, 1})) is None
        del cfg["covered"]
        cfg["objective"] = "E"
        assert scheduling._life_lookahead_search(sim, 0.0, frozenset())[0] == 0

    def test_slsqp_configuration_preserves_aligned_p_thresholds(self):
        mode = {"timeMultiplier": 1.0}
        matrices = [np.array([[0.1], [np.inf]]), np.array([[np.inf], [0.2]])]
        cfg = {
            "mode": mode,
            "end": 2.0,
            "overhead": 0.1,
            "multiplier": 1.0,
            "cutoff": 2.0,
            "planning_matrices": matrices,
        }
        sim = SimpleNamespace(
            TimeKeeping=SimpleNamespace(currentTimeNorm=0 * u.day),
            starVisits=np.zeros(2),
            TargetList=SimpleNamespace(nStars=2),
            Completeness=SimpleNamespace(
                get_ppop_detection_statistics=lambda *args: {
                    "expected_detections": np.array([0.5, 0.5])
                }
            ),
            _life_lookahead_config=cfg,
            configure_life_lookahead=lambda **kwargs: None,
            optimize_life_expected_yield=lambda *args, **kwargs: np.array([0.1, 0.2])
            * u.day,
        )

        def mock_secondary(
            survey, budget, observing_mode, initial, thresholds, n_bins=400
        ):
            assert survey is sim
            assert budget == 2.0 * u.day
            assert observing_mode is mode
            assert n_bins == 400

            np.testing.assert_array_equal(
                thresholds,
                [[0.1, np.inf], [np.inf, 0.2]],
            )

            np.testing.assert_array_equal(
                initial.to_value(u.day),
                [0.1, 0.2],
            )

            return initial.copy()

        self.enterContext(
            patch.object(
                scheduling,
                "refine_probability_allocation",
                mock_secondary,
            )
        )
        scheduling.configure_life_chronological_policy(
            sim,
            policy="slsqp",
            objective="P",
            random_seed=7,
            slsqp_static_opt_times=True,
        )
        np.testing.assert_array_equal(
            cfg["coverage_thresholds"], [[0.1, np.inf], [np.inf, 0.2]]
        )
        np.testing.assert_array_equal(cfg["covered"], [False, False])
        assert cfg["slsqp_random_seed"] == 7
        assert cfg["slsqp_static_opt_times"] is True


class TestLIFESLSQPDynamic(unittest.TestCase):

    def test_slsqp_dynamic_visible_candidates_and_warm_start(self):
        cfg = make_config()
        sim = LIFESurveySimulation.__new__(LIFESurveySimulation)
        sim._life_lookahead_config = cfg
        calls = []

        def refine(self, budget, mode, initial, **kwargs):
            calls.append(
                (budget.to_value(u.day), initial.to_value(u.day).copy(), kwargs)
            )
            np.testing.assert_array_equal(kwargs["candidate_indices"], [0, 1])
            self._life_slsqp_optimization = {"dynamic": True}
            return np.array([0.6, 0.2, 0.0]) * u.day

        self.enterContext(patch.object(scheduling, "refine_life_slsqp", refine))
        # At t=0 star 2 is not visible; preview must not update anything.
        actions = scheduling.slsqp_dynamic_actions(sim, 0.0, set())
        assert len(actions) == 2
        np.testing.assert_array_equal(cfg["slsqp_warm_allocation"], [0.3, 0.3, 0.3])
        assert not hasattr(sim, "_life_slsqp_optimization")
        action = scheduling._life_lookahead_search(sim, 0.0, frozenset())
        assert action[0] == 0 and action[1] == 0.6
        np.testing.assert_array_equal(cfg["slsqp_warm_allocation"], [0.6, 0.2, 0.3])
        np.testing.assert_array_equal(cfg["planned_allocation"], [0.3, 0.3, 0.3])
        assert len(calls) == 2 and calls[0][0] == 3.0
        assert sim._life_slsqp_optimization["dynamic"]

    def test_slsqp_dynamic_future_preview_keeps_state(self):
        cfg = make_config()
        cfg["slsqp_eligible"][:] = [False, False, True]
        sim = LIFESurveySimulation.__new__(LIFESurveySimulation)
        sim._life_lookahead_config = cfg

        def refine(self, budget, mode, initial, **kwargs):
            assert budget.to_value(u.day) == 2.0
            np.testing.assert_array_equal(kwargs["candidate_indices"], [2])
            return np.array([0.0, 0.0, 0.4]) * u.day

        self.enterContext(patch.object(scheduling, "refine_life_slsqp", refine))
        epoch, actions = sim._life_future_actions(0.0, frozenset())
        assert epoch == 1.0 and actions[0][0] == 2
        np.testing.assert_array_equal(cfg["slsqp_warm_allocation"], [0.3, 0.3, 0.3])
        assert sim._life_future_actions(0.0, frozenset({2})) == (None, [])

    def test_slsqp_dynamic_refines_subset_with_remaining_budget_and_marginal_p(self):
        sim = LIFESurveySimulation.__new__(LIFESurveySimulation)
        mode = {"timeMultiplier": 1.0, "syst": {"ohTime": 0.1 * u.day}}
        sim.TargetList = SimpleNamespace(nStars=3, filter_mode=mode)
        sim.Observatory = SimpleNamespace(settlingTime=0.1 * u.day)
        sim.OpticalSystem = SimpleNamespace(intCutoff=10 * u.day)
        sim.Completeness = Mock()
        sim.initialize_life_slsqp = Mock(
            side_effect=AssertionError("BILP must not rerun")
        )
        thresholds = np.array(
            [[0.1, np.inf, np.inf], [0.1, 0.2, np.inf], [np.inf, np.inf, 0.2]]
        )

        def fake_minimize(fun, x0, **kwargs):
            # Warm start is intentionally too expensive after a wait.
            np.testing.assert_allclose(x0, [0.6, 0.6])
            assert len(kwargs["bounds"]) == 2
            assert kwargs["constraints"]["fun"](x0) < 0
            np.testing.assert_allclose(
                kwargs["constraints"]["fun"](np.array([0.25, 0.25])), 0.1
            )
            assert -fun(np.array([0.3, 0.3]))[0] == 2 / 3
            return SimpleNamespace(
                success=True, x=np.array([0.25, 0.25]), nit=1, message="test"
            )

        self.enterContext(patch.object(scheduling, "minimize", fake_minimize))
        out = scheduling.refine_life_slsqp(
            sim,
            1 * u.day,
            mode,
            np.array([0.6, 0.6, 0.6]) * u.day,
            objective="P",
            thresholds=thresholds,
            candidate_indices=np.array([1, 2]),
            covered=np.array([True, False, False]),
        )
        np.testing.assert_allclose(out.to_value(u.day), [0, 0.25, 0.25])
        assert not sim._life_slsqp_optimization["warm_start_feasible"]
        sim.initialize_life_slsqp.assert_not_called()

    def test_slsqp_dynamic_end_keepout_and_visited(self):
        cfg = make_config()
        cfg["next_bad"][0] = [1, 1, 4, 4]  # visible only at first sample
        sim = LIFESurveySimulation.__new__(LIFESurveySimulation)
        sim._life_lookahead_config = cfg

        def refine(self, budget, mode, initial, **kwargs):
            np.testing.assert_array_equal(kwargs["candidate_indices"], [0])
            return np.array([0.6, 0.0, 0.0]) * u.day

        self.enterContext(patch.object(scheduling, "refine_life_slsqp", refine))
        assert scheduling.slsqp_dynamic_actions(sim, 0.0, {1}) == []
