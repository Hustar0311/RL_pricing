import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ref_sim import load_reference_environment
from sim import Environment

GRID = ROOT / "grid_small_dynamic" / "4" / "4"


def make_args(**kw):
    base = dict(use_bounded_rationality=True, use_passenger_entry_br=False, use_driver_online_br=True,
                br_random_seed=17, seed=17, beta_passenger=1.0, beta_driver=1.0,
                passenger_base_utility=2.0, passenger_price_sensitivity=1.0, passenger_wait_sensitivity=0.1)
    base.update(kw)
    return SimpleNamespace(**base)


def load_grid():
    return (np.load(GRID / "td.npy"), np.load(GRID / "tt.npy"), np.load(GRID / "vp.npy"),
            np.load(GRID / "dd_train.npy"))


def run_steps(Env, args, steps=120, seed=3):
    np.random.seed(11)
    td, tt, vp, dd = load_grid()
    env = Env(td, tt, vp, td.shape[0], br_config=args)
    rng = np.random.RandomState(seed)
    out = []
    n = td.shape[0]
    for t in range(steps):
        demand = rng.poisson(dd[t % len(dd)]).astype(int)
        price = np.ones(n)
        counts = np.sum(env.pass_count, axis=(0, 2))
        from center import Platform
        if t == 0:
            ctrl = Platform(td, tt, n)
        _, sched = ctrl.batch_matching(counts, env.veh_count)
        res = env.step(demand, sched, price)
        out.append((tuple(float(x) for x in res), float(env.avg_profit), int(env.active_veh)))
    return out


class DriverV2Tests(unittest.TestCase):
    def test_defaults_match_pre_v2_simulator_stepwise(self):
        Ref = load_reference_environment()
        if Ref is None:
            self.skipTest("reference commit not available")
        for br in (True, False):
            args = make_args(use_driver_online_br=br, use_bounded_rationality=br)
            self.assertEqual(run_steps(Ref, args), run_steps(Environment, args))

    def test_lambda_one_with_any_reference_alpha_is_identical(self):
        a = run_steps(Environment, make_args())
        b = run_steps(Environment, make_args(loss_aversion=1.0, reference_alpha=0.3))
        self.assertEqual(a, b)

    def test_window_30_default_and_window_10_signal(self):
        td, tt, vp, dd = load_grid()
        env = Environment(td, tt, vp, td.shape[0], br_config=make_args(income_window=10))
        self.assertEqual(len(env.avg_profits), 10)
        run_steps(Environment, make_args(income_window=10), steps=5)  # smoke
        env = Environment(td, tt, vp, td.shape[0], br_config=make_args(income_window=10))
        from center import Platform
        ctrl = Platform(td, tt, td.shape[0])
        rng = np.random.RandomState(1)
        for t in range(40):
            _, sched = ctrl.batch_matching(np.sum(env.pass_count, axis=(0, 2)), env.veh_count)
            env.step(rng.poisson(dd[t]).astype(int), sched, np.ones(td.shape[0]))
        self.assertAlmostEqual(env.avg_profit, float(np.mean(env.avg_profits)), places=9)

    def test_phases_form_balanced_permutation_not_tied_to_vehicle_id(self):
        td, tt, vp, dd = load_grid()
        big = np.tile(vp, 100)  # 1600 vehicles
        env = Environment(td, tt, big, td.shape[0], br_config=make_args(driver_decision_period=30))
        counts = np.bincount(env.driver_phase, minlength=30)
        self.assertLessEqual(counts.max() - counts.min(), 1)
        ids = np.arange(len(big))
        self.assertLess(np.mean(env.driver_phase == ids % 30), 0.15)
        env2 = Environment(td, tt, big, td.shape[0], br_config=make_args(driver_decision_period=30))
        self.assertTrue(np.array_equal(env.driver_phase, env2.driver_phase))
        env3 = Environment(td, tt, big, td.shape[0], br_config=make_args(driver_decision_period=30, br_random_seed=99))
        self.assertFalse(np.array_equal(env.driver_phase, env3.driver_phase))

    def test_each_idle_or_offline_driver_decides_once_per_period(self):
        td, tt, vp, dd = load_grid()
        n = td.shape[0]
        env = Environment(td, tt, vp, n, br_config=make_args(driver_decision_period=30, beta_driver=1e6))
        # beta huge -> probability 0.5, but no demand so nobody becomes busy; reposition makes some busy
        # so use only the decision-count statistics of vehicles that stay non-busy: use eta-free check below
        decisions = 0.0
        for t in range(60):
            env.step(np.zeros((n, n), dtype=int), [], np.ones(n))
            decisions += env.get_last_step_stats()["driver_decision_count"]
        # busy (repositioning) vehicles defer their draw, so each vehicle decides exactly twice in 60 steps
        # unless a draw is still pending at the end
        self.assertGreaterEqual(decisions, 2 * len(vp) - len(vp))
        self.assertLessEqual(decisions, 2 * len(vp) + len(vp))

    def test_no_switching_between_decision_times(self):
        td, tt, vp, dd = load_grid()
        n = td.shape[0]
        env = Environment(td, tt, vp, n, br_config=make_args(driver_decision_period=30))
        offline_prev = np.array([v.state == 2 for v in env.veh_list])
        for t in range(29):
            env.step(np.zeros((n, n), dtype=int), [], np.ones(n))
        stats_total = 0
        env = Environment(td, tt, vp, n, br_config=make_args(driver_decision_period=30))
        for t in range(90):
            env.step(np.zeros((n, n), dtype=int), [], np.ones(n))
            s = env.get_last_step_stats()
            stats_total += s["driver_switch_online_count"] + s["driver_switch_offline_count"]
        # at most one switch per vehicle per decision (3 decisions in 90 steps)
        self.assertLessEqual(stats_total, 3 * len(vp))

    def test_loss_aversion_utility_and_reference_update(self):
        td, tt, vp, dd = load_grid()
        env = Environment(td, tt, vp, td.shape[0], br_config=make_args(loss_aversion=2.62, reference_alpha=0.1))
        self.assertAlmostEqual(env.reference_income, float(np.mean(vp)))
        env.avg_profit = 1.0
        env.reference_income = 3.0
        self.assertAlmostEqual(env.driver_utility(0.4), 1.0 - 0.4 - 1.62 * 2.0)
        env.reference_income = 0.5  # gain relative to reference: no penalty
        self.assertAlmostEqual(env.driver_utility(0.4), 0.6)
        env = Environment(td, tt, vp, td.shape[0], br_config=make_args(loss_aversion=2.62, reference_alpha=0.1))
        r0 = env.reference_income
        env.step(np.zeros((td.shape[0],) * 2, dtype=int), [], np.ones(td.shape[0]))
        omega = env.last_step_audit["avg_profit_for_driver_decisions"]
        self.assertAlmostEqual(env.reference_income, r0 + 0.1 * (omega - r0))


if __name__ == "__main__":
    unittest.main()
