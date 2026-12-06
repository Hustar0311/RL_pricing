import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from sim import Environment
from test_driver_v2 import make_args, load_grid
from center import Platform


def run(steps=240, **kw):
    np.random.seed(11)
    td, tt, vp, dd = load_grid()
    n = td.shape[0]
    env = Environment(td, tt, vp, n, br_config=make_args(driver_decision_period=10, **kw))
    ctrl = Platform(td, tt, n)
    rng = np.random.RandomState(3)
    rows, locs = [], []
    for t in range(steps):
        demand = rng.poisson(dd[t % len(dd)]).astype(int)
        _, sched = ctrl.batch_matching(np.sum(env.pass_count, axis=(0, 2)), env.veh_count)
        res = env.step(demand, sched, np.ones(n))
        st = env.get_last_step_stats()
        rows.append((tuple(float(x) for x in res), int(env.active_veh)))
        locs.append(st["driver_switch_online_count"] + st["driver_switch_offline_count"])
    return env, rows, sum(locs)


class StateDependenceTest(unittest.TestCase):
    def test_off_is_default(self):
        a = run()[1]
        b = run(driver_state_dependence=False, driver_kappa_mean=3.0, driver_kappa_delta=9.0)[1]
        self.assertEqual(a, b)

    def test_zero_kappa_probabilities_equal_off(self):
        # kappa = 0: the decision probabilities coincide with the stateless model in both states
        td, tt, vp, dd = load_grid()
        on = Environment(td, tt, vp, td.shape[0], br_config=make_args(driver_state_dependence=True))
        off = Environment(td, tt, vp, td.shape[0], br_config=make_args())
        for h in on.veh_profiles:
            p0 = off.driver_online_probability(h, True)
            self.assertEqual(on.driver_online_probability(h, True), p0)
            self.assertEqual(on.driver_online_probability(h, False), p0)

    def test_large_delta_freezes_switching(self):
        free = run(steps=480)[2]
        frozen = run(steps=480, driver_state_dependence=True, driver_kappa_mean=0.0, driver_kappa_delta=40.0)[2]
        self.assertGreater(free, 5)
        self.assertEqual(frozen, 0)

    def test_probability_offsets(self):
        td, tt, vp, dd = load_grid()
        env = Environment(td, tt, vp, td.shape[0], br_config=make_args(
            driver_state_dependence=True, driver_kappa_mean=0.5, driver_kappa_delta=2.0))
        self.assertAlmostEqual(env.kappa_on, 1.5)
        self.assertAlmostEqual(env.kappa_off, -0.5)
        h = float(env.veh_profiles[0])
        z = (env.driver_utility(h)) / env.beta_driver
        self.assertAlmostEqual(env.driver_online_probability(h, True), 1 / (1 + np.exp(-(z + 1.5))))
        self.assertAlmostEqual(env.driver_online_probability(h, False), 1 / (1 + np.exp(-(z - 0.5))))
        self.assertAlmostEqual(env.driver_online_probability(h), 1 / (1 + np.exp(-z)))

    def test_reentry_returns_to_left_zone(self):
        np.random.seed(5)
        td, tt, vp, dd = load_grid()
        n = td.shape[0]
        # everyone online with certainty then offline with certainty -> re-entry at the left zone
        env = Environment(td, tt, vp, n, br_config=make_args(
            driver_state_dependence=True, driver_kappa_mean=0.0, driver_kappa_delta=0.0, beta_driver=1e-9))
        ctrl = Platform(td, tt, n)
        v = next(x for x in env.veh_list if x.state == 0)
        v.state, v.offline_zone = 2, (v.loc + 1) % n
        env.veh_count[v.loc] -= 1
        env.veh_queue[v.loc].remove(v)
        env.active_veh -= 1
        env.avg_profit = 10.0  # utility > 0 for every profile: offline drivers come back
        env.step(np.zeros((n, n), dtype=int), ctrl.batch_matching(np.zeros(n), env.veh_count)[1], np.ones(n))
        self.assertEqual(v.state, 0)
        self.assertEqual(v.loc, (v.loc if False else v.offline_zone))


if __name__ == "__main__":
    unittest.main()
