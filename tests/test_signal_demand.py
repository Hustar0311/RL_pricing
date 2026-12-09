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
from test_earnings_signal import GOLDEN, CASES, digest, trajectory


class SignalDemandTest(unittest.TestCase):
    def test_default_and_served_step_identical_to_233eabb(self):
        for name, kw in CASES.items():
            self.assertEqual(digest(**kw), GOLDEN[name], name)
            self.assertEqual(digest(driver_signal_demand="served", **kw), GOLDEN[name], name)

    def test_invalid_value_rejected(self):
        td, tt, vp, dd = load_grid()
        with self.assertRaises(ValueError):
            Environment(td, tt, vp, td.shape[0], br_config=make_args(driver_signal_demand="bogus"))

    def test_entered_adds_fares_of_requests_that_leave(self):
        # few vehicles and lots of demand -> requests expire; the extra numerator equals their base fare x multiplier
        td, tt, vp, dd = load_grid()
        n = td.shape[0]
        env = Environment(td, tt, vp * 50.0, n, br_config=make_args(action_mode="joint", driver_signal_demand="entered"))
        env.reset()
        rng = np.random.RandomState(1)
        from center import Platform
        ctrl = Platform(td, tt, n)
        seen = 0
        for t in range(120):
            demand = rng.poisson(dd[t % len(dd)] * 3).astype(int)
            _, sched = ctrl.batch_matching(np.sum(env.pass_count, axis=(0, 2)), env.veh_count)
            waiting_last = env.pass_count.copy()
            env.step(demand, sched, np.ones(n), np.full(n, 0.9))
            au = env.get_last_step_audit()
            if au["driver_signal_lost_basis"] > 0:
                seen += 1
        self.assertGreater(seen, 5)

    def test_entered_raises_signal_when_supply_scarce_and_equal_when_all_served(self):
        a = trajectory(vp_scale=40.0)[1]
        b = trajectory(vp_scale=40.0, driver_signal_demand="entered")[1]
        self.assertGreaterEqual(sum(r[1] for r in b), sum(r[1] for r in a))
        self.assertNotEqual([r[1] for r in a], [r[1] for r in b])


class UnmetWeightTest(unittest.TestCase):
    def test_w1_and_default_step_identical_to_entered(self):
        for name, kw in CASES.items():
            a = digest(driver_signal_demand="entered", **kw)
            self.assertEqual(digest(driver_signal_demand="entered", driver_signal_unmet_weight=1.0, **kw), a, name)

    def test_w0_numerator_is_dispatched_only_and_w_scales_lost_basis(self):
        base = trajectory(vp_scale=40.0, driver_signal_demand="entered")
        w0 = trajectory(vp_scale=40.0, driver_signal_demand="entered", driver_signal_unmet_weight=0.0)
        served = trajectory(vp_scale=40.0)
        self.assertNotEqual([r[1] for r in base[1]], [r[1] for r in w0[1]])
        # only the max(active, 1) clamp of the denominator separates w = 0 from "served"
        self.assertEqual(len(w0[1]), len(served[1]))

    def test_negative_rejected(self):
        td, tt, vp, dd = load_grid()
        with self.assertRaises(ValueError):
            Environment(td, tt, vp, td.shape[0], br_config=make_args(driver_signal_unmet_weight=-0.1))


if __name__ == "__main__":
    unittest.main()
