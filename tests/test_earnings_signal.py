import hashlib
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from sim import Environment
from center import Platform
from test_driver_v2 import make_args, load_grid
from test_state_dependence import run

# digests recorded at 1777bec (before the earnings-signal switch existed)
GOLDEN = {"stateless": "c9103485e85776fd", "sd": "c9f747fa89b163b4", "v0": "7d655591dcfd8209"}
CASES = {"stateless": {}, "sd": dict(driver_state_dependence=True, driver_kappa_mean=0.3, driver_kappa_delta=3.0),
         "v0": dict(use_driver_online_br=False)}


def digest(**kw):
    env, rows, sw = run(steps=240, **kw)
    return hashlib.sha256(repr((rows, sw, round(env.avg_profit, 12))).encode()).hexdigest()[:16]


def trajectory(steps=200, vp_scale=1.0, **kw):
    np.random.seed(11)
    td, tt, vp, dd = load_grid()
    n = td.shape[0]
    env = Environment(td, tt, vp * vp_scale, n, br_config=make_args(action_mode="joint", driver_decision_period=5, **kw))
    ctrl = Platform(td, tt, n)
    rng = np.random.RandomState(3)
    out = []
    for t in range(steps):
        demand = rng.poisson(dd[t % len(dd)] * 1.5).astype(int)
        _, sched = ctrl.batch_matching(np.sum(env.pass_count, axis=(0, 2)), env.veh_count)
        active_before = env.active_veh
        env.step(demand, sched, np.ones(n), np.full(n, 0.9))
        au = env.get_last_step_audit()
        out.append((int(env.active_veh), float(env.avg_profits[-1]), float(au["driver_income_basis"]), active_before))
    return env, out


class EarningsSignalTest(unittest.TestCase):
    def test_default_is_step_identical_to_1777bec(self):
        for name, kw in CASES.items():
            self.assertEqual(digest(**kw), GOLDEN[name], name)
            self.assertEqual(digest(driver_earnings_signal="available", driver_signal_scale=3.0, **kw), GOLDEN[name], name)

    def test_online_signal_formula(self):
        _, rows = trajectory(driver_earnings_signal="online", driver_signal_scale=2.5)
        checked = 0
        for active, sig, basis, active_before in rows:
            if basis > 0:
                self.assertAlmostEqual(sig, basis / (active_before + 1e-4) / 2.5, places=9)
                checked += 1
        self.assertGreater(checked, 20)

    def test_online_signal_differs_from_available(self):
        a = trajectory()[1]
        b = trajectory(driver_earnings_signal="online")[1]
        self.assertNotEqual([r[1] for r in a], [r[1] for r in b])

    def test_scale_equals_scaled_profiles_and_theta(self):
        c = 2.0
        a = trajectory(driver_earnings_signal="online", driver_signal_scale=c, beta_driver=0.5)[1]
        b = trajectory(driver_earnings_signal="online", driver_signal_scale=1.0, beta_driver=0.5 * c, vp_scale=c)[1]
        self.assertEqual([r[0] for r in a], [r[0] for r in b])
        np.testing.assert_allclose([r[1] * c for r in a], [r[1] for r in b], rtol=1e-9)

    def test_invalid_values_rejected(self):
        td, tt, vp, dd = load_grid()
        with self.assertRaises(ValueError):
            Environment(td, tt, vp, td.shape[0], br_config=make_args(driver_earnings_signal="bogus"))
        with self.assertRaises(ValueError):
            Environment(td, tt, vp, td.shape[0], br_config=make_args(driver_earnings_signal="online", driver_signal_scale=0))


if __name__ == "__main__":
    unittest.main()
