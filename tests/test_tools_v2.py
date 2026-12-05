import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import evaluation as ev
import shock_and_elasticity as se

SC = ev.load_scenario(str(ROOT / "grid_small_dynamic" / "4" / "4"))
CFG = dict(use_passenger_entry_br=True, use_driver_online_br=True, passenger_model="M2", beta_driver=1.0)


class ToolTests(unittest.TestCase):
    def test_shock_pay_over_payment_equals_share_when_share_fixed(self):
        s = 0.55
        # price responds to the queue (so passenger payment moves), share fixed
        def factory():
            return ev.FunctionPolicy(lambda env, t: (np.clip(1.0 + 0.1 * np.sum(env.pass_count, axis=(0, 2)), 0.5, 2.5),
                                                      np.full(16, s)))
        out = se.shock_paths(SC, factory, 5, CFG, demand_factor=2.0, window=(60, 200), minutes=300)
        ratio = out["pay_over_payment"]
        self.assertGreater(len(ratio), 20)
        # pay per order = s * fare per order for every order, hence also for the response difference
        np.testing.assert_allclose(ratio, s, rtol=1e-6)

    def test_driver_removal_reduces_active_fleet(self):
        factory = lambda: ev.StaticPolicy(16, 1.0, 0.75)
        out = se.shock_paths(SC, factory, 5, CFG, driver_fraction=0.5, shock_at=100, minutes=200)
        self.assertLess(out["active"]["shocked"][150], 0.7 * max(out["active"]["base"][150], 1))

    def test_elasticities_have_expected_signs(self):
        e = se.elasticities(SC, 1.0, 0.75, (5, 6), CFG, h=0.2)
        self.assertGreaterEqual(e["eps_share"], -0.05)   # higher share cannot reduce served orders materially
        self.assertLess(e["eps_price_total"], 0.0)


if __name__ == "__main__":
    unittest.main()
