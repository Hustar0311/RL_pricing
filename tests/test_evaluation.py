import sys
import types
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import evaluation as ev
from center import Platform

GRID = ROOT / "grid_small_dynamic" / "4" / "4"


def load():
    return (np.load(GRID / "td.npy"), np.load(GRID / "tt.npy"), np.load(GRID / "vp.npy"), np.load(GRID / "dd_test.npy"))


def cfg(**kw):
    base = dict(use_passenger_entry_br=True, use_driver_online_br=True, br_random_seed=11, seed=11,
                passenger_model="M2", passenger_wait_sensitivity=0.1, beta_driver=1.0)
    base.update(kw)
    return types.SimpleNamespace(**base)


def run(policy, seed=5, minutes=240, **kw):
    td, tt, vp, dd = load()
    np.random.seed(0)
    env = ev.make_env(td, tt, vp, cfg(**kw.pop("config", {})))
    stub = types.SimpleNamespace(num_zone=16, travel_time=tt)
    matcher = lambda pc, vc: Platform.batch_matching(stub, pc, vc)
    rec = ev.simulate(env, policy, dd, seed, matcher, minutes=minutes, **kw)
    return rec, len(vp)


class EvaluationTests(unittest.TestCase):
    def test_midpoint_decomposition_error_below_1e6(self):
        ra, n = run(ev.StaticPolicy(16, 1.0, 0.75))
        rb, _ = run(ev.StaticPolicy(16, 1.3, 0.55))
        a, b = ev.summarize(ra, n), ev.summarize(rb, n)
        d = ev.decompose(a, b)
        self.assertLess(abs(d["error"]), 1e-6)
        self.assertAlmostEqual(d["delta_profit"], b["profit"] - a["profit"])
        self.assertNotEqual(d["share_term"], 0.0)

    def test_same_seed_same_policy_is_reproducible_and_crn_shares_potential_demand(self):
        r1, _ = run(ev.StaticPolicy(16, 1.0, 0.75))
        r2, _ = run(ev.StaticPolicy(16, 1.0, 0.75))
        self.assertEqual([x["profit"] for x in r1], [x["profit"] for x in r2])
        r3, _ = run(ev.StaticPolicy(16, 1.8, 0.4))
        self.assertEqual([x["potential"] for x in r1], [x["potential"] for x in r3])

    def test_consumer_surplus_derivative_is_minus_expected_entry(self):
        for model in ("M1", "M2"):
            td, tt, vp, dd = load()
            env = ev.make_env(td, tt, vp, cfg(passenger_model=model))
            fare = env.alpha0 + env.alpha1 * env.travel_distance + env.beta1 * env.travel_time
            mu = dd[100]
            p = np.full(16, 1.2)
            h = 1e-5

            def cs(price):
                return ev.passenger_surplus_terms(env, mu, price, fare)
            for j in range(16):
                up, dn = p.copy(), p.copy()
                up[j] += h
                dn[j] -= h
                dcs = (cs(up)[j] - cs(dn)[j]) / (2 * h)
                # passenger payment of zone j in money = p_j * F0 -> d payment / d p = sum_k F0_jk * (market mass) handled via E[D]
                util = env._passenger_decision_context(p)
                if model == "M2":
                    expected = mu[j] * util["passenger_demand_multiplier"][j]
                else:
                    expected = mu[j] * util["passenger_enter_probability"][j]
                expected_money = float((fare[j] * expected).sum())  # sum_k F0_jk E[D_jk]
                self.assertAlmostEqual(dcs, -expected_money, places=6)

    def test_summary_fields_and_switch_counts(self):
        rec, n = run(ev.StaticPolicy(16, 1.0, 0.75), config=dict(driver_decision_period=30))
        m = ev.summarize(rec, n, days=240 / 1440)
        for key in ("driver_income", "take_rate", "driver_hourly", "negative_margin_orders", "switches_per_vehicle_day",
                    "supply_recovery_minutes", "longest_no_sale_minutes", "consumer_surplus", "consumer_surplus_unscaled"):
            self.assertIn(key, m)
        self.assertAlmostEqual(m["take_rate"], 0.25, places=9)  # s = 0.75 -> platform keeps 25 percent


if __name__ == "__main__":
    unittest.main()
