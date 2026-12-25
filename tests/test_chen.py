"""Round 28: the Chen-style behaviour model, its edge cases and its default-off switch."""
import math
import os
import sys
import types
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import chen  # noqa: E402
import evaluation as ev  # noqa: E402

CFG = dict(chen.DEFAULTS)


def env_for(**kw):
    n = 3
    tt = np.full((n, n), 3, dtype=int)
    np.fill_diagonal(tt, 1)
    np.random.seed(0)
    cfg = dict(action_mode="share", behavior_model="chen", driver_decision_period=1, passenger_model="M2",
               chen_standard_fare=10.0, chen_standard_minutes=4.0)
    cfg.update(kw)
    return ev.make_env(tt * 0.5, tt, np.linspace(0.5, 3.0, 9), ev.br_config(0, **cfg))


class Choice(unittest.TestCase):
    def test_zero_error_is_the_threshold_rule_with_half_on_a_tie(self):
        np.testing.assert_array_equal(chen.probability([-1e-12, 0.0, 1e-12], 0.0), [0.0, 0.5, 1.0])
        small = chen.probability([-0.3, 0.0, 0.3], 1e-6)
        np.testing.assert_allclose(small, [0.0, 0.5, 1.0], atol=1e-12)

    def test_inertia_offset_only_moves_the_tie_at_zero_error(self):
        p = chen.probability([-1.0, 0.0, 1.0], 0.0, offset=1.85)
        np.testing.assert_allclose(p, [0.0, 1.0 / (1.0 + math.exp(-1.85)), 1.0])

    def test_logit_values(self):
        self.assertAlmostEqual(float(chen.probability(-1.0, 1.0)), 1.0 / (1.0 + math.e))
        with self.assertRaises(ValueError):
            chen.probability(0.0, -0.1)


class Ratios(unittest.TestCase):
    def test_no_vehicle_no_order_and_neither(self):
        np.testing.assert_array_equal(chen.congestion([3, 0, 0, 4], [0, 5, 0, 2]), [np.inf, 0.0, 0.0, 2.0])
        self.assertEqual([chen.opportunity(3, 0), chen.opportunity(0, 5), chen.opportunity(0, 0), chen.opportunity(2, 4), chen.opportunity(9, 3)],
                         [0.0, 0.0, 0.0, 0.5, 1.0])

    def test_nobody_enters_without_vehicles_while_requests_wait(self):
        for dist in ("common", "lognormal"):
            for beta in (0.0, 2.0):
                p = chen.entry_probability([1.0, 1.0], [np.inf, 0.0], beta, dict(CFG, chen_value_dist=dist))
                self.assertEqual(p[0], 0.0)
                self.assertGreater(p[1], 0.0)


class Valuation(unittest.TestCase):
    def test_common_value(self):
        p = chen.entry_probability([1.5, 2.0, 2.5], [0.0, 0.0, 0.0], 0.0, CFG)
        np.testing.assert_array_equal(p, [1.0, 0.5, 0.0])

    def test_lognormal_matches_the_anchor_rate_and_elasticity(self):
        cfg = dict(CFG, chen_value_dist="lognormal")
        at = lambda price, beta=0.0: float(chen.entry_probability([price], [0.0], beta, cfg)[0])
        self.assertAlmostEqual(at(1.0), 1.0 / (1.0 + math.exp(-1.0)), delta=0.002)     # M2 anchor share sigma(1)
        self.assertAlmostEqual((at(1.001) - at(0.999)) / 0.002 / at(1.0), -1.0, delta=0.02)
        self.assertAlmostEqual(at(1.0, 1e-4), at(1.0), delta=0.02)                      # quadrature meets the closed form


class InTheSimulator(unittest.TestCase):
    def test_reservation_conversion(self):
        self.assertAlmostEqual(float(chen.reservation(5.0, 0.75, 4.0, 10.0)), 1.5)
        fare, minutes = chen.standard_order(np.zeros((2, 2)), np.array([[1, 3], [3, 1]]), np.array([[0, 1], [0, 0]]))
        self.assertEqual((fare, minutes), (2.0 + 0.4 * 3, 3.0))

    def test_default_is_the_calibrated_model(self):
        n = 3
        tt = np.ones((n, n), dtype=int)
        env = ev.make_env(tt * 0.5, tt, np.ones(6), ev.br_config(0))
        self.assertEqual(env.behavior_model, "calibrated")

    def test_driver_choice_counts_the_deciding_driver(self):
        env = env_for(chen_beta_p=0.0)
        env.chen_history.clear()
        env.chen_waiting, env.chen_vehicles = np.array([2.0, 0.0, 4.0]), np.array([4.0, 0.0, 0.0])
        env.compensation_multipliers[0] = 2.0                        # pay = 0.75 * 2 = 1.5 standard orders
        need = lambda vp: 0.75 * vp * 4.0 / 10.0
        vp = 0.6 / need(1.0)                                         # b = 0.6
        self.assertEqual(env.driver_online_probability(vp, True, 0, counted=True), 1.0)    # 1.5 * 2/4 = 0.75 > 0.6
        self.assertEqual(env.driver_online_probability(vp * 1.01, False, 0, counted=False), 0.0)  # 1.5 * 2/5 = 0.60 < b
        self.assertEqual(env.driver_online_probability(vp * 0.99, False, 0, counted=False), 1.0)
        self.assertEqual(env.driver_online_probability(vp, False, 1, counted=False), 0.0)  # nobody waiting
        self.assertEqual(env.driver_online_probability(vp, False, 2, counted=False), 1.0)  # empty zone, orders waiting

    def test_a_tie_goes_online_half_the_time(self):
        env = env_for(chen_beta_p=0.0)
        env.chen_history.clear()
        env.chen_waiting, env.chen_vehicles = np.zeros(3), np.zeros(3)
        self.assertEqual(env.driver_online_probability(0.0, True, 0), 0.5)                  # b = 0 and no order: U = 0

    def test_runs_a_day_and_high_pay_keeps_more_drivers(self):
        rates = np.full((120, 3, 3), 0.3)
        online = []
        for share in (0.15, 0.9):
            np.random.seed(1)
            env = env_for(chen_beta_p=0.25, chen_beta_c=0.25, driver_decision_period=30)
            rec = ev.simulate(env, ev.StaticPolicy(3, 1.0, share), rates, 1, ev.make_matcher(env.travel_time))
            online.append(np.mean([r["active"] for r in rec]))
            self.assertTrue(np.isfinite(sum(r["profit"] for r in rec)))
        self.assertGreater(online[1], online[0])

    def test_inertia_switch_changes_the_offset(self):
        env = env_for(chen_beta_p=0.5, chen_inertia=True, driver_kappa_delta=3.7)
        env.chen_history.clear()
        env.chen_waiting, env.chen_vehicles = np.ones(3), np.ones(3)
        self.assertGreater(env.driver_online_probability(1.0, True, 0), env.driver_online_probability(1.0, False, 0))
        env.chen["chen_inertia"] = False
        self.assertEqual(env.driver_online_probability(1.0, True, 0), env.driver_online_probability(1.0, False, 0))

    def test_participation_constant_defaults_to_zero_and_adds_to_the_net_utility(self):
        env = env_for(chen_beta_p=0.0)
        env.chen_history.clear()
        env.chen_waiting, env.chen_vehicles = np.zeros(3), np.zeros(3)
        self.assertEqual(env.chen["chen_constant"], 0.0)
        self.assertEqual(env.driver_online_probability(1.0, True, 0), 0.0)                  # b = 0.3, no order
        env.chen["chen_constant"] = 0.31
        self.assertEqual(env.driver_online_probability(1.0, True, 0), 1.0)

    def test_switch_cost_matches_the_old_inertia_at_positive_error_and_is_defined_at_zero(self):
        beta, kappa = 0.0318, 3.7
        h = beta * kappa / 2.0
        rates = np.full((180, 3, 3), 0.3)

        def run(**kw):
            np.random.seed(1)
            env = env_for(driver_decision_period=30, driver_kappa_delta=kappa, **kw)
            rec = ev.simulate(env, ev.StaticPolicy(3, 1.0, 0.4), rates, 1, ev.make_matcher(env.travel_time))
            return [(r["profit"], r["active"], r["served"]) for r in rec]

        for bp in (beta, 0.5):
            self.assertEqual(run(chen_beta_p=bp, chen_inertia=True), run(chen_beta_p=bp, chen_switch_cost=bp * kappa / 2.0))
        self.assertEqual(run(chen_beta_p=beta), run(chen_beta_p=beta, chen_switch_cost=0.0))
        env = env_for(chen_beta_p=0.0, chen_switch_cost=h)
        env.chen_history.clear()
        env.chen_waiting, env.chen_vehicles = np.zeros(3), np.zeros(3)
        env.chen["chen_constant"] = 0.3 - h / 2.0                       # b = 0.3, no order: U = -h / 2
        self.assertEqual(env.driver_online_probability(1.0, True, 0), 1.0)
        self.assertEqual(env.driver_online_probability(1.0, False, 0), 0.0)

    def test_cached_lognormal_entry_equals_the_direct_average(self):
        cfg = dict(CFG, chen_value_dist="lognormal", chen_value_mu=0.25, chen_value_sigma=0.451)
        price, rho = np.array([1.0, 1.55, 2.0]), np.array([0.0, 0.5, 3.0])
        values = np.exp(0.25 + 0.451 * chen.NORMAL_NODES)
        cost = price + cfg["chen_wait"] * rho ** 2
        np.testing.assert_array_equal(chen.entry_probability(price, rho, 0.34, cfg),
                                      chen.probability(values[None, :] - cost[:, None], 0.34).mean(1))


if __name__ == "__main__":
    unittest.main()
