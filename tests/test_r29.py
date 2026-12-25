"""Round 29: the fork engine reproduces the trajectory it was taken from."""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import evaluation as ev  # noqa: E402
import r29  # noqa: E402


class Fork(unittest.TestCase):
    def test_clone_replays_exactly_and_minute_equals_simulate(self):
        n = 3
        tt = np.full((n, n), 3, dtype=int)
        np.fill_diagonal(tt, 1)
        rates = np.full((200, n, n), 0.4)

        def build():
            np.random.seed(5)
            cfg = ev.br_config(5, action_mode="share", behavior_model="chen", driver_decision_period=30, passenger_model="M2",
                               chen_standard_fare=10.0, chen_standard_minutes=4.0, chen_beta_p=0.1, chen_beta_c=0.3,
                               chen_value_dist="lognormal", chen_ratio_window=30, driver_decision_timing="before_dispatch")
            env = ev.make_env(tt * 0.5, tt, np.linspace(0.5, 3.0, 9), cfg)
            env.rand_double = env.rand_double[:700]                 # force a refill from the global stream after the fork
            return env, np.random.RandomState(5), ev.make_matcher(env.travel_time)

        env, rs, matcher = build()
        records = ev.simulate(env, ev.StaticPolicy(n, 1.2, 0.4), rates, 5, matcher)
        env, rs, matcher = build()
        first = [r29.minute(env, rs, matcher, rates[t], 1.2, 0.4) for t in range(100)]
        saved = r29.clone(env, rs)
        rest = [r29.minute(env, rs, matcher, rates[t], 1.2, 0.4) for t in range(100, 200)]
        self.assertEqual(first + rest, [r["profit"] for r in records])
        env2, rs2, _ = r29.clone(saved[0], saved[1])
        np.random.set_state(saved[2])
        self.assertEqual(rest, [r29.minute(env2, rs2, matcher, rates[t], 1.2, 0.4) for t in range(100, 200)])


if __name__ == "__main__":
    unittest.main()
