import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
import r29  # noqa: E402
import r34  # noqa: E402


class DemandTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = r29.MARKET
        rate = np.full((1440, 4, 4), 0.05)
        r29.MARKET = dict(train_rates=rate, test_rates=3 * np.ones_like(rate))

    @classmethod
    def tearDownClass(cls):
        r29.MARKET = cls.saved

    def test_batched_orders_come_in_threes_and_single_orders_do_not(self):
        _, batched = r34.demand("batched", 1)
        _, single = r34.demand("single", 1)
        self.assertEqual(batched.shape, (1440 + 240, 4, 4))
        self.assertTrue(np.all(batched % 3 == 0))
        self.assertTrue(np.any(single % 3 != 0))
        for day in (batched, single):
            self.assertAlmostEqual(day.mean(), 0.05, delta=0.005)

    def test_reproducible_and_independent_draws(self):
        warm, day = r34.demand("single", 1, 2)
        np.random.seed(0)
        np.random.random(100)                  # the draw does not depend on the global random state
        again = r34.demand("single", 1, 2)
        np.testing.assert_array_equal(warm, again[0])
        np.testing.assert_array_equal(day, again[1])
        self.assertTrue(np.any(warm != day[:1440]))
        self.assertTrue(np.any(day[:240] != day[1440:]))
        self.assertTrue(np.any(day != r34.demand("single", 1, 3)[1]))
        self.assertTrue(np.any(day != r34.demand("single", 2, 2)[1]))


class PlanTest(unittest.TestCase):
    class Env:
        def __init__(self):
            self.veh_profiles, self.active_veh, self.num_zone = np.zeros(10), 5, 2
            self.veh_count, self.pass_count = np.array([2, 1]), np.zeros((2, 2, 1))

    def test_state_plan_is_held_for_half_an_hour_and_clipped(self):
        env = self.Env()
        plan = r34.Plan(dict(ab=[[1.0, 0, 0, 0, 2.0, 0, 0], [0.9, 0, 0, 0, 0, 0, 0]]), 2)
        first = plan(env, 0)
        self.assertEqual(first, (2.0, 0.75))   # price 1 + 2 * online share 0.5; share clipped to the upper bound
        env.active_veh = 1
        self.assertEqual(plan(env, 29), first)
        self.assertAlmostEqual(plan(env, 30)[0], 1.2)

    def test_fixed_state_replaces_the_observed_one(self):
        fixed = [[1.0, 0, 0, 0, 0.5, 0, 0]] * 48
        plan = r34.Plan(dict(ab=[[1.0, 0, 0, 0, 1.0, 0, 0], [0.2] + [0] * 6], fixed=fixed), 2)
        env = self.Env()
        env.active_veh = 9
        self.assertEqual(plan(env, 0), (1.5, 0.2))


if __name__ == "__main__":
    unittest.main()
