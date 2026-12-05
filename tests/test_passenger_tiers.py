import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from main import get_arguments
from sim import Environment

GRID = ROOT / "grid_small_dynamic" / "4" / "4"


def env_with(**kw):
    td, tt, vp = (np.load(GRID / n) for n in ("td.npy", "tt.npy", "vp.npy"))
    base = dict(use_passenger_entry_br=True, use_driver_online_br=False, br_random_seed=3, seed=3,
                passenger_model="M2", passenger_wait_sensitivity=0.1)
    base.update(kw)
    return Environment(td, tt, vp, 16, br_config=SimpleNamespace(**base))


class PassengerTierTests(unittest.TestCase):
    def test_anchor_slope_is_3p72(self):
        self.assertAlmostEqual(env_with().anchor_slope, 3.7183, places=3)

    def test_m2_matches_original_level_and_elasticity_at_p1(self):
        env = env_with()
        mult = lambda p: env._passenger_decision_context(np.full(16, p))["passenger_demand_multiplier"][0]
        self.assertAlmostEqual(mult(1.0), 1.0, places=12)
        eps = (np.log(mult(1.0 + 1e-6)) - np.log(mult(1.0 - 1e-6))) / (np.log(1.0 + 1e-6) - np.log(1.0 - 1e-6))
        self.assertAlmostEqual(eps, -1.0, places=5)
        self.assertGreater(mult(0.5), 1.0)  # multiplier above one is allowed (not a probability)

    def test_m2_expected_entry_and_potential_market(self):
        env = env_with()
        potential = np.full((16, 16), 40)
        draws = np.mean([env.apply_passenger_bounded_rationality(potential, np.full(16, 0.6)).sum()
                         for _ in range(300)])
        expected = 40 * 16 * 16 * env._passenger_decision_context(np.full(16, 0.6))["passenger_demand_multiplier"][0]
        self.assertAlmostEqual(draws / expected, 1.0, delta=0.01)
        self.assertGreater(draws, potential.sum())  # entry can exceed the potential demand at p < 1

    def test_m1_never_exceeds_potential(self):
        env = env_with(passenger_model="M1")
        potential = np.full((16, 16), 40)
        out = env.apply_passenger_bounded_rationality(potential, np.full(16, 0.3))
        self.assertTrue(np.all(out <= potential))

    def test_cli_passenger_model_sets_entry_flag_and_single_side_switches(self):
        self.assertTrue(get_arguments(["--passenger_model", "M2"]).use_passenger_entry_br)
        a = get_arguments(["--passenger_model", "M0", "--use_driver_online_br"])
        self.assertFalse(a.use_passenger_entry_br)
        self.assertTrue(a.use_driver_online_br)  # driver-only control
        b = get_arguments(["--use_passenger_entry_br"])
        self.assertTrue(b.use_passenger_entry_br and not b.use_driver_online_br)  # passenger-only control

    def test_driver_only_keeps_passenger_deterministic(self):
        env = env_with(use_passenger_entry_br=False, use_driver_online_br=True)
        potential = np.full((16, 16), 7)
        self.assertTrue(np.array_equal(env.apply_passenger_bounded_rationality(potential, np.full(16, 0.4)), potential))

    def test_passenger_only_keeps_driver_threshold_rule(self):
        env = env_with(use_passenger_entry_br=True, use_driver_online_br=False)
        env.avg_profit = 1.0
        self.assertEqual(env.driver_online_probability.__self__.use_driver_online_br, False)
        self.assertTrue(env.driver_utility(0.9) >= 0 and env.driver_utility(1.1) < 0)


if __name__ == "__main__":
    unittest.main()
