"""Round 24: the fork of the simulator is exact and the payback reading is right."""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import evaluation as ev  # noqa: E402
import r24_payback as R  # noqa: E402


def small_world(seed=7):
    n = 4
    tt = np.full((n, n), 3, dtype=int)
    np.fill_diagonal(tt, 1)
    np.random.seed(seed)
    cfg = ev.br_config(seed, action_mode="share", use_passenger_entry_br=True, use_driver_online_br=True,
                       driver_decision_period=30, driver_decision_timing="before_dispatch", passenger_model="M2")
    env = ev.make_env(tt * 0.5, tt, np.linspace(1.0, 9.0, 12), cfg)
    rates = np.full((200, n, n), 0.15)
    return R.World(env, np.random.RandomState(seed), ev.make_matcher(tt), rates)


class Fork(unittest.TestCase):
    def test_equal_branches_are_identical_and_match_the_unforked_run(self):
        straight = small_world()
        expected = [straight.step(t, 0.3) for t in range(150)]
        world = small_world()
        for t in range(60):
            world.step(t, 0.3)
        saved = np.random.get_state()
        twins = []
        for _ in range(2):
            np.random.set_state(saved)
            twin = world.fork()
            twins.append([twin.step(t, 0.3) for t in range(60, 150)])
        self.assertEqual(twins[0], twins[1])
        np.testing.assert_array_equal(np.asarray(twins[0]), np.asarray(expected[60:]))

    def test_a_share_change_reaches_only_its_branch(self):
        world = small_world()
        for t in range(30):
            world.step(t, 0.3)
        saved = np.random.get_state()
        pay = []
        for share in (0.35, 0.25):
            np.random.set_state(saved)
            twin = world.fork()
            pay.append(sum(twin.step(t, share if t < 60 else 0.3)[3] for t in range(30, 150)))
        self.assertGreater(pay[0], pay[1])

    def test_payback_reading(self):
        self.assertEqual(R.payback(np.array([-1.0, -2.0, 0.5, 1.0])), dict(first_loss=1, payback_minute=3, negative_again=False))
        self.assertEqual(R.payback(np.array([0.0, -2.0, 0.0, -1.0])), dict(first_loss=2, payback_minute=3, negative_again=True))
        self.assertEqual(R.payback(np.array([-1.0, -2.0])), dict(first_loss=1, payback_minute=None, negative_again=False))


if __name__ == "__main__":
    unittest.main()
