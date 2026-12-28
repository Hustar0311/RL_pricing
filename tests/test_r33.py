"""Round 33 C2: a forecast never reads the future of the real market, and branching never changes the real market."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import r29  # noqa: E402
import r33  # noqa: E402

PLAN = [[1.4] * 4, [0.25] * 4]


@unittest.skipUnless((r29.ROOT.parent / "scenarios" / "supply_binding").exists(), "scenario not available")
class ForecastTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        r29.load_market(Path(cls.folder.name) / "market")
        cls.env, cls.rs, matcher = r29.warmed(7, r29.changes("both_mid", False), PLAN)
        cls.matcher = staticmethod(matcher)                                 # a plain function, not a method

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def predict(self, env, rs, price=1.6):
        return r33.forecast(env, rs, self.matcher, r33.streams(env.num_zone, 7, 0, 1), 0, price, 0.3, PLAN, 60)

    def real(self, env, rs, state):
        np.random.set_state(state)
        day = r29.rates()[0]
        return [r29.minute(env, rs, self.matcher, day[t], 1.4, 0.25) for t in range(60)]

    def test_future_of_the_real_market_does_not_matter(self):
        first = self.predict(self.env, self.rs)
        self.assertEqual(first, self.predict(self.env, self.rs))                # reproducible
        env, rs, _ = r29.clone(self.env, self.rs)
        env.passenger_rng = np.random.default_rng(99)
        env.driver_rng = np.random.default_rng(98)
        env.dropoff_rng = np.random.default_rng(97)
        env.rand_int, env.rand_double = [0] * 100, [0.5] * 100
        rs.seed(96)
        test = r29.MARKET["test_rates"]
        r29.MARKET["test_rates"] = np.full_like(np.asarray(test), np.nan)       # test demand must not be read
        try:
            self.assertEqual(first, self.predict(env, rs))
        finally:
            r29.MARKET["test_rates"] = test

    def test_branching_leaves_the_real_trajectory_alone(self):
        state = np.random.get_state()
        env, rs, _ = r29.clone(self.env, self.rs)
        untouched = self.real(env, rs, state)
        env, rs, _ = r29.clone(self.env, self.rs)
        np.random.set_state(state)
        for price in (2.0, 1.1, 1.6):
            self.predict(env, rs, price)
        self.assertEqual(untouched, self.real(env, rs, np.random.get_state()))


if __name__ == "__main__":
    unittest.main()
