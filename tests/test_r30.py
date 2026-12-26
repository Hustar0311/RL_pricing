"""Round 30: demand multipliers keep the daily total and are constant within an origin and 2-hour block."""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import r30  # noqa: E402


class Demand(unittest.TestCase):
    def test_total_and_block_factors(self):
        base = np.random.default_rng(0).uniform(0.1, 1.0, (1440, 3, 3))
        out = r30.scaled_demand(base, np.random.default_rng(11))
        self.assertAlmostEqual(out.sum(), base.sum(), places=6)
        ratio = out / base
        self.assertTrue(np.allclose(ratio[:120, 1], ratio[0, 1, 0]))
        self.assertFalse(np.isclose(ratio[0, 1, 0], ratio[120, 1, 0]))


if __name__ == "__main__":
    unittest.main()
