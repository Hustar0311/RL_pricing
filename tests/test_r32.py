import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import r32  # noqa: E402


class Grids(unittest.TestCase):
    def test_rules(self):
        shares = np.array([.1, .2, .2, .2, .1, .1, .1])
        for n in (4, 8, 12):
            td = r32.manhattan(n)
            to = r32.destination_matrix(td, shares)
            np.testing.assert_allclose(to.sum(1), 1.0)
            corner = [to[0, td[0] == d].sum() for d in range(7)]
            np.testing.assert_allclose(corner, shares)              # a corner of every grid has all of 0..6
        self.assertEqual(sorted(r32.FOLD), sorted([0, 1, 2, 3] * 3))
        self.assertEqual(r32.FOLD[:8], (0, 1, 2, 3, 3, 2, 1, 0))     # mirrored, so neighbours stay neighbours


if __name__ == "__main__":
    unittest.main()
