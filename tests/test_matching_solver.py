import itertools
import unittest

import numpy as np

from center import solve_dense


def brute(costs):
    n, m = costs.shape
    best = (0, 0.0)
    k = min(n, m)
    for kk in range(k, -1, -1):
        found = None
        for rows in itertools.combinations(range(n), kk):
            for cols in itertools.permutations(range(m), kk):
                c = [costs[r, cc] for r, cc in zip(rows, cols)]
                if any(np.isnan(x) for x in c):
                    continue
                tot = float(sum(c))
                if found is None or tot < found:
                    found = tot
        if found is not None:
            return kk, found
    return best


class MatchingSolverTest(unittest.TestCase):
    def check(self, costs):
        r, c = solve_dense(costs)
        self.assertEqual(len(set(r)), len(r))
        self.assertEqual(len(set(c)), len(c))
        self.assertFalse(np.isnan(costs[r, c]).any())
        k, tot = brute(costs)
        self.assertEqual(len(r), k)
        self.assertAlmostEqual(float(costs[r, c].sum()), tot, places=9)

    def test_random_with_nan_vs_bruteforce(self):
        rng = np.random.RandomState(0)
        for _ in range(60):
            n, m = rng.randint(1, 5), rng.randint(1, 5)
            costs = rng.randint(0, 16, size=(n, m)).astype(float)
            costs[rng.rand(n, m) < 0.45] = np.nan
            self.check(costs)

    def test_full_nan_row_and_column(self):
        costs = np.array([[np.nan, np.nan, np.nan], [1.0, 5.0, 2.0], [3.0, 1.0, 9.0]])
        self.check(costs)
        costs = np.array([[np.nan, 1.0, 2.0], [np.nan, 3.0, 1.0], [np.nan, 4.0, 4.0]])
        self.check(costs)

    def test_cardinality_beats_cost(self):
        # cheap single edge must not block a larger feasible matching
        costs = np.array([[1.0, np.nan], [2.0, 15.0]])
        r, c = solve_dense(costs)
        self.assertEqual(len(r), 2)

    def test_no_feasible_edge_returns_empty(self):
        r, c = solve_dense(np.full((3, 2), np.nan))
        self.assertEqual(len(r), 0)
        self.assertEqual(len(c), 0)
        r, c = solve_dense(np.zeros((0, 3)))
        self.assertEqual(len(r), 0)

    def test_no_nan_identical_to_scipy(self):
        from scipy.optimize import linear_sum_assignment
        rng = np.random.RandomState(1)
        for shape in [(4, 7), (7, 4), (6, 6)]:
            costs = rng.rand(*shape) * 15
            a = solve_dense(costs)
            b = linear_sum_assignment(costs)
            self.assertTrue(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]))


if __name__ == '__main__':
    unittest.main()
