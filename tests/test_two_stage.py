"""Round 27 A1: the two-period models against the numbers written in 1223方案调整.md."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import two_stage as T  # noqa: E402


class TwoStage(unittest.TestCase):
    def test_two_tier_table(self):
        rows = [T.two_tier(d) for d in (40, 70, 80, 90, 120)]
        self.assertEqual([r["served_low"] for r in rows], [40, 60, 60, 60, 60])
        self.assertEqual([r["served_high"] for r in rows], [40, 70, 80, 90, 90])
        self.assertEqual([r["net_of_paying_more"] for r in rows], [-200, -100, 0, 100, 100])
        self.assertEqual([r["advantage"] for r in rows], [0, 0, 0, 100, 100])
        self.assertEqual(T.two_tier(80)["choice"], "low")     # a tie takes the low reward

    def test_continuous_reward(self):
        x, gain = T.continuous_optimum(70)
        self.assertAlmostEqual(x, 1.0 / 3.0)
        self.assertAlmostEqual(gain, 100.0 / 3.0)
        for demand in (40, 70, 85, 120):                       # no grid point beats the formula
            x, gain = T.continuous_optimum(demand)
            self.assertLessEqual(max(T.continuous_profit(i / 3000.0, demand) for i in range(3001)), gain + 1e-9)

    def test_delayed_return(self):
        self.assertAlmostEqual(T.delayed_value(1.0, 0.99, 240), -173.1, delta=0.1)
        self.assertAlmostEqual(T.delayed_value(1.0, 0.999, 240), 36.0, delta=0.1)
        self.assertEqual(T.delayed_optimum(0.99, 240)[0], 0.0)
        self.assertEqual(T.delayed_optimum(0.999, 240)[0], 1.0)
        for k in (30, 120, 240):
            for g in (0.99, 0.999):
                self.assertEqual(T.delayed_optimum(g, k)[0], float(g ** k * 300 > 200))

    def test_logit_retention_table(self):
        for theta, value in ((0.0, 0.0), (0.5, 10.12), (1.0, 14.97), (2.0, 10.86), (5.0, 4.89)):
            self.assertAlmostEqual(T.retention_gain(theta), value, delta=0.005)

    def test_tie_at_zero_error(self):
        self.assertEqual([T.choice_probability(u, 0.0) for u in (-1e-12, 0.0, 1e-12)], [0.0, 0.5, 1.0])

    def test_four_cell_identities(self):
        for beta in ((0.5, 0.5), (1.0, 0.25)):
            out = T.four_cells(beta)
            for sides in (1, 2):
                self.assertAlmostEqual(out[sides]["I"], out[sides]["I_from_G"], places=6)
                p = out[sides]["profits"]                      # exact forward-looking play cannot lose to myopic play
                self.assertGreaterEqual(p["D_beta"] + 1e-9, p["S_beta"])
                self.assertGreaterEqual(p["D_fr"] + 1e-9, p["S_fr"])
            self.assertAlmostEqual(out["I_two_minus_one"], out["I_two_minus_one_from_A"], places=6)
            for h in ("S", "D"):                               # two-sided includes the fixed reward
                if h == "D":
                    self.assertGreaterEqual(out["A"][h]["beta"], -1e-9)

    def test_one_sided_uses_the_standard_reward(self):
        for forward in (False, True):
            r = T.solve((0.5, 0.5), 1, forward)
            self.assertEqual((r["reward1"], r["reward2"]), (T.W_STD, T.W_STD))
        self.assertIn(T.W_STD, T.DEFAULT["rewards"])
        self.assertEqual(T.solve((0.5, 0.5), 2, False)["reward1"], min(T.DEFAULT["rewards"]))   # nothing ties pay to today's supply


if __name__ == "__main__":
    unittest.main()
