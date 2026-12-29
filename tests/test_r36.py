"""Round 36: the driver-phase switch and the pooled search step."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from sim import Environment  # noqa: E402
import r36  # noqa: E402


def phases(vehicles, period, **extra):
    zones = 4
    env = Environment(np.ones((zones, zones)), np.ones((zones, zones), dtype=int), [1.0] * vehicles, zones,
                      br_config=SimpleNamespace(br_random_seed=3, driver_decision_period=period, **extra))
    return env.driver_phase


class Round36Test(unittest.TestCase):
    def test_phase_switch_off_keeps_the_old_layout(self):
        for vehicles, period in ((32, 60), (32, 30), (32, 10)):
            old = phases(vehicles, period)
            np.testing.assert_array_equal(old, phases(vehicles, period, driver_phase_spread=False))
            np.testing.assert_array_equal(np.sort(old), np.sort(np.arange(vehicles) % period))

    def test_phase_switch_on_spreads_over_the_period(self):
        spread = phases(32, 60, driver_phase_spread=True)
        np.testing.assert_array_equal(np.sort(spread), np.arange(32) * 60 // 32)
        decision_minute = (-spread) % 60
        self.assertEqual(int((decision_minute < 30).sum()), 16)
        np.testing.assert_array_equal(np.argsort(spread), np.argsort(phases(32, 60)))     # same random order of drivers

    def test_pooled_step_finds_an_exact_quadratic(self):
        value = lambda p, s: -400 * (p - 1.6) ** 2 - 3000 * (s - 0.32) ** 2 + 100 * (p - 1.6) * (s - 0.32)
        theta = r36.path_of(value, [[1.3] * 4, [0.25] * 4], 8, "pooled")
        self.assertLess(np.abs(theta[0] - 1.6).max(), 0.01)
        self.assertLess(np.abs(theta[1] - 0.32).max(), 0.005)

    def test_pooled_step_ignores_points_outside_the_box(self):
        cands = r36.r29.candidates_of([[1.5] * 4, [0.3] * 4], 2)
        near = [[-(p - 1.6) ** 2 - (s - 0.3) ** 2 for p, s in row] for row in cands]
        far = [[(3.0, 0.7)] * 13] * 4
        alone = r36.pooled_step([(cands, near)], [[1.5] * 4, [0.3] * 4])[0]
        both = r36.pooled_step([(far, [[1e6] * 13] * 4), (cands, near)], [[1.5] * 4, [0.3] * 4])[0]
        np.testing.assert_allclose(alone, both)

    def test_seed_blocks_do_not_overlap(self):
        blocks = [r36.search_seeds(*s) for s in r36.SEARCHES]
        blocks += [tuple(range(r36.dday_first(n), r36.dday_first(n) + 400)) for n in range(len(r36.DDAYS))]
        blocks += [tuple(range(v, v + r36.EVAL_DAYS)) for v in r36.EVAL_BASE.values()]
        blocks += [r36.C2_CONSTANT_SEEDS, r36.NOISE_SEEDS, r36.SELF_SEEDS]
        seeds = [s for block in blocks for s in block]
        self.assertEqual(len(seeds), len(set(seeds)))
        self.assertGreater(min(seeds), 9200)


if __name__ == "__main__":
    unittest.main()
