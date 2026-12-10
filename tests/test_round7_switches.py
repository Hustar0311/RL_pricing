import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import main as main_mod
from test_share_action import N, TwoTimescaleTests, make_controller, make_env, spec_for


class ResidualClipTest(unittest.TestCase):
    def test_clip_bounds_offset_and_default_off(self):
        kw = dict(price_center=(1.2,) * N, share_center=(0.3,) * N)
        big = np.zeros(N + 2); big[N] = 1.0
        off, clipped = spec_for("P1.5", **kw), spec_for("P1.5", share_residual_clip=0.2, **kw)
        self.assertGreater(abs(off.decode(big).share[0] - 0.3), 0.5)
        np.testing.assert_allclose(clipped.decode(big).share, 0.5)
        self.assertNotIn("share_residual_clip", off.metadata())
        small = np.zeros(N + 2); small[N] = 0.05
        np.testing.assert_allclose(off.decode(small).share, clipped.decode(small).share)

    def test_default_flags(self):
        a = main_mod.get_arguments(["--data_folder", "x"])
        self.assertEqual((a.share_residual_clip, a.share_noise_scale, a.share_actor_lr_scale, a.crn_test, a.log_action_stats), (0.0, 1.0, 1.0, False, False))


class NoiseScaleTest(unittest.TestCase):
    def _share_dims(self, scale):
        ctrl, spec = make_controller("P2", period=30)
        ctrl.epsilon = 0.5
        if scale is not None:
            ctrl.share_noise_scale = scale
        env = make_env()
        torch.manual_seed(3)
        ctrl.update_action(env, 0, "train", True)
        return ctrl.held_share.clone(), ctrl, env

    def test_scale_zero_removes_share_noise_default_unchanged(self):
        base, _, _ = self._share_dims(None)
        same, _, _ = self._share_dims(1.0)
        self.assertTrue(torch.equal(base, same))
        none, ctrl, env = self._share_dims(0.0)
        with torch.no_grad():
            det = ctrl.pricer.select_action(*[x[None] for x in ctrl.observe(env, True, 0)], torch.tensor([[0]])).clamp(-1, 1)
        self.assertTrue(torch.allclose(none, det[:, N:N + none.shape[1]], atol=1e-6))


class ActorLrScaleTest(unittest.TestCase):
    def test_scale_zero_freezes_share_rows(self):
        ctrl, spec = make_controller("P2", period=30)
        ctrl.pricer.share_actor_lr_scale = 0.0
        ts = [30 * k for k in range(1, 17)]
        memory = TwoTimescaleTests()._fill(ctrl, spec, ts, [t + 1 for t in ts])
        before = ctrl.pricer.actor.linears[-1].weight.detach().clone()
        for _ in range(6):
            ctrl.pricer.update_policy(8, memory, 0)
        after = ctrl.pricer.actor.linears[-1].weight.detach()
        self.assertTrue(torch.equal(before[N:], after[N:]))
        self.assertFalse(torch.equal(before[:N], after[:N]))


if __name__ == "__main__":
    unittest.main()


class PeriodCentreTest(unittest.TestCase):
    def test_period_centres(self):
        from economic_action import ActionSpec
        N = 4
        pc = tuple(tuple([p] * N) for p in (1.0, 1.5, 2.0, 2.5))
        sc = tuple(tuple([s] * N) for s in (0.2, 0.3, 0.4, 0.5))
        spec = ActionSpec(N, "share", share_policy="P1.5", price_center=pc, share_center=sc, center_periods=4)
        zero = np.zeros(spec.dimension)
        for t, (p, s) in ((0, (1.0, 0.2)), (359, (1.0, 0.2)), (360, (1.5, 0.3)), (1000, (2.5 if False else 2.0, 0.4)), (1439, (2.5, 0.5)), (1440 + 721, (2.0, 0.4))):
            a = spec.decode(zero, t)
            np.testing.assert_allclose(a.price, p, rtol=1e-9)
            np.testing.assert_allclose(a.share, s, rtol=1e-9)
        with self.assertRaises(ValueError):
            spec.decode(zero)
        self.assertEqual(spec.metadata()["center_periods"], 4)
