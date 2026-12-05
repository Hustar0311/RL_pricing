import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from center import Platform
from economic_action import ActionSpec
from joint_replay import JointMemory
from sim import Environment

GRID = ROOT / "grid_small_dynamic" / "4" / "4"
N = 16


def grid():
    return (np.load(GRID / "td.npy"), np.load(GRID / "tt.npy"), np.load(GRID / "vp.npy"), np.load(GRID / "dd_train.npy"))


def spec_for(policy, groups=None, **kw):
    return ActionSpec(N, "share", share_policy=policy, share_groups=groups, **kw)


def make_controller(policy="P2", groups=None, period=30, **kw):
    td, tt, vp, dd = grid()
    spec = spec_for(policy, groups, **kw)
    torch.manual_seed(0)
    ctrl = Platform(td, tt, N, option="TD3_MLP", veh_num=len(vp), demand_mean=dd.mean(0), demand_std=dd.std(0),
                    wage_mean=float(np.mean(vp)), wage_std=float(np.std(vp)), T_train=1440, action_mode="share",
                    action_spec=spec, share_period=period, policy_delay=1, position_encode=0)
    ctrl.pricer.initialize(torch.Generator().manual_seed(0))
    return ctrl, spec


def make_env(**kw):
    td, tt, vp, dd = grid()
    cfg = SimpleNamespace(use_passenger_entry_br=False, use_driver_online_br=True, br_random_seed=1, seed=1,
                          action_mode="joint", **kw)
    return Environment(td, tt, vp, N, br_config=cfg)


class ActionSpecShareTests(unittest.TestCase):
    def test_dimensions_n_plus_k_plus_one(self):
        self.assertEqual(spec_for("P2").dimension, N + N + 1)
        groups = tuple(i // 4 for i in range(N))
        self.assertEqual(spec_for("P2", groups).dimension, N + 4 + 1)
        self.assertEqual(spec_for("P1.5").dimension, N + 1 + 1)
        p1 = spec_for("P1")
        self.assertEqual((p1.actor_dimension, p1.dimension), (N, N + 1))

    def test_k1_equals_p15(self):
        a, b = spec_for("P1.5"), spec_for("P2", tuple([0] * N))
        v = np.random.RandomState(0).uniform(-1, 1, a.dimension)
        self.assertEqual(a.dimension, b.dimension)
        np.testing.assert_allclose(a.decode(v).share, b.decode(v).share)
        self.assertTrue(np.allclose(a.decode(v).share, a.decode(v).share[0]))

    def test_share_bounds_and_groups(self):
        groups = tuple(i // 4 for i in range(N))
        spec = spec_for("P2", groups)
        rng = np.random.RandomState(1)
        for _ in range(50):
            share = spec.decode(rng.uniform(-1, 1, spec.dimension)).share
            self.assertTrue(np.all(share >= 0.05 - 1e-12) and np.all(share <= 1.2 + 1e-12))
        v = np.zeros(spec.dimension)
        v[N + 1 + 2] = 0.1  # offset of group 2 only
        share = spec.decode(v).share
        self.assertTrue(np.all(share[8:12] > share[0]) and np.allclose(share[:8], share[0]) and np.allclose(share[12:], share[0]))

    def test_compensation_is_share_times_price_over_delta(self):
        spec = spec_for("P2")
        a = spec.decode(np.random.RandomState(2).uniform(-1, 1, spec.dimension))
        np.testing.assert_allclose(a.compensation, a.share * a.price / 0.75, rtol=1e-12)
        np.testing.assert_allclose(a.compensation * 0.75 / a.price, a.share, rtol=1e-12)

    def test_residual_centre_and_coverage(self):
        spec = spec_for("P2", price_center=(2.0,) * N, share_center=(0.4,) * N)
        a = spec.decode(np.zeros(spec.dimension))
        np.testing.assert_allclose(a.price, 2.0)
        np.testing.assert_allclose(a.share, 0.4)
        v = np.zeros(spec.dimension)
        v[:N] = -1.0  # delta xi = -2 -> xi = clip(log3(2) - 2) = -1  (reaches the lower price bound)
        self.assertTrue(np.allclose(spec.decode(v).price, 1 / 3))
        v[:N] = 1.0
        self.assertTrue(np.allclose(spec.decode(v).price, 3.0))
        lo, hi = np.zeros(spec.dimension), np.zeros(spec.dimension)
        lo[N], hi[N] = -1.0, 1.0
        self.assertAlmostEqual(spec.decode(lo).share[0], 0.05)
        self.assertAlmostEqual(spec.decode(hi).share[0], 1.2)

    def test_s075_reproduces_price_equals_q_path(self):
        spec = spec_for("P1")
        kappa = 2 * (0.75 - 0.05) / (1.2 - 0.05) - 1
        rng = np.random.RandomState(3)
        np.random.seed(0)
        env_a = make_env()
        np.random.seed(0)
        env_b = make_env()
        ctrl = Platform(grid()[0], grid()[1], N)
        for t in range(120):
            price = np.exp(rng.uniform(-1, 1, N))
            demand = rng.poisson(0.4, size=(N, N)).astype(int)
            _, sched_a = ctrl.batch_matching(np.sum(env_a.pass_count, axis=(0, 2)), env_a.veh_count)
            _, sched_b = ctrl.batch_matching(np.sum(env_b.pass_count, axis=(0, 2)), env_b.veh_count)
            q = spec.decode(np.r_[np.log(price) / np.log(3), kappa]).compensation
            np.testing.assert_allclose(q, price, rtol=1e-12)
            ra = env_a.step(demand, sched_a, price, price)       # legacy p = q path
            rb = env_b.step(demand, sched_b, price, q)           # share mode with s = 0.75
            np.testing.assert_allclose(ra, rb, rtol=1e-10, atol=1e-10)
            self.assertAlmostEqual(env_a.avg_profit, env_b.avg_profit, places=9)


class TwoTimescaleTests(unittest.TestCase):
    def test_share_held_between_updates_price_changes_every_minute(self):
        ctrl, spec = make_controller("P2", period=30)
        env = make_env()
        shares, prices = [], []
        for t in range(61):
            a = ctrl.update_action(env, t, "train", True)
            shares.append(a.share.copy())
            prices.append(a.price.copy())
            env.step(np.zeros((N, N), dtype=int), [], a.price, a.compensation)
        for block in (range(0, 30), range(30, 60)):
            for t in block:
                np.testing.assert_array_equal(shares[t], shares[block[0]])
        self.assertFalse(np.allclose(shares[29], shares[30]))
        self.assertFalse(np.allclose(shares[59], shares[60]))
        self.assertGreater(len({tuple(np.round(p, 9)) for p in prices[:30]}), 25)

    def test_exploration_noise_only_on_share_updates(self):
        ctrl, spec = make_controller("P2", period=30)
        ctrl.epsilon = 0.5
        env = make_env()
        ctrl.update_action(env, 0, "train", True)
        held = ctrl.held_share.clone()
        torch.manual_seed(5)
        ctrl.update_action(env, 1, "train", True)
        self.assertTrue(torch.equal(ctrl.prices[:, N:N + spec.share_actor_dim], held))

    def test_replay_records_executed_share(self):
        ctrl, spec = make_controller("P2", period=30)
        env = make_env()
        ctrl.update_action(env, 0, "train", True)
        first = ctrl.prices.clone()
        ctrl.update_action(env, 1, "train", True)
        second = ctrl.prices.clone()
        self.assertTrue(torch.equal(first[:, N:], second[:, N:]))
        self.assertFalse(torch.equal(first[:, :N], second[:, :N]))

    def _fill(self, ctrl, spec, ts, next_ts):
        memory = JointMemory(100, spec.dimension)
        state, image = ctrl.observe(make_env(), True, 0)
        rng = np.random.RandomState(0)
        for t, nt in zip(ts, next_ts):
            action = torch.tensor(rng.uniform(-0.9, 0.9, (1, spec.dimension)), dtype=torch.float32)
            memory.push(state + 0.01 * torch.randn_like(state), image, action, state, image, float(rng.randn()), t, nt)
        return memory

    def test_share_gradient_masked_off_update_times_and_target_uses_held(self):
        ctrl, spec = make_controller("P2", period=30)
        pricer = ctrl.pricer
        seen = {}
        original = pricer.critic_target.forward

        def spy(x, x2d, a, t):
            seen["a"] = a.detach().clone()
            return original(x, x2d, a, t)
        pricer.critic_target.forward = spy
        ts = list(range(1, 17))  # none is a multiple of 30; next t = t+1 (never an update either)
        memory = self._fill(ctrl, spec, ts, [t + 1 for t in ts])
        before = pricer.actor.linears[-1].weight.detach().clone()
        for _ in range(6):
            pricer.update_policy(8, memory, 0)
        self.assertGreater(pricer.update_time, 0)
        after = pricer.actor.linears[-1].weight.detach()
        self.assertTrue(torch.equal(before[N:], after[N:]), "share rows must not move off update times")
        self.assertFalse(torch.equal(before[:N], after[:N]), "price rows must learn")
        # target action share dims == held (executed) share dims of the same transitions
        batch_actions = seen["a"][:, N:N + spec.share_actor_dim]
        self.assertTrue(torch.all(batch_actions.abs() <= 0.9 + 1e-6))
        # now transitions at update times: share rows learn
        ts = [30 * k for k in range(1, 17)]
        memory = self._fill(ctrl, spec, ts, [t + 1 for t in ts])
        before = pricer.actor.linears[-1].weight.detach().clone()
        for _ in range(6):
            pricer.update_policy(8, memory, 0)
        self.assertFalse(torch.equal(before[N:], pricer.actor.linears[-1].weight.detach()[N:]))


class KappaTests(unittest.TestCase):
    def test_kappa_independent_optimizer_not_clipped_and_projected(self):
        ctrl, spec = make_controller("P1")
        pricer = ctrl.pricer
        self.assertIsNotNone(pricer.kappa)
        ids = {id(p) for p in pricer.actor.parameters()}
        self.assertNotIn(id(pricer.kappa.value), ids)
        self.assertEqual(pricer.kappa_optim.param_groups[0]["lr"], 1e-2)
        ts = list(range(1, 17))
        memory = TwoTimescaleTests()._fill(ctrl, spec, ts, [t + 1 for t in ts])
        k0 = float(pricer.kappa.value)
        for _ in range(8):
            pricer.update_policy(8, memory, 0)
        self.assertGreater(pricer.update_time, 0)
        delta = abs(float(pricer.kappa.value) - k0)
        self.assertGreater(delta, 1e-4)
        self.assertLessEqual(delta, 1e-2 * pricer.update_time + 1e-9)  # Adam: <= lr per step
        pricer.kappa.value.data.fill_(5.0)
        pricer.kappa.project()
        self.assertAlmostEqual(float(pricer.kappa.value), 1.2, places=6)

    def test_p1_action_appends_kappa_and_share_is_state_independent(self):
        ctrl, spec = make_controller("P1")
        env = make_env()
        a1 = ctrl.update_action(env, 0, "test", True)
        self.assertEqual(ctrl.prices.shape[1], N + 1)
        np.testing.assert_allclose(a1.share, 0.75, atol=1e-6)
        a2 = ctrl.update_action(env, 7, "test", True)
        np.testing.assert_allclose(a1.share, a2.share)


if __name__ == "__main__":
    unittest.main()


class P0Tests(unittest.TestCase):
    def test_p0_prices_only_and_exact_075(self):
        spec = spec_for("P0")
        self.assertEqual((spec.dimension, spec.actor_dimension, spec.share_actor_dim), (N, N, 0))
        a = spec.decode(np.random.RandomState(4).uniform(-1, 1, N))
        np.testing.assert_array_equal(a.share, 0.75)
        np.testing.assert_array_equal(a.compensation, a.price)  # bitwise q = p

    def test_p0_controller_runs_and_has_no_kappa(self):
        ctrl, spec = make_controller("P0")
        env = make_env()
        a = ctrl.update_action(env, 0, "train", True)
        self.assertIsNone(ctrl.pricer.kappa)
        self.assertEqual(ctrl.prices.shape[1], N)
        np.testing.assert_array_equal(a.compensation, a.price)
