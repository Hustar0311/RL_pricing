import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from sim import Environment
from center import Platform
from test_driver_v2 import make_args, load_grid
from test_earnings_signal import GOLDEN, CASES, digest
from test_state_dependence import run


def make_env(period, **kw):
    np.random.seed(11)
    td, tt, vp, dd = load_grid()
    n = td.shape[0]
    env = Environment(td, tt, vp, n, br_config=make_args(driver_decision_period=period, **kw))
    return env, Platform(td, tt, n), n


def busy_car(env, pending, period):
    """Put an online idle car into a one-minute trip; return it (decision pending or due at the arrival minute)."""
    v = next(x for x in env.veh_list if x.state == 0)
    env.veh_count[v.loc] -= 1
    env.veh_queue[v.loc].remove(v)
    v.state, v.remaining_time = 1, 1
    if period > 1:
        # no decision due at this minute unless asked: phase chosen so that (clock + phase) % period != 0
        env.driver_phase[v.id] = (-env.clock + 1) % period
    v.decision_pending = pending
    return v


def one_step(env, ctrl, n, schedule=None):
    if schedule is None:
        schedule = []
    return env.step(np.zeros((n, n), dtype=int), schedule, np.ones(n))


class DecisionTimingTest(unittest.TestCase):
    def test_default_and_legacy_are_step_identical_to_golden(self):
        for name, kw in CASES.items():
            self.assertEqual(digest(**kw), GOLDEN[name], name)
            self.assertEqual(digest(driver_decision_timing="legacy", driver_dropoff_decision_prob=0.3, **kw), GOLDEN[name], name)

    def test_q_zero_equals_legacy(self):
        for name, kw in CASES.items():
            a = run(steps=240, **kw)[1]
            b = run(steps=240, driver_decision_timing="before_dispatch", driver_dropoff_decision_prob=0.0, **kw)[1]
            self.assertEqual(a, b, name)

    def test_pending_car_with_zero_stay_probability_goes_offline_on_arrival(self):
        env, ctrl, n = make_env(30)
        env.driver_online_probability = lambda *a, **k: 0.0
        env.driver_decision_timing = "before_dispatch"
        v = busy_car(env, True, 30)
        active = env.active_veh
        one_step(env, ctrl, n)
        self.assertEqual(v.state, 2)
        self.assertNotIn(v, env.veh_queue[v.loc])
        self.assertEqual(env.active_veh, active - 1)
        self.assertFalse(v.decision_pending)

    def test_legacy_keeps_the_car_in_queue_with_pending_decision(self):
        env, ctrl, n = make_env(30)
        env.driver_online_probability = lambda *a, **k: 0.0
        v = busy_car(env, True, 30)
        one_step(env, ctrl, n)
        self.assertEqual(v.state, 0)
        self.assertIn(v, env.veh_queue[v.loc])
        self.assertTrue(v.decision_pending)

    def test_arrival_with_certain_stay_keeps_car_available(self):
        env, ctrl, n = make_env(30)
        env.driver_online_probability = lambda *a, **k: 1.0
        env.driver_decision_timing = "before_dispatch"
        v = busy_car(env, True, 30)
        one_step(env, ctrl, n)
        self.assertEqual(v.state, 0)
        self.assertFalse(v.decision_pending)

    def test_no_decision_when_nothing_is_due(self):
        env, ctrl, n = make_env(30)
        env.driver_online_probability = lambda *a, **k: 0.0
        env.driver_decision_timing = "before_dispatch"
        v = busy_car(env, False, 30)
        one_step(env, ctrl, n)
        self.assertEqual(v.state, 0)

    def test_every_minute_is_a_decision_minute_when_td_is_one(self):
        env, ctrl, n = make_env(1)
        env.driver_online_probability = lambda *a, **k: 0.0
        env.driver_decision_timing = "before_dispatch"
        v = busy_car(env, False, 1)
        one_step(env, ctrl, n)
        self.assertEqual(v.state, 2)
        env2, ctrl2, n2 = make_env(1)
        env2.driver_online_probability = lambda *a, **k: 0.0
        v2 = busy_car(env2, False, 1)
        one_step(env2, ctrl2, n2)
        self.assertEqual(v2.state, 0)   # legacy decides one minute later, after dispatch

    def test_same_rng_stream_is_used(self):
        # the arrival draw consumes driver_rng (common random numbers); dropoff_rng stays untouched at q = 1
        env, ctrl, n = make_env(30)
        env.driver_decision_timing = "before_dispatch"
        busy_car(env, True, 30)
        state = env.dropoff_rng.bit_generator.state
        before = env.driver_rng.bit_generator.state
        one_step(env, ctrl, n)
        self.assertNotEqual(before, env.driver_rng.bit_generator.state)
        self.assertEqual(state, env.dropoff_rng.bit_generator.state)

    def test_partial_q_draws_a_mixture(self):
        hits = 0
        for seed in range(40):
            env, ctrl, n = make_env(30, seed=seed, br_random_seed=seed, driver_dropoff_decision_prob=0.5)
            env.driver_online_probability = lambda *a, **k: 0.0
            env.driver_decision_timing = "before_dispatch"
            v = busy_car(env, True, 30)
            one_step(env, ctrl, n)
            hits += int(v.state == 2)
        self.assertTrue(8 <= hits <= 32, hits)

    def test_preset_and_env_switch_the_timing(self):
        import os
        import evaluation as ev
        import driver_preset as DP
        from types import SimpleNamespace
        args = SimpleNamespace(driver_preset="sd_v2e_w025_bd", driver_preset_scenario="S1", driver_decision_timing="legacy",
                               driver_preset_json=str(ROOT / "configs" / "driver_model_v2e_w025_bd.json"), run_class="smoke")
        DP.apply_preset(args)
        self.assertEqual(args.driver_decision_timing, "before_dispatch")
        self.assertEqual(ev.br_config(1).__dict__.get("driver_decision_timing"), None)
        os.environ["RL_DRIVER_DECISION_TIMING"] = "before_dispatch"
        try:
            self.assertEqual(ev.br_config(1).driver_decision_timing, "before_dispatch")
            self.assertEqual(ev.br_config(1, driver_decision_timing="legacy").driver_decision_timing, "legacy")
        finally:
            del os.environ["RL_DRIVER_DECISION_TIMING"]

    def test_checkpoint_contract_unchanged_by_default(self):
        from joint_checkpoint import contract
        from types import SimpleNamespace
        ctrl = SimpleNamespace(action_spec=SimpleNamespace(metadata=lambda: {}), pricer=SimpleNamespace(actor=SimpleNamespace(max_len=4)))
        base = SimpleNamespace(driver_decision_timing="legacy", driver_dropoff_decision_prob=1.0)
        self.assertNotIn("driver_decision_timing", contract(ctrl, base)["configuration"])
        bd = SimpleNamespace(driver_decision_timing="before_dispatch", driver_dropoff_decision_prob=0.5)
        self.assertEqual(contract(ctrl, bd)["configuration"]["driver_decision_timing"], "before_dispatch")

    def test_invalid_options_rejected(self):
        td, tt, vp, dd = load_grid()
        with self.assertRaises(ValueError):
            Environment(td, tt, vp, td.shape[0], br_config=make_args(driver_decision_timing="bogus"))
        with self.assertRaises(ValueError):
            Environment(td, tt, vp, td.shape[0], br_config=make_args(driver_dropoff_decision_prob=1.5))


if __name__ == "__main__":
    unittest.main()
