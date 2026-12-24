"""Round 23: isolated training random numbers, configurable discount / critic-target coefficient, observation bins.

The end-to-end tests run main.py on the round-14 ``P1.5SC`` configuration (scenarios/supply_binding) inside a
temporary sandbox under <workspace>/tmp, on CPU.  Test 1 extracts the pre-round-23 code (74b58d7) from git and compares
it with the current code over 6 full epochs; tests 2-5 and 9 shorten every epoch with --train_minutes; test 8 needs the
retrieved round-14 weights.  Tests whose inputs are absent are skipped.

``python tests/test_round23_rng_gamma.py --legacy-evidence`` repeats tests 2 and 3 with --train_rng legacy and prints
from which epoch the two runs differ (they are expected to differ; this is evidence, not a test).
"""
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
WORK = ROOT.parent

import numpy as np
import pandas as pd
import torch

import evaluation
import joint_training
import pricer as pricer_module
from center import Platform
from joint_checkpoint import contract
from joint_replay import JointMemory
from main import build_share_spec, build_train_env, get_arguments
from sim import Environment

OLD_COMMIT = "74b58d7"
GRID = ROOT / "grid_small_dynamic" / "4" / "4"
SCENARIO = WORK / "scenarios" / "supply_binding"
START = WORK / "artifacts" / "v2_runs" / "r10" / "proto2" / "S1_M2_start_P1.json"
T14 = (WORK / "artifacts" / "platform_retrieved" / "t14" / "RL_pricing_modified" / "results" / ".._scenarios_supply_binding")
TIMING = {"elapsed_seconds", "epoch_elapsed_seconds", "avg_epoch_seconds", "peak_rss_mb", "cuda_peak_mb"}
WEIGHTS = ("actor", "critic", "actor_target", "critic_target", "actor_optim", "critic_optim")


def p15sc(code, seed=1):
    """Arguments of registry run t14_S1_M2_P1.5SC_seed1 (mode / epochs / name added by the caller)."""
    return ["--pricing_alg", "TD3_CNN", "--seed", str(seed), "-sa", "Gaussian", "-pd", "0", "-pe", "0", "-ac",
            "--action_mode", "share", "--passenger_model", "M2", "--passenger_wait_sensitivity", "0.5", "--income_window", "30",
            "--loss_aversion", "1.0", "--share_period", "30", "--val_every", "5", "--keep_checkpoints", "0", "--batch_size", "32",
            "--device", "cpu", "--run_class", "formal", "--allow_draft_driver_params", "--disable_process_audit",
            "-d", "../scenarios/supply_binding/", "--share_policy", "P1.5", "--driver_preset", "sd_v2e_w025_bdB",
            "--driver_preset_json", str(Path(code) / "configs" / "driver_model_v2e_w025_bdB.json"), "--driver_preset_scenario", "S1",
            "--driver_decision_timing", "before_dispatch", "--validation_days", "8", "--share_actor_lr_scale", "0.1",
            "--share_residual_clip", "0.2", "--log_action_stats", "--residual_start", str(START), "--residual_zero_init"]


class Sandbox:
    """A temporary working directory <tmp>/code with <tmp>/scenarios beside it, so that results/ lands outside the repository."""

    def __init__(self):
        (WORK / "tmp").mkdir(exist_ok=True)
        self.path = Path(tempfile.mkdtemp(prefix="r23_", dir=str(WORK / "tmp")))
        (self.path / "code").mkdir()
        (self.path / "scenarios").symlink_to(WORK / "scenarios")

    def main(self, args, code=ROOT, threads=1):
        env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), TMPDIR=str(WORK / "tmp"))
        done = subprocess.run([sys.executable, str(Path(code) / "main.py")] + args, cwd=str(self.path / "code"), env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
        if done.returncode:
            raise AssertionError(done.stdout[-4000:])
        return done.stdout

    def paths(self, args, code=ROOT):
        out = self.main(args + ["--dry_run"], code=code)
        return {k: self.path / "code" / v for k, v in json.loads(out[out.index("{"):])["paths"].items()}

    def train(self, extra, epochs, seed=1, code=ROOT, threads=1, name="r23"):
        args = p15sc(code, seed) + ["-m", "train", "--n_epochs", str(epochs), "-n", name] + extra
        folders = self.paths(args, code=code)
        self.main(args, code=code, threads=threads)
        return dict(res=folders["results"], models=folders["models"], epochs=epochs)

    def close(self):
        shutil.rmtree(str(self.path), ignore_errors=True)


def train_log(run):
    frame = pd.read_csv(run["res"] / "train_log_{}.csv".format(run["epochs"]), float_precision="round_trip")
    return frame.drop(columns=[c for c in frame.columns if c in TIMING])


def diagnostics(run):
    return {row["epoch"]: row for row in json.loads((run["res"] / "training_diagnostics_{}.json".format(run["epochs"])).read_text())}


def digests(run):
    return [json.loads(line) for line in (run["res"] / "demand_digest.jsonl").read_text().splitlines()]


def weights(run):
    return {name: torch.load(str(run["models"] / "{}_{}.pkl".format(name, run["epochs"])), map_location="cpu", weights_only=False)
            for name in WEIGHTS}


def same(a, b):
    if torch.is_tensor(a):
        return torch.is_tensor(b) and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def first_difference(a, b):
    """First 1-based epoch whose training-log row or demand digest differs, or None."""
    log_a, log_b, dig_a, dig_b = train_log(a), train_log(b), digests(a), digests(b)
    for i in range(a["epochs"]):
        if not log_a.iloc[i].equals(log_b.iloc[i]) or dig_a[i] != dig_b[i]:
            return i + 1
    return None


def pair_validation(sandbox, mode, epochs=6, minutes="120"):
    common = ["--train_rng", mode, "--train_minutes", minutes]
    with_val = sandbox.train(common + ["--val_every", "2", "--validate_at_start"], epochs, name="val")
    without = sandbox.train(common + ["--val_every", "0"], epochs, name="noval")
    return with_val, without


def pair_resume(sandbox, mode, epochs=6, at=3, minutes="120"):
    common = ["--train_rng", mode, "--train_minutes", minutes, "--val_every", str(at)]
    whole = sandbox.train(common, epochs, name="whole")
    sandbox.train(common, at, name="split")
    split = sandbox.train(common + ["--resume", str(at)], epochs, name="split")
    return whole, split


@unittest.skipUnless(SCENARIO.exists() and START.exists(), "scenarios/supply_binding or the round-14 start file is absent")
class TrainingRunTests(unittest.TestCase):
    def setUp(self):
        self.box = Sandbox()
        self.addCleanup(self.box.close)

    def assert_same_run(self, a, b):
        pd.testing.assert_frame_equal(train_log(a), train_log(b), check_exact=True)
        wa, wb = weights(a), weights(b)
        for name in WEIGHTS:
            self.assertTrue(same(wa[name], wb[name]), name)

    def test1_defaults_identical_to_old_code(self):
        try:
            blob = subprocess.check_output(["git", "-C", str(ROOT), "archive", OLD_COMMIT])
        except (OSError, subprocess.CalledProcessError):
            self.skipTest("git history with {} is absent".format(OLD_COMMIT))
        old_code = self.box.path / "old"
        old_code.mkdir()
        subprocess.run(["tar", "-x", "-C", str(old_code)], input=blob, check=True)
        old = self.box.train([], 6, code=old_code, threads=5, name="old")
        new = self.box.train([], 6, threads=5, name="new")
        self.assert_same_run(old, new)
        before, after = diagnostics(old), diagnostics(new)
        for epoch, row in before.items():
            self.assertEqual(row, {k: after[epoch][k] for k in row})
        self.assertEqual((old["res"] / "validation_log.json").read_text(), (new["res"] / "validation_log.json").read_text())
        self.assertEqual((old["res"] / "action_stats.jsonl").read_text(), (new["res"] / "action_stats.jsonl").read_text())

    def test2_validation_leaves_training_unchanged(self):
        a, b = pair_validation(self.box, "isolated")
        self.assertEqual(digests(a), digests(b))
        self.assert_same_run(a, b)

    def test3_resume_at_validation_epoch_equals_continuous(self):
        a, b = pair_resume(self.box, "isolated")
        self.assertEqual(digests(a), digests(b))
        self.assert_same_run(a, b)
        self.assertEqual((a["res"] / "validation_log.json").read_text(), (b["res"] / "validation_log.json").read_text())
        for epoch, row in diagnostics(b).items():   # a resumed run writes the diagnostics of its own epochs only
            self.assertEqual(row, diagnostics(a)[epoch])

    def test4_discount_changes_weights_not_demand(self):
        common = ["--train_rng", "isolated", "--train_minutes", "120"]
        a = self.box.train(common, 4, name="g99")
        b = self.box.train(common + ["--gamma", "0.999"], 4, name="g999")
        self.assertNotEqual(a["res"], b["res"])
        self.assertEqual(digests(a), digests(b))
        self.assertFalse(same(weights(a)["critic"], weights(b)["critic"]))
        self.assertFalse(same(weights(a)["actor"], weights(b)["actor"]))

    def test5_demand_differs_between_epochs_and_seeds(self):
        common = ["--train_rng", "isolated", "--train_minutes", "120", "--validation_days", "2"]
        shas = [d["sha256"] for seed in (1, 2) for d in digests(self.box.train(common, 12, seed=seed, name="seed{}".format(seed)))]
        self.assertEqual(len(shas), 24)
        self.assertEqual(len(set(shas)), 24)

    def test9_update_stats_do_not_change_training(self):
        common = ["--train_rng", "isolated", "--train_minutes", "120", "--critic_target_tau", "0.005"]
        a = self.box.train(common, 4, name="off")
        b = self.box.train(common + ["--log_update_stats"], 4, name="on")
        self.assert_same_run(a, b)
        rows = [json.loads(line) for line in (b["res"] / "update_stats.jsonl").read_text().splitlines()]
        self.assertEqual([r["epoch"] for r in rows], [1, 2, 3, 4])
        self.assertEqual(rows[0]["critic_updates"], 89)   # 120 transitions, learning from the 32nd
        self.assertTrue(all(np.isfinite(r["critic_norm_p95"]) and 0 <= r["critic_clip_fraction"] <= 1 for r in rows))
        self.assertTrue(any(r["actor_updates"] > 0 and r["decision_samples_mean"] is not None for r in rows))
        for row in diagnostics(b).values():
            self.assertAlmostEqual(row["lookahead_minutes"], 0.005 * row["critic_updates"])


class TargetValueTests(unittest.TestCase):
    """Test 6: hand-built batch, joint mode (no held share)."""

    def check(self, gamma, tau):
        torch.manual_seed(0)
        td = np.ones((16, 16))
        controller = Platform(td, td, 16, option="TD3_MLP", action_mode="joint", veh_num=8, position_encode=0, policy_delay=1, T_train=64)
        learner = controller.pricer
        learner.initialize(torch.Generator().manual_seed(0))
        learner.gamma, learner.critic_target_tau, learner.writer = gamma, tau, None
        dim = controller.action_spec.dimension
        memory = JointMemory(8, dim)
        env = Environment(td, td, np.ones(8), 16, br_config=None)
        obs, image = controller.observe(env)
        rng = torch.Generator().manual_seed(1)
        for i in range(8):
            memory.push(obs + torch.randn(obs.shape, generator=rng) * 0.1, image, torch.rand((1, dim), generator=rng) * 2 - 1,
                        obs + torch.randn(obs.shape, generator=rng) * 0.1, image, float(i) - 3.0, i, i + 1, i % 3 == 0)
        random.seed(7)
        _, _, _, reward, next_state, next_image, _, next_t, terminal = memory.sample(8)
        with torch.no_grad():
            q1, q2 = learner.critic_target(next_state, next_image, learner.actor_target(next_state, next_image, next_t), next_t)
        expected = reward + gamma * (1.0 - terminal) * torch.minimum(q1, q2)
        self.assertTrue(0 < float(terminal.sum()) < 8)
        critic_target = [p.clone() for p in learner.critic_target.parameters()]
        actor_target = [p.clone() for p in learner.actor_target.parameters()]
        seen = []
        original = pricer_module.criterion
        def record(value, target):
            seen.append(target.clone())
            return original(value, target)
        learner.policy_freq, learner.forget = 0, False
        random.seed(7)
        with mock.patch.object(pricer_module, "criterion", record):
            learner.update_policy(8, memory, 0)
        self.assertTrue(torch.equal(seen[0], expected))
        self.assertEqual(learner.update_time, 1)
        for target, local, before, coefficient in (
                (learner.critic_target, learner.critic, critic_target, tau), (learner.actor_target, learner.actor, actor_target, 0.001)):
            for now, live, old in zip(target.parameters(), local.parameters(), before):
                self.assertTrue(torch.equal(now, coefficient * live + (1.0 - coefficient) * old))

    def test6_defaults(self):
        self.check(0.99, 0.001)

    def test6_non_defaults(self):
        self.check(0.999, 0.005)


class ObservationBinTests(unittest.TestCase):
    """Test 7: training, validation, --crn_test and evaluate_joint observe the same vehicles identically."""
    REMAINING = (0, 1, 5, 20, 29, 30, 31)

    class Stop(Exception):
        pass

    def build(self, extra):
        args = get_arguments(["-d", str(GRID) + "/", "--pricing_alg", "TD3_MLP", "--action_mode", "share", "--share_policy", "P1.5",
                              "--seed", "3", "-pe", "0"] + extra)
        td, tt, vp = (np.load(GRID / n) for n in ("td.npy", "tt.npy", "vp.npy"))
        rates = np.load(GRID / "dd_train.npy")[:60]
        args.num_zone = 16
        args.action_spec = build_share_spec(args)
        args.store_res_folder = args.store_model_folder = "unused"
        controller = Platform(td, tt, 16, option="TD3_MLP", veh_num=len(vp), T_train=1440, action_mode="share",
                              action_spec=args.action_spec, position_encode=0)
        return args, controller, build_train_env(td, tt, vp, args), rates

    def captured_envs(self, args, controller, env, rates):
        seen = {}
        def grab(label):
            def fake(current, *a, **k):
                seen[label] = current
                raise self.Stop()
            return fake
        args.crn_test, args.eval_epoch, args.enable_visual_trace = False, 1, False
        with mock.patch.object(evaluation, "simulate", grab("validation")):
            self.assertRaises(self.Stop, joint_training.validate, env, controller, rates, rates, args)
        with mock.patch.object(joint_training, "load_checkpoint", lambda *a, **k: None):
            with mock.patch.object(evaluation, "simulate", grab("crn_test")):
                self.assertRaises(self.Stop, joint_training.crn_evaluate, env, controller, rates, rates, args)
            with mock.patch.object(joint_training, "_warmup", grab("evaluate_joint")):
                self.assertRaises(self.Stop, joint_training.evaluate_joint, env, controller, rates, rates, args)
        return seen

    def check(self, extra, width):
        args, controller, env, rates = self.build(extra)
        for i, remaining in enumerate(self.REMAINING):
            vehicle = env.veh_list[i]
            vehicle.state, vehicle.loc, vehicle.remaining_time = 1, i, remaining
        for vehicle in env.veh_list[len(self.REMAINING):]:
            vehicle.state = 0
        expected = np.zeros((6, 16), dtype=int)
        for i, remaining in enumerate(self.REMAINING):
            expected[min(5, remaining // width), i] += 1
        np.testing.assert_array_equal(env.get_ongoing_veh(), expected)
        reference = controller.observe(env)[0]
        envs = self.captured_envs(args, controller, env, rates)
        self.assertEqual(sorted(envs), ["crn_test", "evaluate_joint", "validation"])
        for label, other in envs.items():
            own_bin = other.frequency
            other.__dict__.update(env.__dict__)          # the same vehicle snapshot and history ...
            other.frequency = own_bin                    # ... binned with the path's own width
            np.testing.assert_array_equal(other.get_ongoing_veh(), expected, err_msg=label)
            self.assertTrue(torch.equal(controller.observe(other)[0], reference), label)

    def test7_frequency_1(self):
        self.check([], 1)

    def test7_frequency_30(self):
        self.check(["--frequency", "30"], 30)

    def test7_explicit_width(self):
        self.check(["--frequency", "30", "--obs_bin_minutes", "1"], 1)


class OptionTests(unittest.TestCase):
    def args(self, extra):
        return get_arguments(["-d", str(GRID) + "/", "--pricing_alg", "TD3_CNN", "--action_mode", "share"] + extra)

    def test_ranges_and_algorithms(self):
        for bad in (["--gamma", "1"], ["--gamma", "-0.1"], ["--critic_target_tau", "0"], ["--critic_target_tau", "1.5"],
                    ["--obs_bin_minutes", "0"]):
            with self.assertRaises(SystemExit):
                self.args(bad)
        for alg in ("PPO_CNN", "SAC_MLP"):
            with self.assertRaises(SystemExit):
                get_arguments(["-d", str(GRID) + "/", "--pricing_alg", alg, "--gamma", "0.999"])
        with self.assertRaises(SystemExit):
            get_arguments(["-d", str(GRID) + "/", "--pricing_alg", "TD3_CNN", "--train_rng", "isolated"])

    def test_contract_records_non_default_values_only(self):
        import types
        ctrl = types.SimpleNamespace(action_spec=types.SimpleNamespace(metadata=lambda: {}),
                                     pricer=types.SimpleNamespace(actor=types.SimpleNamespace(max_len=1440)))
        new = {"train_rng", "gamma", "critic_target_tau", "obs_bin_minutes", "log_update_stats"}
        self.assertFalse(new & set(contract(ctrl, self.args(["--log_update_stats"]))["configuration"]))
        config = contract(ctrl, self.args(["--train_rng", "isolated", "--gamma", "0.999", "--critic_target_tau", "0.005",
                                           "--obs_bin_minutes", "30"]))["configuration"]
        self.assertEqual([config[k] for k in ("train_rng", "gamma", "critic_target_tau", "obs_bin_minutes")],
                         ["isolated", 0.999, 0.005, 30])


@unittest.skipUnless(SCENARIO.exists() and START.exists() and T14.exists(), "retrieved round-14 weights are absent")
class OldCheckpointTests(unittest.TestCase):
    def test8_round14_weights_score_the_same(self):
        """The record was computed on the platform: a different CPU reproduces it to about 5e-10, not bit for bit.
        So: old code and new code bit-identical on this machine, and both equal to the record within 1e-8 (same orders)."""
        box = Sandbox()
        self.addCleanup(box.close)
        old_code = box.path / "old"
        old_code.mkdir()
        try:
            blob = subprocess.check_output(["git", "-C", str(ROOT), "archive", OLD_COMMIT])
        except (OSError, subprocess.CalledProcessError):
            self.skipTest("git history with {} is absent".format(OLD_COMMIT))
        subprocess.run(["tar", "-x", "-C", str(old_code)], input=blob, check=True)
        tag = "*_t14S15CW25s1_BR_*/32_1e-05_0.001_3"
        policy = next(T14.glob("models/" + tag + "/policy_best.pt"))
        original = next(T14.glob("tests/" + tag + "/crn_test_epoch*.json"))
        record = json.loads(original.read_text())
        scores = {}
        for label, code in (("old", old_code), ("new", ROOT)):
            args = p15sc(code) + ["-m", "test", "--crn_test", "--eval_epoch", str(record["epoch"]), "--n_epochs", "100",
                                  "-n", "t14S15CW25s1"]
            shutil.rmtree(str(box.path / "code" / "results"), ignore_errors=True)
            folders = box.paths(args, code=code)
            self.assertEqual(folders["models"].parent.name, policy.parent.parent.name)   # defaults add nothing to the folder name
            folders["models"].mkdir(parents=True)
            shutil.copy(str(policy), str(folders["models"] / "policy_best.pt"))
            box.main(args, code=code, threads=5)
            scores[label] = json.loads(next((box.path / "code" / "results").glob("*/tests/" + tag + "/" + original.name)).read_text())
        self.assertEqual(scores["old"], scores["new"])
        self.assertEqual(len(scores["new"]["profits"]), 20)
        self.assertEqual(scores["new"]["orders"], record["orders"])
        np.testing.assert_allclose(scores["new"]["profits"], record["profits"], rtol=1e-8, atol=0)


def legacy_evidence():
    for label, pair in (("test 2 (with / without validation)", pair_validation), ("test 3 (continuous / resumed)", pair_resume)):
        box = Sandbox()
        try:
            a, b = pair(box, "legacy")
            wa, wb = weights(a), weights(b)
            print(label, "| first differing epoch:", first_difference(a, b), "| final weights equal:", same(wa, wb))
            print("  potential totals A:", [d["potential_total"] for d in digests(a)])
            print("  potential totals B:", [d["potential_total"] for d in digests(b)])
        finally:
            box.close()


if __name__ == "__main__":
    if "--legacy-evidence" in sys.argv:
        legacy_evidence()
    else:
        unittest.main()
