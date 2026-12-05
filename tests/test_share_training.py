import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

import joint_training
from main import get_arguments
from sim import Environment
from center import Platform
from main import build_share_spec

GRID = ROOT / "grid_small_dynamic" / "4" / "4"


class ShareTrainingTests(unittest.TestCase):
    def test_income_signal_uses_driver_pay_in_share_mode(self):
        import types
        td, tt, vp = (np.load(GRID / n) for n in ("td.npy", "tt.npy", "vp.npy"))
        env = Environment(td, tt, vp, 16, br_config=types.SimpleNamespace(action_mode="share", seed=1))
        self.assertEqual(env.action_mode, "share")
        stub = types.SimpleNamespace(num_zone=16, travel_time=tt)
        demand = np.full((16, 16), 1, dtype=int)
        env.step(demand, [], np.ones(16), np.ones(16))
        _, sched = Platform.batch_matching(stub, np.sum(env.pass_count, axis=(0, 2)), env.veh_count)
        env.step(np.zeros((16, 16), dtype=int), sched, np.full(16, 2.0), np.full(16, 0.2))  # pay = 0.15 * F0
        audit = env.get_last_step_audit()
        self.assertAlmostEqual(audit["driver_income_basis"], audit["driver_payment_total"] / 0.75, places=9)

    def test_short_training_run_with_validation_and_pruning(self):
        tmp = Path(tempfile.mkdtemp(dir=str(ROOT.parent / "tmp")))
        try:
            args = get_arguments(["-d", str(GRID) + "/", "--pricing_alg", "TD3_MLP", "--action_mode", "share",
                                  "--share_policy", "P1.5", "--n_epochs", "3", "--frequency", "1", "-pe", "0", "-pd", "0",
                                  "--use_driver_online_br", "--driver_decision_period", "30", "--val_every", "1",
                                  "--keep_checkpoints", "1", "--batch_size", "8", "--seed", "3"])
            td, tt, vp = (np.load(GRID / n) for n in ("td.npy", "tt.npy", "vp.npy"))
            dd = np.load(GRID / "dd_train.npy")[:240]
            dd_test = np.load(GRID / "dd_test.npy")[:240]
            args.num_zone = 16
            args.action_spec = build_share_spec(args)
            args.store_model_folder = str(tmp / "models")
            args.store_res_folder = str(tmp / "res")
            Path(args.store_model_folder).mkdir()
            Path(args.store_res_folder).mkdir()
            controller = Platform(td, tt, 16, option="TD3_MLP", veh_num=len(vp), demand_mean=dd.mean(0),
                                  demand_std=dd.std(0), wage_mean=float(vp.mean()), wage_std=float(vp.std()),
                                  T_train=len(dd), action_mode="share", action_spec=args.action_spec,
                                  share_period=args.share_period, position_encode=0, policy_delay=1)
            env = Environment(td, tt, vp, 16, br_config=args)
            torch.manual_seed(0)
            joint_training.train_joint(env, controller, dd, None, args, val_rates=dd_test)
            log = json.loads((tmp / "res" / "validation_log.json").read_text())
            self.assertEqual([h["epoch"] for h in log["history"]], [1, 2, 3])
            files = sorted(p.name for p in Path(args.store_model_folder).glob("joint_checkpoint_*.pt"))
            self.assertLessEqual(len(files), 2)  # latest + best
            self.assertIn("joint_checkpoint_3.pt", files)
            self.assertTrue((tmp / "res" / "train_log_3.csv").exists())
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
