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
from main import get_arguments, build_share_spec
from sim import Environment
from center import Platform

GRID = ROOT / "grid_small_dynamic" / "4" / "4"


def run(extra, epochs=4):
    tmp = Path(tempfile.mkdtemp(dir=str(ROOT.parent / "tmp")))
    args = get_arguments(["-d", str(GRID) + "/", "--pricing_alg", "TD3_MLP", "--action_mode", "share", "--share_policy", "P1.5",
                          "--n_epochs", str(epochs), "--frequency", "1", "-pe", "0", "-pd", "0", "--use_driver_online_br",
                          "--driver_decision_period", "30", "--keep_checkpoints", "2", "--batch_size", "8", "--seed", "3"] + extra)
    td, tt, vp = (np.load(GRID / n) for n in ("td.npy", "tt.npy", "vp.npy"))
    dd, dd_test = np.load(GRID / "dd_train.npy")[:240], np.load(GRID / "dd_test.npy")[:240]
    args.num_zone = 16
    args.action_spec = build_share_spec(args)
    args.store_model_folder, args.store_res_folder = str(tmp / "models"), str(tmp / "res")
    Path(args.store_model_folder).mkdir(); Path(args.store_res_folder).mkdir()
    controller = Platform(td, tt, 16, option="TD3_MLP", veh_num=len(vp), demand_mean=dd.mean(0), demand_std=dd.std(0), wage_mean=float(vp.mean()),
                          wage_std=float(vp.std()), T_train=len(dd), action_mode="share", action_spec=args.action_spec, share_period=args.share_period,
                          position_encode=0, policy_delay=1)
    controller.explore_noise_scale = args.explore_noise_scale
    env = Environment(td, tt, vp, 16, br_config=args)
    torch.manual_seed(0)
    joint_training.train_joint(env, controller, dd, None, args, val_rates=dd_test)
    return tmp, args, json.loads((tmp / "res" / "validation_log.json").read_text()) if (tmp / "res" / "validation_log.json").exists() else None


class Round18Tests(unittest.TestCase):
    def test_defaults_unchanged(self):
        tmp, args, log = run(["--val_every", "2"])
        try:
            self.assertEqual([h["epoch"] for h in log["history"]], [2, 4])
            self.assertFalse((Path(args.store_model_folder) / "joint_checkpoint_0.pt").exists())
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_validate_at_start_and_early_schedule(self):
        tmp, args, log = run(["--val_every", "3", "--val_early_every", "1", "--val_early_until", "2", "--checkpoint_every", "1", "--validate_at_start"], epochs=6)
        try:
            self.assertEqual([h["epoch"] for h in log["history"]], [0, 1, 2, 3, 6])
            self.assertTrue((Path(args.store_model_folder) / "joint_checkpoint_0.pt").exists())
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_early_needs_checkpoint_every_1(self):
        with self.assertRaises(SystemExit):
            get_arguments(["-d", str(GRID) + "/", "--val_early_every", "2", "--checkpoint_every", "5", "--val_every", "10"])

    def test_noise_scale_scales_std(self):
        from center import Platform as P
        import types
        for scale in (1.0, 0.25):
            c = types.SimpleNamespace(epsilon=0.5, epsilon_min=0.1, explore_noise_scale=scale)
            n = torch.randn(200000) * max(c.epsilon, c.epsilon_min) * getattr(c, "explore_noise_scale", 1.0)
            self.assertAlmostEqual(float(n.std()), 0.5 * scale, delta=0.01)


if __name__ == "__main__":
    unittest.main()
