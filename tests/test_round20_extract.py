import json
import shutil
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests")); sys.path.insert(0, str(ROOT / "tools"))
import numpy as np
import torch
from test_round18_switches import run, GRID
from center import Platform
from sim import Environment
from joint_checkpoint import load_checkpoint
import extract_weights as X


def fresh_controller(args):
    td, tt, vp = (np.load(GRID / n) for n in ("td.npy", "tt.npy", "vp.npy"))
    dd = np.load(GRID / "dd_train.npy")[:240]
    controller = Platform(td, tt, 16, option="TD3_MLP", veh_num=len(vp), demand_mean=dd.mean(0), demand_std=dd.std(0), wage_mean=float(vp.mean()),
                          wage_std=float(vp.std()), T_train=len(dd), action_mode="share", action_spec=args.action_spec, share_period=args.share_period,
                          position_encode=0, policy_delay=1)
    return controller, Environment(td, tt, vp, 16, br_config=args)


class Round20Tests(unittest.TestCase):
    def _check(self, extra):
        tmp, args, _ = run(["--val_every", "2", "--checkpoint_every", "2"] + extra, epochs=2)
        try:
            folder = Path(args.store_model_folder)
            src = folder / "joint_checkpoint_2.pt"
            msg, out = X.extract(src, folder)
            self.assertIsNotNone(out, msg)
            meta = json.loads((folder / "weights_epoch2.json").read_text())
            self.assertEqual(meta["epoch"], 2); self.assertEqual(len(meta["output_sha256"]), 64); self.assertIn("actor_target", meta["shapes"])
            full = torch.load(str(src), map_location="cpu", weights_only=False)
            src.unlink()   # the loader must now fall back to weights_epoch2.pt
            controller, env = fresh_controller(args)
            payload = load_checkpoint(controller, env, args, 2, training=False)
            self.assertEqual(payload["epoch"], 2)
            for k in ("actor", "actor_target", "critic", "critic_target"):
                for n, t in full["models"][k].items():
                    self.assertTrue(torch.equal(t, getattr(controller.pricer, k).state_dict()[n].cpu()), (k, n))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_full_checkpoint(self):
        self._check([])

    def test_light_checkpoint(self):
        self._check(["--checkpoint_light"])


if __name__ == "__main__":
    unittest.main()
