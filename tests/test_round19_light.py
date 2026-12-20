import shutil
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
import torch
from test_round18_switches import run


class Round19Tests(unittest.TestCase):
    def test_light_checkpoint_is_small_and_evaluation_only(self):
        tmp, args, log = run(["--val_every", "2", "--checkpoint_every", "2", "--validate_at_start", "--checkpoint_light", "--keep_checkpoints", "2"], epochs=4)
        try:
            f = Path(args.store_model_folder) / "joint_checkpoint_4.pt"
            payload = torch.load(str(f), map_location="cpu", weights_only=False)
            self.assertTrue(payload["light"]); self.assertIsNone(payload["replay"]); self.assertIsNone(payload["environment"])
            self.assertEqual([h["epoch"] for h in log["history"]], [0, 2, 4])
            self.assertTrue((Path(args.store_model_folder) / "joint_checkpoint_0.pt").exists())
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_default_checkpoint_has_replay(self):
        tmp, args, _ = run(["--val_every", "2"], epochs=2)
        try:
            payload = torch.load(str(Path(args.store_model_folder) / "joint_checkpoint_2.pt"), map_location="cpu", weights_only=False)
            self.assertNotIn("light", payload); self.assertIsNotNone(payload["replay"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
