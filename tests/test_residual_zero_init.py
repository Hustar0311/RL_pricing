import sys
import types
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joint_training as jt
import main as main_mod


class _Actor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linears = torch.nn.ModuleList([torch.nn.Linear(4, 8), torch.nn.Linear(8, 3)])

    def forward(self, x):
        return torch.tanh(self.linears[1](torch.relu(self.linears[0](x))))


class ZeroInitTest(unittest.TestCase):
    def test_zero_last_layer_gives_zero_action_and_syncs_target(self):
        pricer = types.SimpleNamespace(actor=_Actor(), actor_target=_Actor())
        x = torch.randn(5, 4)
        self.assertGreater(float(pricer.actor(x).abs().max()), 0.0)
        jt.zero_actor_output(pricer)
        self.assertEqual(float(pricer.actor(x).abs().max()), 0.0)
        self.assertEqual(float(pricer.actor_target(x).abs().max()), 0.0)

    def test_default_flag_is_off(self):
        a = main_mod.get_arguments(["--data_folder", "x"])
        self.assertFalse(a.residual_zero_init)


if __name__ == "__main__":
    unittest.main()
