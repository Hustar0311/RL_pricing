import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from sim import Environment
from test_earnings_signal import GOLDEN, CASES, digest, trajectory
from test_driver_v2 import load_grid
import main as main_mod


class VpFloorTest(unittest.TestCase):
    def test_default_and_zero_floor_step_identical_to_71930fc(self):
        # 71930fc == 1777bec for every switch off: same golden digests
        for name, kw in CASES.items():
            self.assertEqual(digest(**kw), GOLDEN[name], name)
            self.assertEqual(digest(driver_vp_floor=0.0, **kw), GOLDEN[name], name)

    def test_floor_is_max_of_vp_and_f(self):
        td, tt, vp, dd = load_grid()
        f = float(np.median(vp))
        from test_driver_v2 import make_args
        env = Environment(td, tt, vp, td.shape[0], br_config=make_args(driver_vp_floor=f))
        np.testing.assert_allclose(env.veh_profiles, np.maximum(vp, f))
        self.assertTrue((vp <= f).any() and (vp > f).any())
        with self.assertRaises(ValueError):
            Environment(td, tt, vp, td.shape[0], br_config=make_args(driver_vp_floor=-1.0))

    def test_floor_changes_run_and_is_deterministic(self):
        _, a = trajectory(driver_vp_floor=0.8)
        _, b = trajectory(driver_vp_floor=0.8)
        self.assertEqual(a, b)
        _, c = trajectory()
        self.assertNotEqual(a, c)


class PresetTest(unittest.TestCase):
    def _file(self, d, floor=0.0):
        path = Path(d) / "preset.json"
        path.write_text(json.dumps({"status": "test_draft", "presets": {"sd_v2": {
            "earnings_signal": "available", "decision_period": 30,
            "scenarios": {"nyc242": {"theta_d": 0.2, "kappa_mean": 0.0, "kappa_delta": 3.7, "vp_floor": floor}}}}}))
        return path

    def test_preset_expands_to_explicit_args(self):
        with tempfile.TemporaryDirectory() as d:
            path = self._file(d, 0.3)
            base = ["--data_folder", "x", "--driver_preset_json", str(path)]
            a = main_mod.get_arguments(base + ["--driver_preset", "sd_v2"])
            b = main_mod.get_arguments(base + ["--use_driver_online_br", "--driver_state_dependence", "--beta_driver", "0.2",
                                            "--driver_kappa_mean", "0", "--driver_kappa_delta", "3.7",
                                            "--driver_decision_period", "30", "--driver_vp_floor", "0.3"])
            keys = ["use_driver_online_br", "driver_state_dependence", "beta_driver", "driver_kappa_mean", "driver_kappa_delta",
                    "driver_decision_period", "driver_vp_floor", "driver_earnings_signal", "driver_signal_scale",
                    "use_bounded_rationality"]
            for k in keys:
                self.assertEqual(getattr(a, k), getattr(b, k), k)
            self.assertEqual(a.driver_preset_sha256, hashlib.sha256(path.read_bytes()).hexdigest())

    def test_no_preset_leaves_defaults(self):
        a = main_mod.get_arguments(["--data_folder", "x"])
        self.assertEqual((a.driver_vp_floor, a.driver_preset), (0.0, None))


if __name__ == "__main__":
    unittest.main()
