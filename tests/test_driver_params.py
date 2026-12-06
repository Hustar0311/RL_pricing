import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import driver_params
from main import get_arguments


class DriverParamsTests(unittest.TestCase):
    def test_main_scenario_uses_scenarios_recommended_not_top_level_lambda(self):
        p = driver_params.load_driver_params(scenario="main")
        self.assertEqual(p["Lambda"], 1.0)
        self.assertAlmostEqual(p["theta_d"], 0.63)
        self.assertAlmostEqual(p["alpha"], 0.00848, places=4)
        self.assertEqual(p["decision_period"], 30)
        self.assertEqual(len(p["sha256"]), 64)

    def test_sensitivity_overrides_one_entry_only(self):
        p = driver_params.load_driver_params(scenario="Lambda=2.62")
        self.assertEqual((p["Lambda"], p["theta_d"]), (2.62, 0.63))
        for th in (0.09, 2.03, 4.24):
            q = driver_params.load_driver_params(scenario="theta_d={:g}".format(th))
            self.assertEqual((q["Lambda"], q["theta_d"]), (1.0, th))
        with self.assertRaises(ValueError):
            driver_params.load_driver_params(scenario="theta_d=0.071")  # cancelled supervisor option

    def test_draft_guard(self):
        with self.assertRaises(SystemExit):
            get_arguments(["--driver_params_json", str(driver_params.DEFAULT_JSON),
                           "--driver_params_scenario", "main", "--run_class", "formal"])
        a = get_arguments(["--driver_params_json", str(driver_params.DEFAULT_JSON), "--driver_params_scenario", "main",
                           "--run_class", "formal", "--allow_draft_driver_params"])
        self.assertAlmostEqual(a.beta_driver, 0.63)
        self.assertEqual(a.driver_decision_period, 30)
        b = get_arguments(["--driver_params_json", str(driver_params.DEFAULT_JSON), "--driver_params_scenario", "main"])
        self.assertTrue(b.driver_params_used["status"].startswith("taskB_draft"))

    def test_non_draft_status_passes_formal(self):
        data = json.loads(driver_params.DEFAULT_JSON.read_text(encoding="utf-8"))
        data["status"] = "final"
        with tempfile.TemporaryDirectory(dir=str(ROOT.parent / "tmp")) as d:
            path = Path(d) / "p.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            a = get_arguments(["--driver_params_json", str(path), "--run_class", "formal"])
        self.assertEqual(a.driver_params_used["status"], "final")

    def test_v2calib_draft_is_guarded_and_sets_state_dependence(self):
        path = ROOT.parent / "artifacts" / "nyc_driver_params" / "driver_params_nyc_v2calib.json"
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            get_arguments(["--driver_params_json", str(path), "--run_class", "formal"])
        a = get_arguments(["--driver_params_json", str(path), "--run_class", "formal", "--allow_draft_driver_params"])
        self.assertTrue(a.driver_state_dependence)
        self.assertAlmostEqual(a.driver_kappa_delta, 3.7)
        self.assertAlmostEqual(a.beta_driver, 0.2)


if __name__ == "__main__":
    unittest.main()
