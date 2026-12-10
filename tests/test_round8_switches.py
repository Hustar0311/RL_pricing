import json, types, unittest
from pathlib import Path
import driver_preset

ROOT = Path(__file__).resolve().parents[1]


def _args(preset, path, scenario):
    return types.SimpleNamespace(driver_preset=preset, driver_preset_json=str(ROOT / "configs" / path), driver_preset_scenario=scenario, run_class="smoke")


class M0PresetTest(unittest.TestCase):
    def test_threshold_preset_turns_logit_and_state_dependence_off(self):
        a = _args("m0_v0rules", "driver_model_m0_v0rules.json", "S1")
        driver_preset.apply_preset(a)
        self.assertFalse(a.use_driver_online_br); self.assertFalse(a.driver_state_dependence)
        self.assertEqual(a.driver_decision_period, 1); self.assertEqual(a.driver_signal_unmet_weight, 0.25)
        self.assertEqual(a.driver_signal_demand, "entered")

    def test_sd_preset_unchanged(self):
        a = _args("sd_v2e_w025", "driver_model_v2e_w025.json", "S1")
        driver_preset.apply_preset(a)
        self.assertTrue(a.use_driver_online_br); self.assertTrue(a.driver_state_dependence)
        self.assertEqual(a.driver_decision_period, 30)


if __name__ == "__main__":
    unittest.main()
