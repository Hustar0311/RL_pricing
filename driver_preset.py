"""Named driver-model presets (round 4): one switch sets the whole driver model.

A preset file looks like
  {"status": "...draft", "presets": {"sd_v2": {"earnings_signal": "available", "decision_period": 30,
      "scenarios": {"nyc242": {"theta_d": 0.2, "kappa_mean": 0.0, "kappa_delta": 3.7, "vp_floor": 0.0}, ...}}}}
``apply_preset`` expands the preset into the ordinary args (state dependence, theta_d, kappa, T_d, signal, vp floor), so a
run with ``--driver_preset`` is identical to one with the same parameters typed by hand.  No preset -> nothing changes.
"""
import hashlib
import json
from pathlib import Path

DEFAULT_FILE = Path(__file__).resolve().parents[1] / "artifacts" / "nyc_driver_params" / "driver_model_v2_final_draft.json"


def load(path=None):
    path = Path(path) if path else DEFAULT_FILE
    raw = path.read_bytes()
    return json.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()


def apply_preset(args):
    data, digest = load(getattr(args, "driver_preset_json", None))
    presets = data["presets"]
    if args.driver_preset not in presets:
        raise ValueError("unknown driver preset {!r}; available: {}".format(args.driver_preset, sorted(presets)))
    preset = presets[args.driver_preset]
    key = getattr(args, "driver_preset_scenario", "nyc242")
    if key not in preset["scenarios"]:
        raise ValueError("preset {!r} has no scenario {!r}; available: {}".format(
            args.driver_preset, key, sorted(preset["scenarios"])))
    sc = preset["scenarios"][key]
    if "draft" in str(data.get("status", "")) and getattr(args, "run_class", "smoke") == "formal" \
            and not getattr(args, "allow_draft_driver_params", False):
        raise ValueError("preset file status {!r} is a draft; formal runs need --allow_draft_driver_params".format(data.get("status")))
    threshold = preset.get("rule") == "threshold"   # round 8: original-paper driver rule (no logit, no state dependence)
    args.use_driver_online_br = not threshold
    args.driver_state_dependence = not threshold
    args.beta_driver = float(sc["theta_d"])
    args.driver_kappa_mean = float(sc["kappa_mean"])
    args.driver_kappa_delta = float(sc["kappa_delta"])
    args.driver_decision_period = int(sc.get("decision_period", preset.get("decision_period", 30)))
    args.driver_earnings_signal = preset.get("earnings_signal", "available")
    args.driver_signal_scale = float(sc.get("signal_scale", 1.0))
    args.driver_vp_floor = float(sc.get("vp_floor", 0.0))
    args.driver_signal_demand = preset.get("signal_demand", "served")
    args.driver_signal_unmet_weight = float(preset.get("signal_unmet_weight", 1.0))
    if preset.get("decision_timing"):   # round 9: the preset also fixes the driver decision order
        args.driver_decision_timing = preset["decision_timing"]
    args.driver_preset_sha256 = digest
    return {"preset": args.driver_preset, "scenario": key, "sha256": digest}
