#!/usr/bin/env python
"""Round 14: scenarios f24 / f48 and the new driver-model file configs/driver_model_v2e_w025_bdB_f2.json (existing presets are never edited).
  python tools/r14_settings.py scenarios      -> ../scenarios/supply_binding_f24, supply_binding_f48 (benchmark generator parameters; first 32 vehicles identical to the benchmark)
  python tools/r14_settings.py preset         -> the preset file; kappa of S1t05/S1t03/S1t01 from artifacts/v2_runs/r11/f2_kappa.json (tools/r14_cal.py), placeholders if absent
The benchmark scenario (supply_binding) is NOT regenerated.  Scenarios are generated data (git-ignored), uploaded by platform/pack_upload.sh."""
import argparse, json, shutil, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import signal_lib as L

W = L.WORK; CFG = L.ROOT / "configs"; KFILE = W / "artifacts/v2_runs/r11/f2_kappa.json"
PLACEHOLDER = {"S1t05": 2.4, "S1t03": 3.6148, "S1t01": 10.8133}


def scenarios():
    base = W / "scenarios" / "supply_binding"; meta = json.loads((base / "scenario.json").read_text()); vp = np.load(base / "vp.npy")
    # f48: the benchmark generator with fleet_multiplier 3 (same seed and jitter: the first 32 profiles equal the benchmark's, checked below)
    sys.path.insert(0, str(L.ROOT / "tools"))
    import make_scenario as MS
    for name, mult in (("supply_binding_f48", 3),):
        arr = MS.build(Path(meta["source"]), mult, meta["profile_scale"], meta["demand_scale"], meta["profile_jitter"], meta["seed"])
        assert np.allclose(arr["vp"][:32], vp), "first 32 profiles differ from the benchmark"
        tgt = W / "scenarios" / name; tgt.mkdir(exist_ok=True)
        for k, v in arr.items(): np.save(tgt / (k + ".npy"), v)
        m = dict(meta, name=name, fleet_multiplier=mult, vehicles=int(len(arr["vp"])), profile_mean=float(arr["vp"].mean()), note="benchmark generator parameters, fleet_multiplier 3; first 32 vp equal the benchmark")
        (tgt / "scenario.json").write_text(json.dumps(m, indent=2))
    # f24: the first 24 profiles of the benchmark (all other arrays copied)
    tgt = W / "scenarios" / "supply_binding_f24"; tgt.mkdir(exist_ok=True)
    for k in ("td", "tt", "dd_train", "dd_test", "permutation", "permutation2"): shutil.copy(base / (k + ".npy"), tgt / (k + ".npy"))
    np.save(tgt / "vp.npy", vp[:24])
    (tgt / "scenario.json").write_text(json.dumps(dict(meta, name="supply_binding_f24", vehicles=24, profile_mean=float(vp[:24].mean()), note="first 24 of the benchmark's 32 reservation profiles; everything else identical"), indent=2))
    for n in ("supply_binding_f24", "supply_binding_f48"):
        print(n, np.load(W / "scenarios" / n / "vp.npy").shape)
    for f in (W / "scenarios").glob(".gitignore"): pass


def kappas():
    k = dict(PLACEHOLDER)
    if KFILE.exists():
        k.update({a: float(b["kmean_B"]) if isinstance(b, dict) else float(b) for a, b in json.loads(KFILE.read_text()).items()})
    base = json.loads((CFG / "driver_model_v2e_w025_bdB.json").read_text())["presets"]["sd_v2e_w025_bdB"]["scenarios"]["S1"]["kappa_mean"]
    out = {}
    for n, st in L.SETTINGS.items():
        if st.get("preset_file") != L.F2_FILE: continue
        if n in k: out[n] = k[n]
        elif n.endswith("t01"): out[n] = k["S1t01"]          # other instances: the benchmark instance's theta_d = 0.1 kappa, not re-calibrated
        else: out[n] = base
    return out


def preset():
    kap = kappas(); out = {"status": "v2_round14_single_factor", "date": "2026-12-17",
                           "note": "Round 14: copies of sd_v2e_w025 and sd_v2e_w025_bdB plus entries for the single-factor settings of tools/signal_lib.py (S1t05/S1t03/S1t01: theta_d changes, kappa re-calibrated to target B; "
                                   "S1f24/S1f48: fleet size, kappa 1.6032; S1r1-3: scenario instance, kappa 1.6032; S1r?t01: theta_d 0.1 with the benchmark-instance kappa). Existing preset files are untouched. Source: " + str(KFILE), "presets": {}}
    for fname, pname in (("driver_model_v2e_w025.json", "sd_v2e_w025"), ("driver_model_v2e_w025_bdB.json", "sd_v2e_w025_bdB")):
        p = json.loads((CFG / fname).read_text())["presets"][pname]
        for n, st in L.SETTINGS.items():
            if st.get("preset_file") == L.F2_FILE:
                p["scenarios"][n] = dict(theta_d=st["theta"], kappa_mean=round(kap[n], 4), kappa_delta=3.7, vp_floor=0.0, factor=st["factor"]["changed"])
        out["presets"][pname] = p
    (CFG / L.F2_FILE).write_text(json.dumps(out, indent=1)); print({n: round(v, 4) for n, v in kap.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["scenarios", "preset"]); a = ap.parse_args()
    {"scenarios": scenarios, "preset": preset}[a.cmd]()
