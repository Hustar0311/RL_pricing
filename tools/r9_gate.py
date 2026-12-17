#!/usr/bin/env python
"""Round 9 gate (driver decision order).  Static / frozen-policy evaluation only; no training.
  python tools/r9_gate.py cal --settings S0 S1 S2 S3 --workers 14      re-calibrate kappa_mean under before_dispatch (target: V0 online fleet at p=1, s=0.75, unchanged)
  python tools/r9_gate.py preset                                       write configs/driver_model_v2e_w025_bd.json from the calibration
Driver model = sd_v2e_w025 (configs/driver_model_v2e_w025.json); the only change is driver_decision_timing and kappa_mean.
Output: artifacts/v2_runs/r9_gate/"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import signal_lib as L  # noqa: E402
import t1_static as T1  # noqa: E402
from signal_calibrate import secant  # noqa: E402

OUT = L.WORK / "artifacts" / "v2_runs" / "r9_gate"
OLD_PRESET = L.ROOT / "configs" / "driver_model_v2e_w025.json"
NEW_PRESET = L.ROOT / "configs" / "driver_model_v2e_w025_bd.json"
CAL = OUT / "kappa_bd.json"


def kw_for(setting, timing, kmean=None, market="M2", preset_file=None):
    """sd_v2e_w025 driver model of a grid setting with the given decision timing (explicit in the config, not via env)."""
    pfile = preset_file or (L.ROOT / "configs" / L.SETTINGS[setting]["preset_file"] if "preset_file" in L.SETTINGS.get(setting, {}) else OLD_PRESET)
    if market == "M3":   # round 11: passenger-side BR only = M0 driver rules (threshold, T_d = 1) + passenger entry mechanism (M2 model)
        kw = dict(T1.preset_kw(setting, "m0_v0rules", str(L.ROOT / "configs" / "driver_model_m0_v0rules.json"), "M2")[0])
        if timing != "legacy":
            kw["driver_decision_timing"] = timing
        return kw
    if market == "M0":   # original-paper rules on both sides (threshold driver rule, T_d = 1): no kappa
        kw = dict(T1.preset_kw(setting, "m0_v0rules", str(L.ROOT / "configs" / "driver_model_m0_v0rules.json"), "M0")[0])
        if timing != "legacy":
            kw["driver_decision_timing"] = timing
        return kw
    kw = dict(T1.preset_kw(setting, "sd_v2e_w025", str(pfile), "M0" if market == "T3c" else market)[0])   # T3c (round 11): driver-side BR only, passenger original rule
    if kmean is not None:
        kw["driver_kappa_mean"] = kmean
    if timing != "legacy":
        kw["driver_decision_timing"] = timing
    return kw


def _run(a):
    setting, kw, share, seed = a
    return L.run_one(setting, kw, share, seed)


def seeds_of(setting):
    return L.SETTINGS[setting]["seeds"] + (5, 6) * (len(L.SETTINGS[setting]["seeds"]) < 6)


def cal(a):
    OUT.mkdir(parents=True, exist_ok=True)
    target = {k: v["target_active"] for k, v in L.load_params().items()}
    res = json.loads(CAL.read_text()) if CAL.exists() else {}
    with ProcessPoolExecutor(a.workers) as ex:
        for st in a.settings:
            seeds = seeds_of(st)
            mean_active = lambda k, timing: float(np.mean([r["mean_active"] for r in ex.map(_run, [(st, kw_for(st, timing, k), 0.75, s) for s in seeds])]))
            k_old = kw_for(st, "legacy")["driver_kappa_mean"]
            k_new, act, hist = secant(lambda k: mean_active(k, "before_dispatch"), k_old, k_old + 0.5, target[st], -40, 40, maxit=14)
            std_old = L.standard_measure(st, kw_for(st, "legacy", k_old), ex)
            std_new = L.standard_measure(st, kw_for(st, "before_dispatch", k_new), ex)
            runs_old = list(ex.map(_run, [(st, kw_for(st, "legacy", k_old), 0.75, s) for s in seeds]))
            runs_new = list(ex.map(_run, [(st, kw_for(st, "before_dispatch", k_new), 0.75, s) for s in seeds]))
            m = lambda rs, key: float(np.mean([r[key] for r in rs]))
            res[st] = dict(target_active=target[st], kmean_old=k_old, kmean_new=k_new, active_new=act, active_old=m(runs_old, "mean_active"),
                           active_new_at_old_kappa=mean_active(k_old, "before_dispatch"),
                           switches_old=m(runs_old, "switches_per_vehicle_day"), switches_new=m(runs_new, "switches_per_vehicle_day"),
                           eps_sd_old=m(runs_old, "eps_sd"), eps_sd_new=m(runs_new, "eps_sd"),
                           std_old=std_old, std_new=std_new, hist=hist)
            CAL.write_text(json.dumps(res, indent=1))
            print(st, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[st].items() if k not in ("hist", "std_old", "std_new")}, flush=True)


def _nyc_run(a):
    import nyc_uw as N
    key, timing, k, seed = a
    kw = N.kw_of(key, 0.25, k)
    kw["driver_signal_demand"] = "entered"
    if timing != "legacy":
        kw["driver_decision_timing"] = timing
    return L.run_one(N.setting_of(key), kw, 0.75, seed)


def cal_nyc(a):
    """kappa_mean of the NYC entries (w = 0.25, entered signal) under before_dispatch; target = V0 online fleet (unchanged)."""
    import nyc_uw as N
    OUT.mkdir(parents=True, exist_ok=True)
    f_ = OUT / "kappa_bd_nyc.json"
    res = json.loads(f_.read_text()) if f_.exists() else {}
    old = json.loads(OLD_PRESET.read_text())["presets"]["sd_v2e_w025"]["scenarios"]
    with ProcessPoolExecutor(a.workers) as ex:
        for key in a.keys:
            t = N.target_of(key)
            seeds = (1, 2)
            mean = lambda k, timing, f="mean_active": float(np.mean([r[f] for r in ex.map(_nyc_run, [(key, timing, k, s) for s in seeds])]))
            k_old = old[key]["kappa_mean"]
            k_new, act, hist = secant(lambda k: mean(k, "before_dispatch"), k_old, k_old + 0.3, t, -15, 15, maxit=10)
            res[key] = dict(target_active=t, kmean_old=k_old, kmean_new=k_new, active_new=act, active_old_legacy=mean(k_old, "legacy"),
                            active_bd_at_old_kappa=mean(k_old, "before_dispatch"),
                            switches_old=mean(k_old, "legacy", "switches_per_vehicle_day"), switches_new=mean(k_new, "before_dispatch", "switches_per_vehicle_day"),
                            eps_sd_old=mean(k_old, "legacy", "eps_sd"), eps_sd_new=mean(k_new, "before_dispatch", "eps_sd"), hist=hist)
            f_.write_text(json.dumps(res, indent=1))
            print(key, {k_: (round(v, 4) if isinstance(v, float) else v) for k_, v in res[key].items() if k_ != "hist"}, flush=True)


def preset(a):
    d = json.loads(OLD_PRESET.read_text())
    p = d["presets"]["sd_v2e_w025"]
    cal_ = json.loads(CAL.read_text())
    for st, v in cal_.items():
        p["scenarios"][st]["kappa_mean"] = round(v["kmean_new"], 4)
        p["scenarios"][st].setdefault("derived_from", {})["legacy_kappa_mean"] = v["kmean_old"]
    p["decision_timing"] = "before_dispatch"
    nyc = OUT / "kappa_bd_nyc.json"
    if nyc.exists():
        for k, v in json.loads(nyc.read_text()).items():
            p["scenarios"][k]["kappa_mean"] = round(v["kmean_new"], 4)
    d["presets"] = {"sd_v2e_w025_bd": p}
    d["status"] = "v2_round9_before_dispatch_draft"
    d["note"] = ("Round 9: sd_v2e_w025 with driver_decision_timing = before_dispatch; kappa_mean re-calibrated (target unchanged: V0 online fleet at p=1, s=0.75). "
                 "Settings missing from artifacts/v2_runs/r9_gate/kappa_bd*.json keep the legacy kappa_mean (NOT calibrated for before_dispatch). Source: " + str(CAL))
    NEW_PRESET.write_text(json.dumps(d, indent=1))
    print({k: v["kappa_mean"] for k, v in p["scenarios"].items()})


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cal"); c.add_argument("--settings", nargs="+", default=["S0", "S1", "S2", "S3"]); c.add_argument("--workers", type=int, default=14); c.set_defaults(f=cal)
    n = sub.add_parser("cal_nyc"); n.add_argument("--keys", nargs="+", default=["nyc30", "nyc242", "nyc30_sb", "nyc242_sb"]); n.add_argument("--workers", type=int, default=2); n.set_defaults(f=cal_nyc)
    p = sub.add_parser("preset"); p.set_defaults(f=preset)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
