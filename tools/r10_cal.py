#!/usr/bin/env python
"""Round 10 task 1: kappa_mean calibration target B under before_dispatch.
Target A (round 9) = V0 online fleet under the legacy order (signal_params target_active).  Target B = the V0 (= M0 driver rule, T_d = 1) online fleet
under before_dispatch at p = 1, s = 0.75, so that M0, M1 and M2 share the same baseline supply in the new order.
  python tools/r10_cal.py target [--keys S0 S1 S2 S3 nyc30 nyc242 nyc30_sb nyc242_sb]
  python tools/r10_cal.py cal --settings S0 S1 S2 S3
  python tools/r10_cal.py preset
Output artifacts/v2_runs/r10/ ; preset configs/driver_model_v2e_w025_bdB.json"""
import argparse, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import signal_lib as L, r9_gate as G, nyc_uw as N  # noqa
from signal_calibrate import secant  # noqa

OUT = L.WORK / "artifacts" / "v2_runs" / "r10"
BD_A = G.NEW_PRESET                                    # target A preset (round 9)
BD_B = L.ROOT / "configs" / "driver_model_v2e_w025_bdB.json"
GRID = ["S0", "S1", "S2", "S3"]
NYC = ["nyc30", "nyc242", "nyc30_sb", "nyc242_sb"]


def m0_of(kw):
    """V0 / M0 driver rule on top of a state-dependence kw dict (any setting): original passenger rule, threshold driver rule, T_d = 1."""
    kw = dict(kw)
    kw.update(use_passenger_entry_br=False, passenger_model="M0", use_driver_online_br=False, driver_state_dependence=False, driver_decision_period=1)
    for k in ("driver_kappa_mean", "driver_kappa_delta", "driver_vp_floor"):
        kw.pop(k, None)
    return kw


def kw_sd(key, timing, kmean=None):
    if key in GRID:
        return G.kw_for(key, timing, kmean)
    kw = N.kw_of(key, 0.25, kmean); kw["driver_signal_demand"] = "entered"
    if timing != "legacy":
        kw["driver_decision_timing"] = timing
    return kw


def setting(key):
    return key if key in GRID else N.setting_of(key)


def _run(a):
    key, kw, share, seed = a
    return L.run_one(setting(key), kw, share, seed)


def seeds(key):
    return G.seeds_of(key) if key in GRID else (1, 2)


def target(a):
    OUT.mkdir(parents=True, exist_ok=True)
    f_ = OUT / "target_B.json"
    res = json.loads(f_.read_text()) if f_.exists() else {}
    with ProcessPoolExecutor(a.workers) as ex:
        for key in a.keys:
            r = {}
            for timing in ("legacy", "before_dispatch"):
                rs = list(ex.map(_run, [(key, m0_of(kw_sd(key, timing)), 0.75, s) for s in seeds(key)]))
                r[timing] = float(np.mean([x["mean_active"] for x in rs]))
            tA = L.load_params()[setting(key) if key in GRID else ("NYC30_M2" if key.startswith("nyc30") else "NYC242_M2")]["target_active"]
            res[key] = dict(target_A=tA, v0_legacy=r["legacy"], target_B=r["before_dispatch"], change=r["before_dispatch"] / r["legacy"] - 1)
            f_.write_text(json.dumps(res, indent=1)); print(key, {k: round(v, 4) for k, v in res[key].items()}, flush=True)


def cal(a):
    tg = json.loads((OUT / "target_B.json").read_text())
    f_ = OUT / "kappa_B.json"
    res = json.loads(f_.read_text()) if f_.exists() else {}
    A = json.loads(G.CAL.read_text()); AN = json.loads((G.OUT / "kappa_bd_nyc.json").read_text())
    with ProcessPoolExecutor(a.workers) as ex:
        for key in a.settings:
            sd = seeds(key)
            mean = lambda k, f="mean_active": float(np.mean([r[f] for r in ex.map(_run, [(key, kw_sd(key, "before_dispatch", k), 0.75, s) for s in sd])]))
            kA = (A[key]["kmean_new"] if key in A else AN[key]["kmean_new"])
            kB, act, hist = secant(lambda k: mean(k), kA, kA + 0.3, tg[key]["target_B"], -40, 40, maxit=14)
            runs = lambda k: list(ex.map(_run, [(key, kw_sd(key, "before_dispatch", k), 0.75, s) for s in sd]))
            rA, rB = runs(kA), runs(kB)
            m = lambda rs, f: float(np.mean([r[f] for r in rs]))
            res[key] = dict(target_A=tg[key]["target_A"], target_B=tg[key]["target_B"], kmean_A=kA, kmean_B=kB, active_A=m(rA, "mean_active"), active_B=m(rB, "mean_active"),
                            switches_A=m(rA, "switches_per_vehicle_day"), switches_B=m(rB, "switches_per_vehicle_day"),
                            eps_sd_A=m(rA, "eps_sd"), eps_sd_B=m(rB, "eps_sd"), hist=hist)
            f_.write_text(json.dumps(res, indent=1)); print(key, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[key].items() if k != "hist"}, flush=True)


def preset(a):
    d = json.loads(BD_A.read_text()); p = d["presets"]["sd_v2e_w025_bd"]
    kb = json.loads((OUT / "kappa_B.json").read_text()); tg = json.loads((OUT / "target_B.json").read_text())
    for k, v in kb.items():
        p["scenarios"][k]["kappa_mean"] = round(v["kmean_B"], 4)
        p["scenarios"][k].setdefault("derived_from", {})["target_A_kappa_mean"] = round(v["kmean_A"], 4)
    d["presets"] = {"sd_v2e_w025_bdB": p}
    d["status"] = "v2_round10_before_dispatch_targetB"
    d["note"] = ("Round 10: sd_v2e_w025 + driver_decision_timing = before_dispatch; kappa_mean calibrated to target B (V0 = M0 online fleet under before_dispatch at p=1, s=0.75). "
                 "NYC entries: replaced by target-B values only where calibrated (see artifacts/v2_runs/r10/kappa_B.json), otherwise equal to target A. Source " + str(OUT / "kappa_B.json"))
    BD_B.write_text(json.dumps(d, indent=1)); print({k: v["kappa_mean"] for k, v in p["scenarios"].items()})


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("target"); t.add_argument("--keys", nargs="+", default=GRID + NYC); t.add_argument("--workers", type=int, default=14); t.set_defaults(f=target)
    c = sub.add_parser("cal"); c.add_argument("--settings", nargs="+", default=GRID); c.add_argument("--workers", type=int, default=14); c.set_defaults(f=cal)
    p = sub.add_parser("preset"); p.set_defaults(f=preset)
    a = ap.parse_args(); a.f(a)


if __name__ == "__main__":
    main()
