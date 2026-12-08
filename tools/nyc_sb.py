#!/usr/bin/env python
"""Round 6 task 4: supply-constrained scenario derived from NYC-30 the same way S1 was derived from the original grid:
demand x m, reserve incomes vp x c (so that the V0 operating point -- online fleet at p = 1, s = 0.75 -- stays at the NYC-30 value;
theta_d scales with c, kappa_delta unchanged), kappa_mean re-calibrated to the same V0 count.  Then the p = 1 share scan (sd_v2).
  python tools/nyc_sb.py calibrate --m 1.5 2 3 --workers 14
  python tools/nyc_sb.py scan --m 2 --seeds 1 2 3 4 --workers 14
Results: artifacts/v2_runs/nyc_sb/
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import signal_lib as L  # noqa: E402
from signal_calibrate import secant  # noqa: E402

OUT = L.WORK / "artifacts" / "v2_runs" / "nyc_sb"
PARAMS = OUT / "sb_params.json"
BASE = L.WORK / "scenarios" / "nyc_agg30"
NYC30 = "NYC30_M2"


def register(m, c, base="nyc30"):
    """Register (in this process) the scenario 'SB' with demand x m and vp x c; returns the setting name."""
    name = "SB_{}_{:.5f}".format(m, c)
    if name in L.SETTINGS:
        return name
    folder = BASE if base == "nyc30" else L.SETTINGS["NYC242_M2"]["folder"]
    td, tt, vp = (np.load(folder / n) for n in ("td.npy", "tt.npy", "vp.npy"))
    dd_test = np.load(folder / "dd_test.npy", mmap_mode="r"); dd_train = np.load(folder / "dd_train.npy", mmap_mode="r")
    if base == "nyc30":
        dd_test, dd_train = np.asarray(dd_test) * m, np.asarray(dd_train) * m
    else:  # NYC-242 is memory mapped; the scaled copies are produced lazily (the run reads only 1440 + 2880 minutes)
        dd_test, dd_train = np.asarray(dd_test[:2880]) * m, np.asarray(dd_train[-1440:]) * m
    L._CACHE[str(Path("/sb") / name)] = (td, tt, vp * c, dd_test, dd_train)
    st = dict(L.SETTINGS[NYC30 if base == "nyc30" else "NYC242_M2"])
    st.update(folder=Path("/sb") / name, sd_theta=0.2 * c, theta=0.63 * c)
    L.SETTINGS[name] = st
    return name


def _run(x):
    m, c, model, k, share, seed, base = x
    name = register(m, c, base)
    kw = L.build_kw(name, model, "available", kmean=k)
    r = L.run_one(name, kw, share, seed)
    r.update(m=m, c=c, kmean=k, share=share, seed=seed)
    for key in ("omega_hourly", "active_hourly", "switches_hourly"):
        r.pop(key, None)
    return r


def calibrate(a):
    OUT.mkdir(parents=True, exist_ok=True)
    target = L.load_params()["NYC30_M2" if a.base == "nyc30" else "NYC242_M2"]["target_active"]
    params = json.loads(PARAMS.read_text()) if PARAMS.exists() else {}
    pk = lambda m: str(m) if a.base == "nyc30" else "nyc242_{}".format(m)
    seeds_c = (1, 2, 3, 4) if a.base == "nyc30" else (1, 2)
    with ProcessPoolExecutor(a.workers) as ex:
        for m in a.m:
            def mean_active(model, c, k, seeds=seeds_c):
                rows = list(ex.map(_run, [(m, c, model, k, 0.75, s, a.base) for s in seeds]))
                return float(np.mean([r["mean_active"] for r in rows]))
            c0 = m ** 0.8 if a.base == "nyc30" else float(json.loads(PARAMS.read_text())[str(m)]["c"])
            lc, act, hc = secant(lambda lc: mean_active("v0", float(np.exp(lc)), None), float(np.log(c0)), float(np.log(c0 * 1.25)), target, -6, 6, maxit=10)
            c = float(np.exp(lc))
            k0 = 0.88 if a.base == "nyc30" else float(json.loads(PARAMS.read_text())[str(m)]["kmean"])
            k, actk, hk = secant(lambda k: mean_active("sd", c, k), k0, k0 + 0.4, target, -15, 15, maxit=10)
            rows = list(ex.map(_run, [(m, c, "sd", k, 0.75, s, a.base) for s in seeds_c]))
            params[pk(m)] = dict(m=m, c=c, v0_active=act, target=target, kmean=k, sd_active=actk,
                                  switches=float(np.mean([r["switches_per_vehicle_day"] for r in rows])), eps_sd=float(np.mean([r["eps_sd"] for r in rows])),
                                  served_over_entered=float(np.mean([r["served_over_entered"] for r in rows])), utilization=float(np.mean([r["utilization"] for r in rows])))
            PARAMS.write_text(json.dumps(params, indent=1))
            print(a.base, m, json.dumps({x: round(v, 4) for x, v in params[pk(m)].items()}), flush=True)


def scan(a):
    p = json.loads(PARAMS.read_text())[str(a.m[0]) if a.base == "nyc30" else "nyc242_{}".format(a.m[0])]
    m, c, k = p["m"], p["c"], p["kmean"]
    jobs = [(m, c, "sd", k, s, sd, a.base) for s in L.SHARES for sd in a.seeds]
    jobs.sort(key=lambda j: -j[4])
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(_run, jobs, chunksize=1))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "scan_m{}_{}.csv".format(m, a.base), index=False)
    pv = df.pivot_table(index="seed", columns="share", values="profit")
    best = float(pv.mean().idxmax())
    d = pv[best] - pv[0.05]
    print(df.groupby("share")[["mean_active", "utilization", "served", "served_over_entered", "driver_hourly", "profit", "switches_per_vehicle_day"]].mean().round(3).to_string())
    print("best share", best, "profit(best)-profit(0.05) = %.0f +- %.0f" % L.ci95(d.values) if best != 0.05 else "best share 0.05")
    sv = df.pivot_table(index="seed", columns="share", values="served")
    e = (np.log(sv[0.95]) - np.log(sv[0.5])) / (np.log(0.95) - np.log(0.5))
    print("served elasticity to s (0.5 -> 0.95):", L.ci95(e.values))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["calibrate", "scan"])
    ap.add_argument("--m", type=float, nargs="+", default=[1.5, 2.0, 3.0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--base", default="nyc30")
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    {"calibrate": calibrate, "scan": scan}[a.which](a)
