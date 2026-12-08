#!/usr/bin/env python
"""Round 6 task 1: does --driver_signal_demand entered leave the normal operating range unchanged?
  python tools/signal_entered.py normal --settings S0 S1 S2 S3 NYC242_M2 --workers 14 [--signal available]
At p = 1, s = 0.75 (sd_v2): paired (served vs entered, same seed) differences of the mean online fleet, omega, switches, eps_SD and the
correlation of the 24-hour omega curves.  Criterion: |online diff| <= 1 %, |eps_SD diff| <= half-width of the paired 95% CI.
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

OUT = L.WORK / "artifacts" / "v2_runs" / "signal_entered"


def kw_for(setting, demand, kmean=None):
    return L.build_kw(setting, "sd", "available", kmean=kmean, demand=demand)


def _job(x):
    setting, demand, seed, kmean = x
    r = L.run_one(setting, kw_for(setting, demand, kmean), 0.75, seed)
    return dict(setting=setting, demand=demand, seed=seed, kmean=kmean, mean_active=r["mean_active"], omega=r["omega"],
                switches=r["switches_per_vehicle_day"], eps_sd=r["eps_sd"], served=r["served"], utilization=r["utilization"],
                omega_hourly=json.dumps(r["omega_hourly"]))


def normal(a):
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(st, dm, sd, None) for st in a.settings for dm in ("served", "entered") for sd in L.std_seeds(st)]
    jobs.sort(key=lambda j: -j[0].startswith("NYC"))
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(_job, jobs, chunksize=1))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "normal_runs.csv", index=False)
    summarize(df)


def summarize(df):
    out = []
    for st, g in df.groupby("setting"):
        sv, en = g[g.demand == "served"].set_index("seed"), g[g.demand == "entered"].set_index("seed")
        d = lambda c: (en[c] - sv[c])
        row = dict(setting=st, n=len(sv), active_served=sv.mean_active.mean(), active_entered=en.mean_active.mean(),
                   active_rel_diff=float((en.mean_active.mean() / sv.mean_active.mean() - 1)))
        for c in ("omega", "switches", "eps_sd"):
            m, h = L.ci95(d(c).values)
            row.update({c + "_served": sv[c].mean(), c + "_entered": en[c].mean(), c + "_diff": m, c + "_ci": h})
        cs = [np.corrcoef(json.loads(sv.loc[i, "omega_hourly"]), json.loads(en.loc[i, "omega_hourly"]))[0, 1] for i in sv.index]
        row["omega_curve_corr"] = float(np.mean(cs))
        row["pass_online_1pct"] = bool(abs(row["active_rel_diff"]) <= 0.01)
        row["pass_eps_sd"] = bool(abs(row["eps_sd_diff"]) <= row["eps_sd_ci"])
        out.append(row)
    res = pd.DataFrame(out)
    pd.set_option("display.width", 250)
    print(res.round(4).T.to_string())
    res.to_csv(OUT / "normal_summary.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["normal"])
    ap.add_argument("--settings", nargs="+", default=["S0", "S1", "S2", "S3", "NYC242_M2"])
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    normal(a)
