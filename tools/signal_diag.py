#!/usr/bin/env python
"""Round-3 signal diagnostic: p = 1 share scan under the three driver models (tasks 1 and 3).

  python tools/signal_diag.py scan --signal available --settings NYC242 NYC242_M2 S0 S1 --workers 14
  python tools/signal_diag.py scan --signal online    --settings NYC242 NYC242_M2 S0 S1 --workers 14
Output (artifacts/v2_runs/signal_diag/): scan_<signal>_runs.csv (one row per run) and scan_<signal>.csv (means over
seeds/days), plus the "signal distortion" verdict:  online(s=0.05)/online(s=0.75) >= 0.5 and
driver_hourly(s=0.05)/driver_hourly(s=0.75) <= 0.2.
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

MODELS = ["v0", "v2", "sd"]
SCALARS = ["mean_active", "utilization", "mean_idle", "omega", "driver_hourly", "pay_per_order", "served", "entered",
           "profit", "switches_per_vehicle_day", "online_share_vp_le0", "online_share_vp_le005"]


def model_kw(setting, model, signal):
    if signal == "online":
        p = L.load_params()[setting]
        return L.build_kw(setting, model, "online", p["c"], kmean=p["kmean_online"] if model == "sd" else None)
    return L.build_kw(setting, model, "available")


def _job(a):
    setting, model, signal, share, seed = a
    r = L.run_one(setting, model_kw(setting, model, signal), share, seed)
    return dict(setting=setting, model=model, signal=signal, share=share, seed=seed, **r)


def scan(args):
    jobs = [(st, m, args.signal, s, seed) for st in args.settings for m in MODELS for s in args.shares
            for seed in L.SETTINGS[st]["seeds"]]
    # longest jobs first
    jobs.sort(key=lambda j: -(j[0].startswith("NYC")))
    with ProcessPoolExecutor(args.workers) as ex:
        rows = list(ex.map(_job, jobs, chunksize=1))
    df = pd.DataFrame(rows)
    L.OUT_DIAG.mkdir(parents=True, exist_ok=True)
    tag = args.tag or args.signal
    for k in ("omega_hourly", "active_hourly", "switches_hourly"):
        df[k] = df[k].map(json.dumps)
    df.to_csv(L.OUT_DIAG / "scan_{}_runs.csv".format(tag), index=False)
    agg = df.groupby(["setting", "model", "signal", "share"])[SCALARS + ["vp_le0", "vp_le005"]].mean().reset_index()
    agg.to_csv(L.OUT_DIAG / "scan_{}.csv".format(tag), index=False)
    verdict(agg).to_csv(L.OUT_DIAG / "scan_{}_verdict.csv".format(tag), index=False)
    print_tables(agg)


def verdict(agg):
    out = []
    for (st, m, sg), g in agg.groupby(["setting", "model", "signal"]):
        g = g.set_index("share")
        lo, hi = g.loc[0.05], g.loc[0.75]
        r_on, r_w = lo.mean_active / hi.mean_active, lo.driver_hourly / hi.driver_hourly
        best = float(g.profit.idxmax())
        out.append(dict(setting=st, model=m, signal=sg, online_ratio=r_on, hourly_ratio=r_w,
                        distorted=bool(r_on >= 0.5 and r_w <= 0.2), best_share=best, best_profit=float(g.profit.max()),
                        interior=bool(0.05 < best < 1.2), online_share_vp_le0_at_0p05=float(lo.online_share_vp_le0),
                        online_share_vp_le005_at_0p05=float(lo.online_share_vp_le005)))
    return pd.DataFrame(out)


def print_tables(agg):
    pd.set_option("display.width", 250)
    for (st, m, sg), g in agg.groupby(["setting", "model", "signal"]):
        print("\n==", st, m, sg)
        print(g[["share"] + SCALARS[:9]].round(3).to_string(index=False))
    print(verdict(agg).round(3).to_string(index=False))


def standard(args):
    rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        for st in args.settings:
            for sg in args.signals:
                for m in MODELS:
                    res = L.standard_measure(st, model_kw(st, m, sg), ex)
                    row = dict(setting=st, model=m, signal=sg, n_seeds=res["n_seeds"])
                    for k in ("served_over_entered", "online_elasticity_to_pay", "served_elasticity_to_share", "mean_active"):
                        row[k], row[k + "_ci"] = res[k]
                    rows.append(row)
                    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    L.OUT_DIAG.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(L.OUT_DIAG / "standard_{}.csv".format(args.tag), index=False)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    st = sub.add_parser("standard")
    st.add_argument("--settings", nargs="+", required=True)
    st.add_argument("--signals", nargs="+", default=["available", "online"])
    st.add_argument("--workers", type=int, default=12)
    st.add_argument("--tag", default="all")
    sc = sub.add_parser("scan")
    sc.add_argument("--signal", choices=["available", "online"], required=True)
    sc.add_argument("--settings", nargs="+", required=True)
    sc.add_argument("--shares", type=float, nargs="+", default=L.SHARES)
    sc.add_argument("--workers", type=int, default=12)
    sc.add_argument("--tag", default=None)
    a = ap.parse_args()
    standard(a) if a.cmd == "standard" else scan(a)


if __name__ == "__main__":
    main()
