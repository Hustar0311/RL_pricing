#!/usr/bin/env python
"""Round 4: p = 1 share scan for each vp floor f (state-dependent preset, calibrated kappa_mean from floor_params.json).
  python tools/floor_scan.py --setting NYC242 --floors 0 0.2 0.3 --seeds 1 2 3 4 --workers 14 [--signal available] [--period 30]
Writes artifacts/v2_runs/vp_floor/scan_<setting>_<signal>_T<period>_runs.csv (one row per run; appended) and prints the
per-f table with 95% CI, the interior-solution verdict and eps_SD / eps_LR / switches at s = 0.75.
Interior solution: argmax profit s* > 0.05 AND profit(0.05) < max profit - 95% CI half-width of the paired difference.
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
import floor_calibrate as FC  # noqa: E402

SCALARS = ["mean_active", "utilization", "mean_idle", "omega", "driver_hourly", "pay_per_order", "served", "entered", "profit",
           "switches_per_vehicle_day", "eps_sd", "eps_lr", "online_share_vp_le0", "online_share_vp_le005", "online_share_vp_le043"]


def kappa_for(setting, floor, period, theta, signal="available"):
    saved = FC.load().get(FC.key(setting, floor, period, theta))
    if saved is not None:
        return saved["kmean"]
    if floor == 0 and period == 30 and signal == "available" and theta == L.SETTINGS[setting]["sd_theta"]:
        return L.SETTINGS[setting]["kmean"]
    raise KeyError("no calibrated kappa for {}".format(FC.key(setting, floor, period, theta)))


def make_kw(setting, floor, period, theta, signal="available", kdelta=None, kmean=None):
    p = FC.load().get(FC.key(setting, floor, period, theta), {})
    kd = kdelta if kdelta is not None else p.get("kdelta", L.KDELTA)
    km = kmean if kmean is not None else kappa_for(setting, floor, period, theta, signal)
    return L.build_kw(setting, "sd", signal, kmean=km, kdelta=kd, floor=floor, period=period, theta=theta)


def _job(a):
    setting, floor, period, theta, signal, share, seed, price = a
    r = L.run_one(setting, make_kw(setting, floor, period, theta, signal), share, seed, price=price)
    for k in ("omega_hourly", "active_hourly", "switches_hourly"):
        r[k] = json.dumps(r[k])
    return dict(setting=setting, floor=floor, period=period, theta=theta, signal=signal, share=share, seed=seed, price=price, **r)


def interior(df):
    """df: runs for one (setting, floor) with columns share, seed, profit.  Returns dict."""
    piv = df.pivot_table(index="seed", columns="share", values="profit")
    mean = piv.mean()
    best = float(mean.idxmax())
    lo = float(piv[0.05].mean())
    d = (piv[best] - piv[0.05]).to_numpy()
    m, h = L.ci95(d) if best != 0.05 else (0.0, 0.0)
    return dict(best_share=best, profit_best=float(mean.max()), profit_005=lo, diff=m, diff_ci=h, interior=bool(best > 0.05 and m > h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True)
    ap.add_argument("--floors", type=float, nargs="+", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--shares", type=float, nargs="+", default=L.SHARES)
    ap.add_argument("--signal", default="available")
    ap.add_argument("--period", type=int, default=30)
    ap.add_argument("--theta", type=float, default=None)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    theta = L.SETTINGS[a.setting]["sd_theta"] if a.theta is None else a.theta
    jobs = [(a.setting, f, a.period, theta, a.signal, s, sd, 1.0) for f in a.floors for s in a.shares for sd in a.seeds]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(_job, jobs, chunksize=1))
    df = pd.DataFrame(rows)
    FC.OUT.mkdir(parents=True, exist_ok=True)
    fn = FC.OUT / "scan_{}_{}_T{}{}_runs.csv".format(a.setting, a.signal, a.period, a.tag)
    if fn.exists():
        old = pd.read_csv(fn)
        old = old[~old.floor.isin(a.floors)]
        df = pd.concat([old, df])
    df.to_csv(fn, index=False)
    report(df)


def report(df):
    pd.set_option("display.width", 250)
    for f, g in df.groupby("floor"):
        agg = g.groupby("share")[SCALARS].mean()
        print("\n== floor", f)
        print(agg[SCALARS[:9]].round(3).to_string())
        print(interior(g))


if __name__ == "__main__":
    main()
