#!/usr/bin/env python
"""Round 5 task 1: pickup / waiting / abandonment statistics of the passenger side under a p = 1 share scan.
  python tools/demand_diag.py --setting NYC242_M2 --seeds 1 2 3 4 --workers 6 [--gamma 0.1 --tag base]
Per run: pickup time (min) mean / median / P90 of served orders, queue wait (dispatch cycles before the match; 0 = matched
at the first dispatch), requests that expire after max_waiting (5) cycles, entry balking, idle stock, empty distance
(pickup + repositioning) per served order.  Output: artifacts/v2_runs/demand_diag/
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import signal_lib as L  # noqa: E402
import signal_diag as D  # noqa: E402

OUT = L.WORK / "artifacts" / "v2_runs" / "demand_diag"
SHARES = [0.05, 0.15, 0.25, 0.35, 0.5, 0.75, 0.95, 1.2]


def one(setting, share, seed, gamma=None, kw_over=None, price=1.0):
    kw = D.model_kw(setting, "sd", "available")
    if gamma is not None:
        kw["passenger_wait_sensitivity"] = gamma
    kw.update(kw_over or {})
    td, tt, vp, dd_test, dd_train = L.scenario_of(setting)
    n = td.shape[0]
    pick_t, pick_d, wait_idx = [], [], []
    acc = dict(balk=0.0, potential=0.0, repos_d=0.0, idle_sum=0.0, wait_pass_sum=0.0, congestion=0.0, steps=0)

    def obs(env, t):
        au = env.get_last_step_audit()
        st = env.get_last_step_stats()
        vo, po = au["service_vehicle_origin"], au["service_passenger_origin"]
        if len(vo):
            pick_t.append(tt[vo, po]); pick_d.append(env.travel_distance[vo, po]); wait_idx.append(au["service_wait_index"])
        ro, rd = au["reposition_origin"], au["reposition_destination"]
        if len(ro):
            acc["repos_d"] += float(env.travel_distance[ro, rd].sum())
        acc["balk"] += st["passenger_balk_count"]; acc["potential"] += st["potential_passenger_count"]
        acc["idle_sum"] += float(env.veh_count.sum()); acc["wait_pass_sum"] += float(env.pass_count.sum())
        acc["congestion"] += float(au["congestion_proxy"].mean()); acc["steps"] += 1

    rec, nveh, env = L.ev.run_policy(L.scenario_of(setting), L.ev.StaticPolicy(n, price, share), seed, kw,
                                     minutes=L.SETTINGS[setting]["minutes"], observer=obs)
    T = len(rec)
    days = T / 1440.0
    served = float(sum(r["served"] for r in rec)); entered = float(sum(r["entered"] for r in rec)); left = float(sum(r["left"] for r in rec))
    pt = np.concatenate(pick_t) if pick_t else np.array([np.nan]); pdist = np.concatenate(pick_d) if pick_d else np.array([np.nan])
    wi = np.concatenate(wait_idx) if wait_idx else np.array([np.nan])
    return dict(setting=setting, share=share, seed=seed, gamma=kw["passenger_wait_sensitivity"], mean_active=float(np.mean([r["active"] for r in rec])),
                utilization=float(sum(r["busy"] for r in rec) / max(sum(r["active"] for r in rec), 1e-9)),
                potential=acc["potential"] / days, entered=entered / days, balked=acc["balk"] / days, served=served / days, expired=left / days,
                served_over_entered=served / max(entered, 1e-9), expired_over_entered=left / max(entered, 1e-9),
                pickup_mean=float(pt.mean()), pickup_median=float(np.median(pt)), pickup_p90=float(np.percentile(pt, 90)),
                pickup_dist_mean=float(pdist.mean()), queue_wait_mean=float(wi.mean()), queue_wait_p90=float(np.percentile(wi, 90)),
                frac_wait0=float((wi == 0).mean()), idle_stock=acc["idle_sum"] / acc["steps"], waiting_requests=acc["wait_pass_sum"] / acc["steps"],
                congestion_mean=acc["congestion"] / acc["steps"],
                empty_dist_per_order=float((pdist.sum() + acc["repos_d"]) / max(served, 1.0)), pickup_dist_per_order=float(pdist.mean()),
                profit=float(sum(r["fare"] - r["expense"] for r in rec) / days), driver_hourly=float(sum(r["driver_pay"] for r in rec) / max(sum(r["active"] for r in rec) / 60.0, 1e-9)))


def _job(x):
    return one(*x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", default="NYC242_M2"); ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--shares", type=float, nargs="+", default=SHARES); ap.add_argument("--gamma", type=float, nargs="+", default=[None])
    ap.add_argument("--workers", type=int, default=6); ap.add_argument("--tag", default="base")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(a.setting, s, sd, g) for g in a.gamma for s in a.shares for sd in a.seeds]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(_job, jobs, chunksize=1))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "runs_{}_{}.csv".format(a.setting, a.tag), index=False)
    pd.set_option("display.width", 250)
    cols = [c for c in df.columns if c not in ("setting", "seed")]
    print(df[cols].groupby(["gamma", "share"]).mean().round(3).to_string())


if __name__ == "__main__":
    main()
