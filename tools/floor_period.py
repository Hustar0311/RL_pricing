#!/usr/bin/env python
"""Round 4 task 3: decision-period sensitivity (simulation side).
For decision period T_d = 60 min (the data's hourly period), and for each kappa_delta in a grid, solve kappa_mean so the online-vehicle count at
p = 1, s = 0.75 equals the current V0 (+-1%), record switches/vehicle/day and eps_SD (same formula as the data).  Then pick kappa_delta by linear
interpolation to the data switch target (1.91) and confirm with a final solve + 4-seed measurement.
  python tools/floor_period.py --setting NYC242 --theta 0.2 --period 60 --kdeltas 2.5 3.0 3.5 4.0 --floor 0 --workers 14
Output: artifacts/v2_runs/vp_floor/period_<setting>_th<theta>_T<period>_f<floor>.json
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import signal_lib as L  # noqa: E402
import floor_calibrate as FC  # noqa: E402
from signal_calibrate import secant  # noqa: E402

TARGET_SWITCH = 1.91


def _job(a):
    setting, kw, share, seed = a
    r = L.run_one(setting, kw, share, seed)
    return r["mean_active"], r["switches_per_vehicle_day"], r["eps_sd"], r["eps_lr"]


def measure(ex, setting, kw, seeds=None, share=0.75):
    seeds = seeds or L.SETTINGS[setting]["seeds"]
    rows = list(ex.map(_job, [(setting, kw, share, s) for s in seeds]))
    return np.array(rows)  # seeds x 4


def solve(ex, setting, theta, period, kdelta, floor, target, k0=0.0):
    cache = {}

    def f(k):
        r = measure(ex, setting, L.build_kw(setting, "sd", kmean=k, kdelta=kdelta, floor=floor, period=period, theta=theta))
        cache[k] = r.mean(axis=0)
        return float(r[:, 0].mean())
    k, act, hist = secant(f, k0, k0 + 0.5, target, -12, 12, maxit=9)
    return k, act, cache[k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", default="NYC242")
    ap.add_argument("--theta", type=float, default=0.2)
    ap.add_argument("--period", type=int, default=60)
    ap.add_argument("--floor", type=float, default=0.0)
    ap.add_argument("--kdeltas", type=float, nargs="+", default=[2.5, 3.0, 3.5, 4.0])
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--final_seeds", type=int, default=4)
    a = ap.parse_args()
    FC.OUT.mkdir(parents=True, exist_ok=True)
    out = dict(setting=a.setting, theta=a.theta, period=a.period, floor=a.floor, grid=[])
    with ProcessPoolExecutor(a.workers) as ex:
        target = measure(ex, a.setting, L.build_kw(a.setting, "v0"))[:, 0].mean()
        out["target_active"] = float(target)
        k_prev = 0.0
        for kd in a.kdeltas:
            k, act, m = solve(ex, a.setting, a.theta, a.period, kd, a.floor, target, k0=k_prev)
            k_prev = k
            out["grid"].append(dict(kdelta=kd, kmean=k, active=act, ratio=act / target, switches=float(m[1]), eps_sd=float(m[2]), eps_lr=float(m[3])))
            print(out["grid"][-1], flush=True)
        kds = np.array([g["kdelta"] for g in out["grid"]])
        sws = np.array([g["switches"] for g in out["grid"]])
        # switches increase with kdelta^-1 ... interpolate (monotone not assumed: use np.interp on sorted switches)
        order = np.argsort(sws)
        kd_star = float(np.interp(TARGET_SWITCH, sws[order], kds[order]))
        k, act, m = solve(ex, a.setting, a.theta, a.period, kd_star, a.floor, target, k0=out["grid"][-1]["kmean"])
        seeds = tuple(range(1, a.final_seeds + 1))
        rows = measure(ex, a.setting, L.build_kw(a.setting, "sd", kmean=k, kdelta=kd_star, floor=a.floor, period=a.period, theta=a.theta), seeds=seeds)
        out["final"] = dict(kdelta=kd_star, kmean=k, active_ratio=float(rows[:, 0].mean() / target), switches=L.ci95(rows[:, 1]),
                            eps_sd=L.ci95(rows[:, 2]), eps_lr=L.ci95(rows[:, 3]), seeds=list(seeds))
        print(out["final"], flush=True)
    fn = FC.OUT / "period_{}_th{:g}_T{}_f{:g}.json".format(a.setting, a.theta, a.period, a.floor)
    fn.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
