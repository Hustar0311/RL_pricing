#!/usr/bin/env python
"""NYC-242 joint calibration of (kappa_mean, kappa_delta, theta_d) with state-dependent driver decisions.

Pure simulation (no training).  Setup as the theta check: Lambda=1, p==1, s=0.75, T_d=30 (defer),
warm-up 1440 min, 2 evaluation days, common random numbers per seed.
  (a) kappa_mean: mean online vehicles / V0-threshold-rule online vehicles == 1 (+-2%)  [secant solve]
  (b) kappa_delta: switches per vehicle-day == 1.91 (+-15%)                              [grid over delta]
  (c) theta_d: eps_sim in [0.249, 0.557], close to 0.416                                 [grid over theta]
Stage 1 solves kappa_mean for every (theta, delta) cell with one seed; stage 2 confirms candidates with 3 seeds.
  python tools/calibrate_state_dependence.py search --thetas 0.2 0.63 --deltas 4 6 8 --workers 8
  python tools/calibrate_state_dependence.py confirm --cells 0.63:6.0:0.3 ... --seeds 1 2 3
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
import theta_check  # noqa: E402

OUT = ROOT.parent / "artifacts" / "nyc_driver_params" / "v2_calib"
V0_RUNS = ROOT.parent / "artifacts" / "nyc_driver_params" / "v2_check" / "runs"
TARGET_SWITCH, EPS_LO, EPS_HI, EPS_DATA = 1.91, 0.249, 0.557, 0.416


def v0_active(seed):
    return float(pd.read_csv(V0_RUNS / "v0_th1_c1_s{}.csv".format(seed)).active.mean())


def evaluate(theta, kmean, kdelta, seed, minutes=2880, warmup=1440, comp=1.0, tag="eval"):
    """One run; returns summary metrics and writes the per-minute csv."""
    frame, vp, meta = theta_check.run(theta, seed, comp, "logit", minutes, warmup, 30, 30, 1.0, 0.00848, quiet=True,
                                      kappa_mean=kmean, kappa_delta=kdelta, track_states=True)
    n = len(vp)
    eps = np.array(frame.pop("eps").tolist())
    sw = (frame.switch_on + frame.switch_off).sum() / n / (minutes / 1440.0)
    hr = frame.t // 60 % 24
    dec = frame.groupby(hr)
    out = dict(theta=theta, kappa_mean=kmean, kappa_delta=kdelta, seed=seed, comp=comp,
               mean_active=float(frame.active.mean()), active_ratio_v0=float(frame.active.mean() / v0_active(seed)),
               switches_per_vehicle_day=float(sw), eps_sim=float(eps[:, 0].sum() / eps[:, 1].sum()),
               omega_mean=float(frame.omega.mean()), omega_18_22=float(dec.omega.mean().loc[18:22].mean()),
               omega_night_min=float(dec.omega.mean().min()), seconds=meta["seconds"])
    os.makedirs(OUT / "runs", exist_ok=True)
    frame["n_vehicles"] = n
    frame.to_csv(OUT / "runs" / "{}_th{:g}_km{:.3f}_kd{:g}_c{:g}_s{}.csv".format(tag, theta, kmean, kdelta, comp, seed),
                 index=False)
    return out


def solve_cell(args):
    """Secant solve of kappa_mean so that active ratio == 1 for one (theta, delta, seed) cell."""
    theta, kdelta, seed = args
    hist = []
    k_prev, k = None, 0.0
    for it in range(8):
        r = evaluate(theta, k, kdelta, seed, tag="srch")
        hist.append(r)
        err = r["active_ratio_v0"] - 1.0
        if abs(err) < 0.01:
            break
        if k_prev is None:
            k_new = k + (1.5 if err < 0 else -1.5)
        else:
            e_prev = hist[-2]["active_ratio_v0"] - 1.0
            slope = (err - e_prev) / (k - k_prev) if k != k_prev else 0.05
            slope = slope if slope > 1e-3 else 0.05  # active count increases with kappa_mean
            k_new = k - err / slope
        k_prev, k = k, float(np.clip(k_new, -12, 12))
    best = min(hist, key=lambda h: abs(h["active_ratio_v0"] - 1.0))
    best["iterations"] = len(hist)
    return best


def confirm_one(args):
    theta, kmean, kdelta, seed, comp = args
    return evaluate(theta, kmean, kdelta, seed, comp=comp, tag="conf")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search")
    s.add_argument("--thetas", type=float, nargs="+", default=[0.2, 0.4, 0.63, 1.0, 1.5, 2.03])
    s.add_argument("--deltas", type=float, nargs="+", default=[4.0, 6.0, 8.0, 10.0])
    s.add_argument("--pairs", nargs="+", help="explicit theta:delta cells (overrides --thetas/--deltas)")
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--workers", type=int, default=8)
    s.add_argument("--out", default="search_stage1.csv")
    c = sub.add_parser("confirm")
    c.add_argument("--cells", nargs="+", required=True, help="theta:kappa_mean:kappa_delta")
    c.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    c.add_argument("--workers", type=int, default=8)
    c.add_argument("--comp", type=float, default=1.0, help="driver pay multiplier (0.95 / 1.05 for equilibrium elasticity)")
    c.add_argument("--out", default="confirm.csv")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "search":
        jobs = [(t, d, a.seed) for t in a.thetas for d in a.deltas]
        if a.pairs:
            jobs = [(float(p.split(":")[0]), float(p.split(":")[1]), a.seed) for p in a.pairs]
        with ProcessPoolExecutor(a.workers) as ex:
            rows = list(ex.map(solve_cell, jobs))
    else:
        jobs = [tuple(float(x) for x in cell.split(":")) + (sd,) for cell in a.cells for sd in a.seeds]
        jobs = [(t, k, d, sd, a.comp) for (t, k, d, sd) in jobs]
        with ProcessPoolExecutor(a.workers) as ex:
            rows = list(ex.map(confirm_one, jobs))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / a.out, index=False)
    print(df.round(3).to_string())


if __name__ == "__main__":
    main()
