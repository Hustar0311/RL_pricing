#!/usr/bin/env python
"""NYC-242 fixed-share diagnostic (pure simulation, p == 1): does platform profit have an interior optimum in s?

Driver models: v0 threshold rule (T_d = 1); logit theta=0.63 T_d=30 no state dependence; logit with state dependence
(--sd theta:kappa_mean:kappa_delta).  Passenger entry BR is off (potential demand is served as in the theta check), so
s acts only through driver supply.  s = 0.75 * comp.  Profit = fare - expense (driver pay included in expense).
  python tools/nyc_share_diagnostic.py --sd 0.2:0.0:3.7 --workers 12
"""
import argparse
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

SHARES = [0.05, 0.15, 0.25, 0.35, 0.5, 0.75, 0.95, 1.2]
OUT = ROOT.parent / "artifacts" / "nyc_driver_params" / "v2_calib"


def job(a):
    model, share, seed, sd = a
    comp = share / 0.75
    if model == "v0":
        fr, vp, meta = theta_check.run(1.0, seed, comp, "v0", 2880, 1440, 1, 30, 1.0, 0.00848, quiet=True)
    elif model == "logit063":
        fr, vp, meta = theta_check.run(0.63, seed, comp, "logit", 2880, 1440, 30, 30, 1.0, 0.00848, quiet=True)
    else:
        th, km, kd = sd
        fr, vp, meta = theta_check.run(th, seed, comp, "logit", 2880, 1440, 30, 30, 1.0, 0.00848, quiet=True,
                                       kappa_mean=km, kappa_delta=kd)
    return dict(model=model, share=share, seed=seed, profit=float((fr.fare - fr.expense).sum()) / 2,
                served=float(fr.served.sum()) / 2, revenue=float(fr.fare.sum()) / 2,
                driver_pay=float(fr.pay.sum()) / 2, mean_active=float(fr.active.mean()),
                served_per_potential=float(fr.served.sum() / max(fr.potential.sum(), 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sd", default=None, help="theta:kappa_mean:kappa_delta of the calibrated model")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    a = ap.parse_args()
    sd = tuple(float(x) for x in a.sd.split(":")) if a.sd else None
    models = ["v0", "logit063"] + (["calibrated"] if sd else [])
    jobs = [(m, s, sd_, sd) for m in models for s in SHARES for sd_ in a.seeds]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(job, jobs))
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "nyc_share_diagnostic_runs.csv", index=False)
    g = df.groupby(["model", "share"]).mean(numeric_only=True).drop(columns="seed").reset_index()
    g.to_csv(OUT / "nyc_share_diagnostic.csv", index=False)
    print(g.round(2).to_string())


if __name__ == "__main__":
    main()
