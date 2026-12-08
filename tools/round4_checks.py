#!/usr/bin/env python
"""Round 4 task 5: (1) S0 profit-maximising share, state-dependent model, available vs online signal, many seeds;
(2) S2 online-to-pay elasticity with 12 seeds (per-seed values).  Output: artifacts/v2_runs/vp_floor/task5_*.csv
  python tools/round4_checks.py s0 --seeds 20 --workers 6 ;  python tools/round4_checks.py s2 --seeds 12 --workers 6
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
import floor_calibrate as FC  # noqa: E402


def _job(a):
    setting, signal, share, seed = a
    r = L.run_one(setting, D.model_kw(setting, "sd", signal), share, seed)
    return dict(setting=setting, signal=signal, share=share, seed=seed, mean_active=r["mean_active"], served=r["served"],
                profit=r["profit"], entered=r["entered"], driver_hourly=r["driver_hourly"], omega=r["omega"], utilization=r["utilization"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["s0", "s2"])
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    seeds = range(1, a.seeds + 1)
    if a.which == "s0":
        jobs = [("S0", sg, s, sd) for sg in ("available", "online") for s in (0.05, 0.15, 0.25, 0.35) for sd in seeds]
    else:
        jobs = [("S2", sg, s, sd) for sg in ("available", "online") for s in (0.75 * 0.95, 0.75, 0.75 * 1.05, 0.6, 0.9) for sd in seeds]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(_job, jobs, chunksize=2))
    df = pd.DataFrame(rows)
    FC.OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(FC.OUT / "task5_{}_runs.csv".format(a.which), index=False)
    if a.which == "s0":
        for sg, g in df.groupby("signal"):
            piv = g.pivot_table(index="seed", columns="share", values="profit")
            print(sg, piv.mean().round(0).to_dict())
            for s in (0.15, 0.25, 0.35):
                print("  profit(%.2f)-profit(0.05):" % s, L.ci95((piv[s] - piv[0.05]).values))
            print("  best-share counts:", piv.idxmax(axis=1).value_counts().to_dict())
    else:
        for sg, g in df.groupby("signal"):
            piv = g.pivot_table(index="seed", columns="share", values="mean_active")
            e = (np.log(piv[0.75 * 1.05]) - np.log(piv[0.75 * 0.95])) / (np.log(1.05) - np.log(0.95))
            print(sg, "online elasticity to pay: mean/CI", L.ci95(e.values), "per-seed sd", float(e.std()), "min/max", float(e.min()), float(e.max()))
            print("  mean active at 0.7125/0.75/0.7875:", piv[[0.75 * 0.95, 0.75, 0.75 * 1.05]].mean().round(3).tolist(), " sd of active at 0.75:", float(piv[0.75].std()))
            sv = g.pivot_table(index="seed", columns="share", values="served")
            es = (np.log(sv[0.9]) - np.log(sv[0.6])) / (np.log(0.9) - np.log(0.6))
            print("  served elasticity to s (0.6->0.9):", L.ci95(es.values))
            # paired-difference CI is what the elasticity uses; compare with the naive ratio of means
            print("  elasticity from means:", float((np.log(piv[0.75*1.05].mean()) - np.log(piv[0.75*0.95].mean())) / (np.log(1.05) - np.log(0.95))))


if __name__ == "__main__":
    main()
