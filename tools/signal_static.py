#!/usr/bin/env python
"""Task 3: coarse constant (p, s) static sweep, M2 passenger entry, 2 search days (one day per seed), state-dependent
driver model, both signals.  p in [1/3, 3] step 0.2, s in [0.05, 1.2] step 0.1.
  python tools/signal_static.py --settings NYC30_M2 S1 --workers 14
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
from signal_diag import model_kw  # noqa: E402

PS = np.round(np.concatenate([[1 / 3], np.arange(0.4, 3.0 + 1e-9, 0.2)]), 4)
SS = np.round(np.arange(0.05, 1.2 + 1e-9, 0.1), 4)
SEEDS = (101, 102)


def _job(a):
    setting, model, signal, p, s, seed = a
    r = L.run_one(setting, model_kw(setting, model, signal), float(s), seed, price=float(p), minutes=1440)
    return dict(setting=setting, model=model, signal=signal, p=float(p), s=float(s), seed=seed, profit=r["profit"],
                driver_hourly=r["driver_hourly"], mean_active=r["mean_active"], served=r["served"], utilization=r["utilization"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", nargs="+", required=True)
    ap.add_argument("--model", default="sd")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    out = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for st in a.settings:
            for sg in ("available", "online"):
                jobs = [(st, a.model, sg, p, s, sd) for p in PS for s in SS for sd in SEEDS]
                df = pd.DataFrame(list(ex.map(_job, jobs, chunksize=2)))
                g = df.groupby(["p", "s"]).mean(numeric_only=True).reset_index()
                best = g.loc[g.profit.idxmax()]
                ref = pd.DataFrame(list(ex.map(_job, [(st, a.model, sg, best.p, 0.75, sd) for sd in SEEDS]))).mean(numeric_only=True)
                out["{}|{}".format(st, sg)] = dict(p_star=float(best.p), s_star=float(best.s), profit=float(best.profit),
                                                   hourly_at_opt=float(best.driver_hourly), active_at_opt=float(best.mean_active),
                                                   hourly_s075_same_p=float(ref.driver_hourly), profit_s075_same_p=float(ref.profit),
                                                   boundary_s=bool(best.s in (SS[0], SS[-1])), boundary_p=bool(best.p in (PS[0], PS[-1])))
                g.to_csv(L.OUT_DIAG / "static_{}_{}.csv".format(st, sg), index=False)
                print(st, sg, json.dumps(out["{}|{}".format(st, sg)]), flush=True)
    (L.OUT_DIAG / "static_summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
