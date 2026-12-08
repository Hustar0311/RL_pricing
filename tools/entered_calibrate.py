#!/usr/bin/env python
"""Round 6: re-calibrate kappa_mean under --driver_signal_demand entered so that the mean online fleet at p = 1, s = 0.75
equals the V0 target of the setting (signal_params.json target_active, +-1%); theta_d and kappa_delta unchanged.
  python tools/entered_calibrate.py --settings S1 S2 S3 --workers 14
Writes artifacts/v2_runs/signal_entered/entered_params.json
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import signal_lib as L  # noqa: E402
from signal_calibrate import secant  # noqa: E402

OUT = L.WORK / "artifacts" / "v2_runs" / "signal_entered"
PARAMS = OUT / "entered_params.json"


def _job(a):
    setting, k, seed = a
    r = L.run_one(setting, L.build_kw(setting, "sd", "available", kmean=k, demand="entered"), 0.75, seed)
    return r["mean_active"], r["switches_per_vehicle_day"], r["eps_sd"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    target = {k: v["target_active"] for k, v in L.load_params().items()}
    with ProcessPoolExecutor(a.workers) as ex:
        for st in a.settings:
            seeds = L.SETTINGS[st]["seeds"] + (5, 6) * (len(L.SETTINGS[st]["seeds"]) < 6)

            def f(k):
                return float(np.mean([r[0] for r in ex.map(_job, [(st, k, s) for s in seeds])]))
            k0 = L.SETTINGS[st]["kmean"]
            k, act, hist = secant(f, k0, k0 - 0.4, target[st], -30, 30, maxit=12)
            rows = list(ex.map(_job, [(st, k, s) for s in seeds]))
            entry = dict(target_active=target[st], kmean_entered=k, active=act, switches=float(np.mean([r[1] for r in rows])),
                         eps_sd=float(np.mean([r[2] for r in rows])), kmean_served=k0, hist=hist)
            params = json.loads(PARAMS.read_text()) if PARAMS.exists() else {}
            params[st] = entry
            PARAMS.write_text(json.dumps(params, indent=1))
            print(st, json.dumps({x: (round(v, 4) if isinstance(v, float) else v) for x, v in entry.items() if x != "hist"}), flush=True)


if __name__ == "__main__":
    main()
