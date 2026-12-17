#!/usr/bin/env python
"""Round 14 F2: kappa_mean calibration (target B) for the theta_d settings S1t05 / S1t03 / S1t01 on the benchmark instance.
Target = the benchmark's V0 (= M0 driver rule) online fleet under before_dispatch at p = 1, s = 0.75 (artifacts/v2_runs/r10/target_B.json, S1), i.e. the same baseline
supply for every theta_d; M2, T_d = 30, kappa_delta = 3.7, w = 0.25, available signal; the same procedure as tools/r10_cal.py.
  python tools/r14_cal.py --settings S1t05 S1t03 S1t01 --workers 14   -> artifacts/v2_runs/r11/f2_kappa.json   (then: python tools/r14_settings.py preset)"""
import argparse, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import signal_lib as L, r9_gate as G  # noqa
from signal_calibrate import secant  # noqa

OUT = L.WORK / "artifacts/v2_runs/r11/f2_kappa.json"
GUESS = {"S1t05": 2.4, "S1t03": 3.6148, "S1t01": 10.8133}


def _run(a):
    setting, kw, share, seed = a
    return L.run_one(setting, kw, share, seed)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--settings", nargs="+", default=list(GUESS)); ap.add_argument("--workers", type=int, default=14); a = ap.parse_args()
    target = json.loads((L.WORK / "artifacts/v2_runs/r10/target_B.json").read_text())["S1"]["target_B"]
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    with ProcessPoolExecutor(a.workers) as ex:
        for st in a.settings:
            sd = G.seeds_of(st)
            def mean(k, f="mean_active"):
                return float(np.mean([r[f] for r in ex.map(_run, [(st, G.kw_for(st, "before_dispatch", k), 0.75, s) for s in sd])]))
            k0 = GUESS[st]
            kB, act, hist = secant(mean, k0, k0 + 0.3, target, -40, 40, maxit=14)
            rs = list(ex.map(_run, [(st, G.kw_for(st, "before_dispatch", kB), 0.75, s) for s in sd]))
            res[st] = dict(target_B=target, kmean_B=kB, active_B=float(np.mean([r["mean_active"] for r in rs])), eps_sd_B=float(np.mean([r["eps_sd"] for r in rs])),
                           switches_B=float(np.mean([r["switches_per_vehicle_day"] for r in rs])), theta_d=L.SETTINGS[st]["theta"], hist=hist)
            OUT.write_text(json.dumps(res, indent=1)); print(st, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[st].items() if k != "hist"}, flush=True)


if __name__ == "__main__":
    main()
