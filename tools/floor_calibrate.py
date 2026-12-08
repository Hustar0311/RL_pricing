#!/usr/bin/env python
"""Round 4: re-calibrate kappa_mean for each vp floor f (state-dependent logit, theta_d and kappa_delta fixed) so that
the mean online-vehicle count at p = 1, s = 0.75 equals the current V0 (no floor) count of the same setting (+-1%).
Also records the V0 count with the floor (reported, not calibrated).
  python tools/floor_calibrate.py --setting NYC242 --floor 0.3 [--period 30 --theta 0.2] --workers 2
Merges into artifacts/v2_runs/vp_floor/floor_params.json under key "<setting>|f=<f>|T=<period>|th=<theta>".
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

OUT = L.WORK / "artifacts" / "v2_runs" / "vp_floor"
PARAMS = OUT / "floor_params.json"


def key(setting, floor, period, theta):
    return "{}|f={:g}|T={}|th={:g}".format(setting, floor, period, theta)


def load():
    return json.loads(PARAMS.read_text()) if PARAMS.exists() else {}


def _job(a):
    setting, kw, share, seed = a
    r = L.run_one(setting, kw, share, seed)
    return r["mean_active"], r["switches_per_vehicle_day"], r["eps_sd"]


def measure(ex, setting, kw, share=0.75):
    seeds = L.SETTINGS[setting]["seeds"]
    rows = list(ex.map(_job, [(setting, kw, share, s) for s in seeds]))
    return tuple(float(np.mean([r[i] for r in rows])) for i in range(3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True)
    ap.add_argument("--floor", type=float, required=True)
    ap.add_argument("--period", type=int, default=30)
    ap.add_argument("--theta", type=float, default=None)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--k0", type=float, default=0.0)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    st = L.SETTINGS[a.setting]
    theta = st["sd_theta"] if a.theta is None else a.theta
    with ProcessPoolExecutor(a.workers) as ex:
        target = measure(ex, a.setting, L.build_kw(a.setting, "v0"))[0]
        v0_floor = measure(ex, a.setting, L.build_kw(a.setting, "v0", floor=a.floor))[0] if a.floor else target
        cache = {}

        def f_k(k):
            r = measure(ex, a.setting, L.build_kw(a.setting, "sd", kmean=k, floor=a.floor, period=a.period, theta=theta))
            cache[k] = r
            return r[0]
        k, act, hist = secant(f_k, a.k0, a.k0 + 0.5, target, -12, 12, maxit=9)
        _, sw, eps = cache[k]
    entry = dict(setting=a.setting, floor=a.floor, period=a.period, theta=theta, kdelta=L.KDELTA, kmean=k,
                 target_v0_active=target, v0_active_with_floor=v0_floor, sd_active=act, ratio=act / target,
                 switches=sw, eps_sd_cal=eps, hist=[[x, y] for x, y in hist])
    params = load()
    params[key(a.setting, a.floor, a.period, theta)] = entry
    PARAMS.write_text(json.dumps(params, indent=1))
    print(json.dumps({k_: (round(v, 4) if isinstance(v, float) else v) for k_, v in entry.items() if k_ != "hist"}), flush=True)


if __name__ == "__main__":
    main()
