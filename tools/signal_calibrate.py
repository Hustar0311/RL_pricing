#!/usr/bin/env python
"""Per-setting calibration of the online-earnings signal (round 3).

  c       : V0 threshold rule with signal=online, p=1, s=0.75 reaches the mean online-vehicle count of the
            current V0 (signal=available) in the same setting (+-1%).
  kappa   : state-dependent logit (kappa_delta = 3.7) with signal=online reaches the same V0 count (+-1%).
Results are merged into artifacts/v2_runs/signal_diag/signal_params.json:
  {setting: {"target_active", "c", "kmean_online", "kmean_available_check"}}
  python tools/signal_calibrate.py --settings S0 S1 --workers 12
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import signal_lib as L  # noqa: E402


def _job(a):
    setting, kw, share, seed = a
    r = L.run_one(setting, kw, share, seed)
    return dict(active=r["mean_active"], omega=r["omega"])


def measure(ex, setting, kw, share=0.75):
    seeds = L.SETTINGS[setting]["seeds"]
    rows = list(ex.map(_job, [(setting, kw, share, s) for s in seeds]))
    return float(np.mean([r["active"] for r in rows])), float(np.mean([r["omega"] for r in rows]))


def secant(f, x0, x1, target, lo, hi, tol=0.01, maxit=9, log=False):
    """Solve f(x) = target for monotone f; returns (x, f(x), history)."""
    hist = []
    xs = [x0, x1]
    for x in xs:
        hist.append((x, f(x)))
    for _ in range(maxit):
        (xa, fa), (xb, fb) = hist[-2], hist[-1]
        if abs(fb / target - 1) < tol:
            break
        if abs(fb - fa) < 1e-9:
            xn = xb + (0.3 if fb < target else -0.3)
        else:
            xn = xb + (target - fb) * (xb - xa) / (fb - fa)
        xn = float(np.clip(xn, lo, hi))
        hist.append((xn, f(xn)))
    best = min(hist, key=lambda h: abs(h[1] / target - 1))
    return best[0], best[1], hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--timing", choices=["legacy", "before_dispatch"], default="legacy", help="round 11: calibrate c under this driver decision order (the V0 threshold rule, target = its own 'available' count)")
    ap.add_argument("--c_only", action="store_true", help="skip the kappa calibration (kappa stays at its target-B value)")
    ap.add_argument("--out", help="write the parameters here instead of signal_params.json")
    a = ap.parse_args()
    if a.out: L.PARAMS_JSON = Path(a.out)
    if a.timing != "legacy":
        _bk = L.build_kw
        L.build_kw = lambda *x, **k: dict(_bk(*x, **k), driver_decision_timing=a.timing)
    L.OUT_DIAG.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as ex:
        for setting in a.settings:
            target, omega_av = measure(ex, setting, L.build_kw(setting, "v0", "available"))
            # c: log-scale secant; first guess from the ratio of the signals at c = 1
            act1, om1 = measure(ex, setting, L.build_kw(setting, "v0", "online", 1.0))
            c0 = max(om1 / omega_av, 1e-3)

            def f_c(logc):
                return measure(ex, setting, L.build_kw(setting, "v0", "online", float(np.exp(logc))))[0]
            # active decreases with c: start at the guess and a 30% step
            lc, act, hist_c = secant(f_c, float(np.log(c0)), float(np.log(c0 * 1.3)), target, -8, 8, maxit=9)
            c = float(np.exp(lc))

            if a.c_only:
                entry = dict(target_active=target, omega_available_v0=omega_av, c=c, v0_online_active=act, timing=a.timing, hist_c=[[float(np.exp(x)), y] for x, y in hist_c])
                params = L.load_params(); params[setting] = entry; L.PARAMS_JSON.write_text(json.dumps(params, indent=1))
                print(setting, "c", round(c, 5), "target", round(target, 3), "active", round(act, 3), flush=True); continue

            def f_k(k):
                return measure(ex, setting, L.build_kw(setting, "sd", "online", c, kmean=k))[0]
            k_on, act_k, hist_k = secant(f_k, 0.0, 0.5, target, -12, 12, maxit=9)
            entry = dict(target_active=target, omega_available_v0=omega_av, c=c, v0_online_active=act,
                         kmean_online=k_on, sd_online_active=act_k, kdelta=L.KDELTA,
                         hist_c=[[float(np.exp(x)), y] for x, y in hist_c], hist_k=[[x, y] for x, y in hist_k])
            params = L.load_params()  # re-read: parallel processes calibrate other settings
            params[setting] = entry
            L.PARAMS_JSON.write_text(json.dumps(params, indent=1))
            print(setting, json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                       for k, v in entry.items() if not k.startswith("hist")}), flush=True)


if __name__ == "__main__":
    main()
