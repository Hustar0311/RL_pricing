#!/usr/bin/env python
"""Round 10 task 2: exit-friction sweep, S1.  q = P(driver is asked to decide at drop-off) under before_dispatch; q = 0 equals the legacy order.
For every (market, q, kappa_delta): re-calibrate kappa_mean to target B (S1 M0 fleet under before_dispatch, q = 1), then r10_static (constant, (b), paired stats).
  python tools/r10_q.py [--workers 14]
Output artifacts/v2_runs/r10/q/  (cal.json + one json per cell)"""
import json, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import signal_lib as L, r10_cal as C, r10_static as S
from signal_calibrate import secant

OUT = C.OUT / "q"
M2 = [(q, dk) for dk in (3.7, 0.0) for q in (0.0, 0.25, 0.5, 0.75, 1.0)]
M0 = [0.0, 0.5, 1.0]


def _act(a):
    kw, seed = a
    return L.run_one("S1", kw, 0.75, seed)["mean_active"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    target = json.loads((C.OUT / "target_B.json").read_text())["S1"]["target_B"]
    kB = json.loads((C.OUT / "kappa_B.json").read_text())["S1"]["kmean_B"]
    f_ = OUT / "cal.json"; cal = json.loads(f_.read_text()) if f_.exists() else {}
    cells = [("M2", q, dk) for q, dk in M2 if not (q == 1.0 and dk == 3.7)] + [("M0", q, None) for q in M0 if q != 1.0]   # (M2, 1.0, 3.7) and (M0, 1.0) = task 1
    with ProcessPoolExecutor(14) as ex:
        for market, q, dk in cells:
            tag = "_{}_q{}{}".format(market, q, "" if dk is None else "_dk{}".format(dk))
            name = "S1" + tag
            if market == "M2" and name not in cal:
                f = lambda k: float(np.mean(list(ex.map(_act, [(S.kw_of("S1", "M2", k, dk, q), s) for s in (1, 2, 3, 4)]))))
                k, act, hist = secant(f, kB, kB + 0.3, target, -40, 40, maxit=14)
                cal[name] = dict(q=q, kdelta=dk, kmean=k, active=act, target=target); f_.write_text(json.dumps(cal, indent=1)); print(name, cal[name], flush=True)
            if (OUT / (name + ".json")).exists():
                continue
            cmd = [sys.executable, str(Path(__file__).parent / "r10_static.py"), "--setting", "S1", "--market", market, "--q", str(q), "--out", str(OUT), "--tag", tag, "--workers", "14"]
            if market == "M2":
                cmd += ["--kmean", str(cal[name]["kmean"]), "--kdelta", str(dk)]
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
