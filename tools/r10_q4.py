#!/usr/bin/env python
"""Round 10 follow-up (user decisions 2026-12-14): more exit-friction cells, 3 (b) search seeds each, kappa_mean re-calibrated to target B per cell.
  S1 x M2, dk 3.7: q = 0.9, 0.999;  S1 x M2, dk 0: q = 0, 0.25, 0.5, 0.75 (kappa from q/cal.json);  S1 x M0: q = 0, 0.5.   Output artifacts/v2_runs/r10/q3/ (+ q3/cal.json for the new calibrations)
  python tools/r10_q4.py [--workers 14]"""
import json, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import signal_lib as L, r10_cal as C, r10_static as S
from signal_calibrate import secant

OUT = C.OUT / "q3"


def _act(a):
    kw, seed = a
    return L.run_one("S1", kw, 0.75, seed)["mean_active"]


def main():
    workers = sys.argv[1] if len(sys.argv) > 1 else "14"
    OUT.mkdir(parents=True, exist_ok=True)
    target = json.loads((C.OUT / "target_B.json").read_text())["S1"]["target_B"]
    kB = json.loads((C.OUT / "kappa_B.json").read_text())["S1"]["kmean_B"]
    old = json.loads((C.OUT / "q" / "cal.json").read_text())
    f_ = OUT / "cal.json"; cal = json.loads(f_.read_text()) if f_.exists() else {}
    cells = [("M2", 0.999, 3.7), ("M2", 0.9, 3.7)] + [("M2", q, 0.0) for q in (0.0, 0.25, 0.5, 0.75)] + [("M0", 0.0, None), ("M0", 0.5, None)]
    with ProcessPoolExecutor(int(workers)) as ex:
        for market, q, dk in cells:
            tag = "_{}_q{}{}".format(market, q, "" if dk is None else "_dk{}".format(dk)); name = "S1" + tag
            if (OUT / (name + ".json")).exists():
                continue
            k = None
            if market == "M2":
                if name in old:
                    k = old[name]["kmean"]       # same calibration as the single-seed sweep
                else:
                    if name not in cal:
                        f = lambda x: float(np.mean(list(ex.map(_act, [(S.kw_of("S1", "M2", x, dk, q), s) for s in (1, 2, 3, 4, 5, 6)]))))
                        k_, act, hist = secant(f, kB, kB + 0.3, target, -40, 40, maxit=14)
                        cal[name] = dict(q=q, kdelta=dk, kmean=k_, active=act, target=target); f_.write_text(json.dumps(cal, indent=1)); print(name, cal[name], flush=True)
                    k = cal[name]["kmean"]
            cmd = [sys.executable, str(Path(__file__).parent / "r10_static.py"), "--setting", "S1", "--market", market, "--q", str(q), "--out", str(OUT), "--tag", tag, "--workers", workers]
            if market == "M2":
                cmd += ["--kmean", str(k), "--kdelta", str(dk)]
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
