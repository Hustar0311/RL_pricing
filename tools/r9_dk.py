#!/usr/bin/env python
"""Round 9 task 6: inertia check.  S1 x M2 under before_dispatch, kappa_delta in {0, 1, 2, 3.7, 5}: re-calibrate kappa_mean (V0 online fleet at p=1, s=0.75),
then constant (p*, s*) and the 4-period (b) via tools/t3_static.py.  Output artifacts/v2_runs/r9_gate/dk/"""
import json, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import signal_lib as L, r9_gate as G
from signal_calibrate import secant

OUT = G.OUT / "dk"
DKS = [0.0, 1.0, 2.0, 3.7, 5.0]


def _run(a):
    kw, seed = a
    return L.run_one("S1", kw, 0.75, seed)["mean_active"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    target = L.load_params()["S1"]["target_active"]
    res = {}
    with ProcessPoolExecutor(8) as ex:
        for dk in DKS:
            def f(k):
                kw = G.kw_for("S1", "before_dispatch", k); kw["driver_kappa_delta"] = dk
                return float(np.mean(list(ex.map(_run, [(kw, s) for s in G.seeds_of("S1")]))))
            k0 = G.kw_for("S1", "before_dispatch")["driver_kappa_mean"]
            k, act, hist = secant(f, k0, k0 + 0.5, target, -40, 40, maxit=14)
            res[str(dk)] = dict(kdelta=dk, kmean=k, active=act, target=target)
            (OUT / "cal.json").write_text(json.dumps(res, indent=1)); print(res[str(dk)], flush=True)
    for dk in DKS:
        subprocess.run([sys.executable, str(Path(__file__).parent / "t3_static.py"), "--setting", "S1", "--market", "M2", "--workers", "14", "--preset_file", "driver_model_v2e_w025_bd.json",
                        "--kdelta", str(dk), "--kmean", str(res[str(dk)]["kmean"]), "--tag", "_dk" + str(dk), "--out", str(OUT)], check=True)


if __name__ == "__main__":
    main()
