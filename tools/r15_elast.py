#!/usr/bin/env python
"""Round 15 task B (local diagnostic, minutes): elasticity of the mean online fleet with respect to the driver share s, at (p*, s*) and at (p*, 0.75), centre difference s +- 0.025,
20 CRN test days (the same days and kw as the static cells).  E = d ln(active) / d ln(s) = (A(s+h) - A(s-h)) / (2h) * s / A(s)   (A = mean online vehicles; also for driver hourly income).
p*, s* = the selected constant solution of the cell (<cell>_start_P1.json in proto2).  Explains why theta_d (or the income distribution) does or does not move s*: target-B calibration fixes
the fleet at s = 0.75; the elasticity near s* is a separate quantity.
  python tools/r15_elast.py --cells S1_M2 S1t05_M2 S1t03_M2 S1t01_M2 [S1m525_M2 S1c05_M2 S1c025_M2] --workers 14 --out artifacts/v2_runs/r11/r15_elast.json"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import signal_lib as L, r10_static as R, static_reference as SR  # noqa
from multiprocessing import Pool

PROTO = L.WORK / "artifacts/v2_runs/r10/proto2"; H = 0.025


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cells", nargs="+", required=True); ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--out", default=str(L.WORK / "artifacts/v2_runs/r11/r15_elast.json")); ap.add_argument("--dir", default=str(PROTO)); a = ap.parse_args()
    out = Path(a.out); res = json.loads(out.read_text()) if out.exists() else {}
    for cell in a.cells:
        st, mk = cell.rsplit("_", 1); c = json.loads((Path(a.dir) / (cell + "_start_P1.json")).read_text()); p, s0 = float(np.ravel(c["p_star"])[0]), float(np.ravel(c["s_star"])[0])
        kw = R.kw_of(st, mk); folder = str(L.SETTINGS[st]["folder"]); n = len(SR.EVAL_SEEDS); row = dict(setting=st, p_star=p, s_star=s0, kappa=kw.get("driver_kappa_mean"), theta_d=kw.get("beta_driver"))
        pts = [(s0 - H), (s0 + H), (s0), 0.75 - H, 0.75 + H, 0.75]
        with Pool(a.workers, initializer=SR._init, initargs=(folder, kw)) as pool:
            r = pool.map(R.day, [(p, float(x), 1, d) for x in pts for d in SR.EVAL_SEEDS])
        g = {x: {k: np.array([r[i * n + j][k] for j in range(n)]) for k in ("mean_active", "driver_hourly", "profit")} for i, x in enumerate(pts)}
        for label, s in (("at_s_star", s0), ("at_0.75", 0.75)):
            lo, hi, mid = g[s - H], g[s + H], g[s]
            e = lambda k: float((hi[k] - lo[k]).mean() / (2 * H) * s / mid[k].mean())
            d = (hi["mean_active"] - lo["mean_active"]) / (2 * H) * s / mid["mean_active"]
            row[label] = dict(s=s, active=float(mid["mean_active"].mean()), elasticity_active=e("mean_active"), ci95=float(1.96 * d.std(ddof=1) / np.sqrt(n)), elasticity_hourly=e("driver_hourly"), profit=float(mid["profit"].mean()))
        res[cell] = row; out.write_text(json.dumps(res, indent=1))
        print(cell, "theta_d", row["theta_d"], "kappa", row["kappa"], "| s*=%.3f E=%.3f±%.3f active %.2f | s=0.75 E=%.3f±%.3f active %.2f" % (s0, row["at_s_star"]["elasticity_active"], row["at_s_star"]["ci95"], row["at_s_star"]["active"], row["at_0.75"]["elasticity_active"], row["at_0.75"]["ci95"], row["at_0.75"]["active"]), flush=True)


if __name__ == "__main__":
    main()
