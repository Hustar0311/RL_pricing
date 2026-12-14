#!/usr/bin/env python
"""Round 10 task 4.5: does the decision order change the NYC-30 (nyc30_sb) static references?  Three policies (legacy-optimal constant, legacy-optimal (b), one off-optimum constant)
evaluated on the 10 NYC test days (seeds 201-210) under legacy (kappa 0.4441, as searched) and before_dispatch (same kappa; the NYC V0 fleet moves < 0.2%, so target A = B)."""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import signal_lib as L, static_reference as SR, t3_nyc_static as N  # noqa

SEEDS = tuple(range(201, 211))


def job(a):
    price, share, periods, seed, timing = a
    kw = N.build_kw("sb30"); kw.pop("driver_decision_timing", None)
    if timing != "legacy":
        kw["driver_decision_timing"] = timing
    SR._init(str(N.CFG["sb30"]["folder"]), kw); SR.MINUTES = 2880
    return SR.evaluate(price if periods > 1 else float(price[0]), share if periods > 1 else float(share[0]), (seed,), periods)[1][0]["profit"]


def main():
    d = json.loads((N.OUT / "nyc_sb30.json").read_text())
    pts = {"const": (d["evaluations"]["const"]["price"], d["evaluations"]["const"]["share"], 1), "b": (d["evaluations"]["b"]["price"], d["evaluations"]["b"]["share"], 4), "off": ([1.4], [0.3], 1)}
    out = {}
    with Pool(2) as pool:
        for k, (p, s, per) in pts.items():
            out[k] = {t: pool.map(job, [(p, s, per, sd, t) for sd in SEEDS]) for t in ("legacy", "before_dispatch")}
            lg, bd = np.array(out[k]["legacy"]), np.array(out[k]["before_dispatch"])
            print(k, "legacy %.0f bd %.0f diff %+.2f%% (paired ci %.2f%%)" % (lg.mean(), bd.mean(), 100 * (bd / lg - 1).mean(), 100 * 1.96 * (bd / lg).std(ddof=1) / np.sqrt(len(lg))), flush=True)
    gain = lambda t: np.array(out["b"][t]) / np.array(out["const"][t]) - 1
    print("b vs const gain legacy %.2f%% bd %.2f%%" % (100 * gain("legacy").mean(), 100 * gain("before_dispatch").mean()), flush=True)
    (L.WORK / "artifacts" / "v2_runs" / "r10" / "nyc30_sb_spot.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
