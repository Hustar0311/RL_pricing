#!/usr/bin/env python
"""Round 9 task 3: collapse check of S2, S3 under before_dispatch + new kappa_mean.  s* from the constant (p*, s*) search of that configuration
(T1 grid, search days), then 100 seeds at p*, s* (and s* +-0.1); collapse = daily mean online < 25 % of the seed median (round-5 rule).  Also legacy+old kappa for comparison."""
import json, sys
from multiprocessing import Pool
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import signal_lib as L, static_reference as SR, r9_gate as G, evaluation as ev

OUT = G.OUT


def _run(a):
    st, kw, p, s, seed = a
    scenario = L.scenario_of(st); n = scenario[0].shape[0]
    rec, _, _ = ev.run_policy(scenario, ev.StaticPolicy(n, p, s), seed, kw, minutes=L.SETTINGS[st]["minutes"])
    return float(np.mean([r["active"] for r in rec]))


def main():
    new = json.loads(G.CAL.read_text()); rows = []; sstar = {}
    for st in ("S2", "S3"):
        kw = G.kw_for(st, "before_dispatch", new[st]["kmean_new"])
        folder = str(L.SETTINGS[st]["folder"])
        with Pool(14, initializer=SR._init, initargs=(folder, kw)) as pool:
            r = SR.const_ps(pool)
        sstar[st] = dict(p=r["p_star"], s=r["s_star"]); print(st, sstar[st], flush=True)
        with ProcessPoolExecutor(14) as ex:
            for cfg, kwc in (("bd_new", kw), ("legacy_old", G.kw_for(st, "legacy"))):
                for ds in (-0.1, 0.0, 0.1):
                    s = round(max(r["s_star"] + ds, 0.05), 3)
                    act = list(ex.map(_run, [(st, kwc, r["p_star"], s, sd) for sd in range(1, 101)], chunksize=4))
                    act = np.array(act); med = np.median(act)
                    rows.append(dict(setting=st, config=cfg, p=r["p_star"], s=s, ds=ds, median_active=med, collapse_freq=float((act < 0.25 * med).mean())))
                    print(rows[-1], flush=True)
    (OUT / "collapse_sstar.json").write_text(json.dumps(dict(sstar=sstar, rows=rows), indent=1))


if __name__ == "__main__":
    main()
