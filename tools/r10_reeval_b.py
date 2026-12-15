#!/usr/bin/env python
"""Add per-day test metrics of all three (b) candidates to protocol-v2 cell files that were written before they were stored (b_search[i]["days"]).  python tools/r10_reeval_b.py DIR [--workers 14]"""
import argparse, json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import signal_lib as L, static_reference as SR, r10_static as R  # noqa
ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--workers", type=int, default=14); a = ap.parse_args()
for f in sorted(Path(a.dir).glob("*.json")):
    if any(x in f.name for x in ("_start_", "_constgrid", "_cs.json")):
        continue
    d = json.loads(f.read_text())
    if d.get("protocol") != "v2" or all("days" in c for c in d["b_search"]):
        continue
    folder = str(L.SETTINGS[d["cell"].split("_")[0]]["folder"])
    with Pool(a.workers, initializer=SR._init, initargs=(folder, d["config"])) as pool:
        for c in d["b_search"]:
            r = pool.map(R.day, [(np.array(c["price"]), np.array(c["share"]), 4, s) for s in SR.EVAL_SEEDS], chunksize=1)
            assert abs(np.mean([x["profit"] for x in r]) - c["test_profit"]) < 1e-6, (f.name, c["seed"])
            c["days"] = {k: [x[k] for x in r] for k in r[0]}
    f.write_text(json.dumps(d, indent=1)); print("re-evaluated", f.name, flush=True)
