#!/usr/bin/env python
"""Does the constant-solution search noise explain the (b) gain jump between q = 0.999 and q = 1 (same kappa, same preset)?  Evaluates a grid of constant (p, s) on the 20 test days AND the 2 search days in both cells."""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import signal_lib as L, static_reference as SR, r10_static as R  # noqa
W = Path(__file__).resolve().parents[2] / "artifacts/v2_runs/r10"
out = {}
for name in ("q1.0", "q0.999"):
    d = json.loads((W / "q3" / ("S1_M2_M2_%s_dk3.7.json" % name)).read_text()); kw = d["config"]; folder = str(L.SETTINGS["S1"]["folder"])
    SR._init(folder, kw)
    with Pool(14, initializer=SR._init, initargs=(folder, kw)) as pool:
        rows = []
        for p in (1.275, 1.35, 1.425, 1.5):
            for s in (0.25, 0.30, 0.35):
                t = R.describe(pool, p, s, 1)["days"]["profit"]
                sr = SR.evaluate(np.atleast_1d(p), np.atleast_1d(s), SR.SEARCH_SEEDS, 1)[0]
                rows.append((p, s, float(np.mean(t)), float(sr)))
        out[name] = rows
        print(name, "selected const", d["const"]["price"], d["const"]["share"], "test", round(float(np.mean(d["const"]["days"]["profit"]))), flush=True)
        for r in rows:
            print("  p %.3f s %.2f  test %.0f  search %.0f" % r, flush=True)
(W / "constcheck.json").write_text(json.dumps(out))
