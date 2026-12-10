#!/usr/bin/env python
"""Round 7: static profit difference between (p, 0.457) and (p, 0.30) on S1 at w = 0.25 (20 CRN test days), for the P1S kappa-drift diagnosis."""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import collapse_at_sstar as C  # noqa
import static_reference as SR  # noqa
import signal_lib as L  # noqa

SHARES = [0.30, 0.457]
PRICES = [1.0, 1.2, 1.45, 1.7]


def main():
    jobs = [("S1", 0.25, p, s, sd) for p in PRICES for s in SHARES for sd in SR.EVAL_SEEDS]
    with ProcessPoolExecutor(4) as ex:
        out = list(ex.map(C.day, jobs))
    res = {}
    for (st, w, p, s, sd), (act, prof) in zip(jobs, out):
        res.setdefault("%s|%s" % (p, s), []).append((act, prof))
    table = {}
    for p in PRICES:
        a = np.array([x[1] for x in res["%s|0.3" % p]]); b = np.array([x[1] for x in res["%s|0.457" % p]])
        d = b - a
        table[p] = dict(profit_s030=float(a.mean()), profit_s0457=float(b.mean()), diff=float(d.mean()), diff_pct=float(d.mean() / a.mean() * 100),
                        ci=float(1.96 * d.std(ddof=1) / len(d) ** 0.5), active_s030=float(np.mean([x[0] for x in res["%s|0.3" % p]])),
                        active_s0457=float(np.mean([x[0] for x in res["%s|0.457" % p]])))
        print(p, table[p], flush=True)
    Path(L.WORK / "artifacts/v2_runs/t2/p1s_surface.json").write_text(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
