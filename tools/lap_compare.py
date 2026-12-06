#!/usr/bin/env python
"""Compare center.solve_dense (B0, scipy big-M) with lapsolver.solve_dense.

Needs lapsolver, which is NOT part of the main environment; run it with a temporary venv (see docs).
  python tools/lap_compare.py [--nyc-minutes 400]
"""
import argparse
import json
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from center import solve_dense as b0  # noqa: E402
from lapsolver import solve_dense as lap  # noqa: E402


def stats(costs, solver):
    r, c = solver(costs)
    r, c = np.asarray(r), np.asarray(c)
    return len(r), float(costs[r, c].sum()) if len(r) else 0.0


def compare(costs):
    n0, c0 = stats(costs, b0)
    n1, c1 = stats(costs, lap)
    return n0, c0, n1, c1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nyc-minutes", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT.parent / "artifacts" / "v2_runs" / "lap_compare.json"))
    a = ap.parse_args()
    rng = np.random.RandomState(0)
    rows, same_card, same_cost, lap_smaller_card = 0, 0, 0, 0
    detail = []
    for k in range(200):
        n, m = rng.randint(2, 30), rng.randint(2, 40)
        costs = rng.randint(1, 16, size=(n, m)).astype(float)
        costs[rng.rand(n, m) < rng.choice([0.1, 0.4, 0.7, 0.9])] = np.nan
        if k % 17 == 0:
            costs[rng.randint(n)] = np.nan
        n0, c0, n1, c1 = compare(costs)
        rows += 1
        same_card += n0 == n1
        same_cost += n0 == n1 and abs(c0 - c1) < 1e-9
        lap_smaller_card += n1 < n0
        if n0 != n1 or abs(c0 - c1) > 1e-9:
            detail.append(dict(case=k, shape=[n, m], b0=[n0, c0], lapsolver=[n1, c1]))
    res = dict(random_matrices=rows, same_cardinality=int(same_card), same_cardinality_and_cost=int(same_cost),
               lapsolver_smaller_cardinality=int(lap_smaller_card), mismatches=detail[:10])
    if a.nyc_minutes:
        import center
        sys.path.insert(0, str(ROOT / "tools"))
        import theta_check
        captured = []
        orig = center.solve_dense

        def spy(costs):
            captured.append(np.array(costs))
            return orig(costs)
        center.solve_dense = spy
        theta_check.run(0.63, 1, 1.0, "logit", a.nyc_minutes, 600, 30, 30, 1.0, 0.00848, quiet=True)
        center.solve_dense = orig
        big = sorted(captured, key=lambda m: -m.size)[:20]
        ok = [compare(m)[0:2] == compare(m)[2:4] or (compare(m)[0] == compare(m)[2] and abs(compare(m)[1] - compare(m)[3]) < 1e-9)
              for m in big]
        res["nyc"] = dict(minutes=a.nyc_minutes, matrices_captured=len(captured),
                          largest_shape=list(big[0].shape) if big else None, compared=len(big), identical=int(sum(ok)),
                          nan_fraction_largest=float(np.isnan(big[0]).mean()) if big else None)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
