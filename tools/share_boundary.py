#!/usr/bin/env python
"""Round 7: share trajectories and residual-boundary stickiness of the stabilised T2 runs (reads action_stats.jsonl written by --log_action_stats).
  python tools/share_boundary.py --setting S1 --w 0.25 [--tol 0.01]
For every stabilised run (policy P1S, P1.5S, P2KS, P2S, seeds found): last-10-epoch mean executed share per zone vs the warm-start centre s*;
zones whose epoch-mean share sits within `tol` of s* +- 0.2 (or of the hard share limits) count as 'on the boundary'.  Limitation: the log stores
epoch means of the executed share, so a zone that touches the bound only part of the time is not counted.  Flags runs with more than 1/3 of zones on it."""
import argparse, glob, json, re
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CLIP = 0.2
S_MIN, S_MAX = 0.05, 1.2


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--setting", default="S1"); ap.add_argument("--w", type=float, default=0.25); ap.add_argument("--tol", type=float, default=0.01)
    a = ap.parse_args()
    t1dir = ROOT / ("artifacts/v2_runs/r7_gradient/t1_w0p25" if (a.w == 0.25 and a.setting != "S0") else "artifacts/v2_runs/t1_r6")
    sstar = json.loads((t1dir / "{}.json".format(a.setting)).read_text())["s_star"]
    folder = ROOT / "RL_pricing_modified" / "results" / "*scenarios_supply_binding" if a.setting != "S0" else ROOT / "RL_pricing_modified" / "results" / "grid_small_dynamic_4_4"
    rows = []
    for f in glob.glob(str(folder / "results" / "*" / "*" / "action_stats.jsonl")) + (glob.glob(str(ROOT / "RL_pricing_modified" / "results" / ".*scenarios_supply_binding" / "results" / "*" / "*" / "action_stats.jsonl")) if a.setting != "S0" else []):
        run = f.split("/results/")[-1].split("/")[0]
        m = re.search(r"_t2([A-Za-z0-9]*?)W25(s\d)?_BR_.*share(P[\dp]+)_", run) if a.w == 0.25 else None
        if a.w == 0.25 and not m:
            continue
        recs = [json.loads(l) for l in open(f) if l.strip()]
        sh = np.array([r["share_by_zone"] for r in recs]); late = sh[-10:].mean(0)
        lo, hi = max(sstar - CLIP, S_MIN), min(sstar + CLIP, S_MAX)
        sticky = (np.abs(late - (sstar + CLIP)) <= a.tol) | (np.abs(late - (sstar - CLIP)) <= a.tol) | (late >= S_MAX - a.tol) | (late <= S_MIN + a.tol)
        rows.append((m.group(1) + (m.group(2) or ""), m.group(3), len(recs), float(late.mean()), float(late.min()), float(late.max()), int(sticky.sum()), len(late)))
    print("s* (centre) = {}; clip +-{}".format(sstar, CLIP))
    for r in sorted(rows):
        print("{:8s} {:5s} epochs {:3d}  late share mean {:.3f} [{:.3f}, {:.3f}]  on boundary {}/{}{}".format(*r, "   <-- more than 1/3" if r[6] > r[7] / 3 else ""))


if __name__ == "__main__":
    main()
