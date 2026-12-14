#!/usr/bin/env python
"""Round 10 follow-up (user decision 2026-12-14): S1 x M2 exit-friction cells re-searched with 3 (b) search seeds (best search-day profit kept, range reported).
Cells: q in {0, 0.25, 0.5, 0.75, 1} with kappa_delta 3.7, and q = 1 with kappa_delta 0.  kappa_mean from artifacts/v2_runs/r10/q/cal.json (q = 1, 3.7: target-B preset).  Output artifacts/v2_runs/r10/q3/"""
import json, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import r10_cal as C

OUT = C.OUT / "q3"


def main():
    cal = json.loads((C.OUT / "q" / "cal.json").read_text())
    cells = [(q, 3.7) for q in (0.0, 0.25, 0.5, 0.75, 1.0)] + [(1.0, 0.0)]
    for q, dk in cells:
        tag = "_M2_q{}_dk{}".format(q, dk)
        if (OUT / ("S1" + tag + ".json")).exists():
            continue
        cmd = [sys.executable, str(Path(__file__).parent / "r10_static.py"), "--setting", "S1", "--market", "M2", "--q", str(q), "--kdelta", str(dk), "--out", str(OUT), "--tag", tag, "--workers", sys.argv[1] if len(sys.argv) > 1 else "14"]
        k = cal.get("S1_M2_q{}_dk{}".format(q, dk))
        if k:
            cmd += ["--kmean", str(k["kmean"])]
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
