#!/usr/bin/env python
"""Run protocol v2 (tools/r10_proto.py) for every cell: S0, S1 x M0, M1, M2 (target-B kappa preset) and the exit-friction table cells (S1: M2 dk 3.7 and 0, M0; kappa from
artifacts/v2_runs/r10/q/cal.json and q3/cal.json).  Skips finished cells.  python tools/r10_proto_all.py [--workers 14] [--only S1_M2 ...]"""
import json, subprocess, sys
from pathlib import Path
import argparse
sys.path.insert(0, str(Path(__file__).resolve().parent))
import r10_cal as C

OUT = C.OUT / "proto2"


def cells():
    cal = {}
    for f in (C.OUT / "q" / "cal.json", C.OUT / "q3" / "cal.json"):
        if f.exists():
            cal.update(json.loads(f.read_text()))
    base = [("S1", "M2"), ("S1", "M0"), ("S1", "M1"), ("S0", "M0"), ("S0", "M1"), ("S0", "M2")]
    out = [dict(setting=s, market=m, tag="", q=1.0, kmean=None, kdelta=None) for s, m in base]
    for dk in (3.7, 0.0):
        for q in (0.0, 0.25, 0.5, 0.75, 0.9, 0.999, 1.0):
            if dk == 0.0 and q in (0.9, 0.999):
                continue
            if dk == 3.7 and q == 1.0:
                continue          # = base S1_M2
            k = cal["S1_M2_q{}_dk{}".format(q, dk)]["kmean"]
            out.append(dict(setting="S1", market="M2", tag="_q{}_dk{}".format(q, dk), q=q, kmean=k, kdelta=dk))
    for q in (0.0, 0.5):
        out.append(dict(setting="S1", market="M0", tag="_q{}".format(q), q=q, kmean=None, kdelta=None))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", default="14"); ap.add_argument("--only", nargs="*"); a = ap.parse_args()
    for c in cells():
        name = "{}_{}{}".format(c["setting"], c["market"], c["tag"])
        if (OUT / (name + ".json")).exists() or (a.only and name not in a.only):
            continue
        cmd = [sys.executable, str(Path(__file__).parent / "r10_proto.py"), "--setting", c["setting"], "--market", c["market"], "--q", str(c["q"]), "--out", str(OUT), "--tag", c["tag"], "--workers", a.workers]
        if c["kmean"] is not None:
            cmd += ["--kmean", str(c["kmean"])]
        if c["kdelta"] is not None:
            cmd += ["--kdelta", str(c["kdelta"])]
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
