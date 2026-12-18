#!/usr/bin/env python
"""Round 17: warm-start files for the RESOURCE gate only (never for results).  The protocol-v2 NYC start files (r10/proto2_nyc) do not exist until the static jobs finish, so the gate of
the GPU job gpu_t17_gate uses a constant (p, s) of the legacy NYC static search for the price and s = 0.3 for the share (P0 start: s = 0.75).
  python tools/r17_gate_start.py   ->  ../artifacts/v2_runs/r17/gate_start/{sb_M2,sb30_M2}_start_{P0,P1}.json"""
import json
from pathlib import Path
W = Path(__file__).resolve().parents[2]
OUT = W / "artifacts/v2_runs/r17/gate_start"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for cell, f in (("sb_M2", "nyc_sb.json"), ("sb30_M2", "nyc_sb30.json")):
        p = float(json.loads((W / "artifacts/v2_runs/t3_static" / f).read_text())["evaluations"]["const"]["price"][0])
        (OUT / (cell + "_start_P0.json")).write_text(json.dumps(dict(p_star=p, s_star=0.75)))
        (OUT / (cell + "_start_P1.json")).write_text(json.dumps(dict(p_star=p, s_star=0.3)))
    print("wrote", sorted(x.name for x in OUT.iterdir()))


if __name__ == "__main__":
    main()
