#!/usr/bin/env python
"""Round 35: profit of one fixed day of the 144-zone market, printed on the workstation and at the start of the job."""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import r29  # noqa: E402
import r34  # noqa: E402

with tempfile.TemporaryDirectory() as scratch:
    r29.load_market(scratch, str(ROOT.parent / "scenarios" / "r32_g144"))
    profit = r34.day_profit(dict(seed=5201, b="rational", sides=2, kind="single", it=50, spec=dict(theta=[[1.3] * 4, [0.3] * 4])))
    print("check day profit {:.6f}".format(profit), flush=True)
