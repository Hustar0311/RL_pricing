#!/usr/bin/env python
"""Round 6 task 2: elasticity rule check.  Standard-measurement eps_Q (served-order elasticity to the share, arc 0.6 -> 0.9, p = 1)
for each setting under the final model, and eps_Q / (1 + eps_Q) next to the T1 optimum s*.   Direction only, no numeric match required.
  python tools/elasticity_rule.py --settings S0 S1 S2 S3 [NYC242_M2] --workers 6
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import signal_lib as L  # noqa: E402
import t1_static as T  # noqa: E402
import t1_nyc as TN  # noqa: E402

F = L.WORK / "artifacts" / "nyc_driver_params" / "driver_model_v2e_draft.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", nargs="+", default=["S0", "S1", "S2", "S3"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=str(L.WORK / "artifacts" / "v2_runs" / "t1_r6" / "elasticity_rule.json"))
    a = ap.parse_args()
    res = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for st in a.settings:
            kw = TN.kw_for(st)[0] if st.startswith("NYC") else T.preset_kw(st, "sd_v2e", str(F))[0]
            m = L.standard_measure(st, kw, ex)
            eq, h = m["served_elasticity_to_share"]
            res[st] = dict(eps_Q=eq, eps_Q_ci=h, rule_s=eq / (1 + eq), online_elasticity=m["online_elasticity_to_pay"], served_over_entered=m["served_over_entered"])
            print(st, json.dumps(res[st]), flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
