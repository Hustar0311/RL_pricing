#!/usr/bin/env python
"""Round 7: write configs/driver_model_v2e_w025.json = the sd_v2e draft with unmatched weight w = 0.25.
kappa_mean of S1-S3 from r7_gradient/uw_params.json (re-calibrated to the V0 online fleet at p = 1, s = 0.75); S0 unchanged (deviation -0.7% < 1%);
NYC scenarios: w = 1 values copied and marked 'not recalibrated for w = 0.25' until nyc_uw results are merged (rerun this tool with --nyc)."""
import argparse, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent
W = 0.25


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--nyc", action="store_true", help="merge NYC kappa_mean from artifacts/v2_runs/nyc_uw/cal.json")
    a = ap.parse_args()
    d = json.loads((ROOT / "configs" / "driver_model_v2e_draft.json").read_text())
    p = d["presets"]["sd_v2e"]
    uw = json.loads((WORK / "artifacts" / "v2_runs" / "r7_gradient" / "uw_params.json").read_text())
    p["signal_unmet_weight"] = W
    for s in ("S1", "S2", "S3"):
        p["scenarios"][s]["kappa_mean"] = round(uw["{}|{}".format(W, s)]["kmean"], 4)
    notes = []
    if a.nyc:
        cal = json.loads((WORK / "artifacts" / "v2_runs" / "nyc_uw" / "cal.json").read_text())
        for k in ("nyc30_sb", "nyc242_sb"):
            if "{}|{}".format(W, k) in cal:
                p["scenarios"][k]["kappa_mean"] = round(cal["{}|{}".format(W, k)]["kmean"], 4)
    else:
        notes.append("NYC scenarios keep their w = 1 values (not recalibrated for w = 0.25 yet)")
    d["presets"] = {"sd_v2e_w025": p}
    d["note"] = "w = 0.25 variant of sd_v2e (round 7). " + "; ".join(notes) + ". " + str(d.get("note", ""))
    (ROOT / "configs" / "driver_model_v2e_w025.json").write_text(json.dumps(d, indent=1))
    print({s: p["scenarios"][s]["kappa_mean"] for s in p["scenarios"]})


if __name__ == "__main__":
    main()
