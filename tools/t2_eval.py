#!/usr/bin/env python
"""Round 6 task 5: judge the T2 runs.  For every finished run under results/ the validation log (3 CRN validation days, seeds 301-303,
every 5 epochs) is compared with the static optima evaluated on the *same* validation days (same seeds, same simulator configuration):
  P0 -> best constant price at s = 0.75;  P1 -> (p*, s*);  P2 -> (p*, s*) and the 4-period static optimum.
Gap = (static - RL) / static for the validation-selected checkpoint and for the last validation.  Criterion of the plan: gap <= 5 %.
  python tools/t2_eval.py --setting S1 [--workers 3]  -> artifacts/v2_runs/t2/eval_<setting>.json (+ prints a table)
"""
import argparse
import csv
import glob
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import signal_lib as L  # noqa: E402
import static_reference as SR  # noqa: E402
import t1_static as T1  # noqa: E402

OUT = L.WORK / "artifacts" / "v2_runs" / "t2"
PRESET = L.WORK / "artifacts" / "nyc_driver_params" / "driver_model_v2e_draft.json"
RES = {"S0": "grid_small_dynamic_4_4", "S1": "_home_hustar_Documents_Projects_RL_Pricing_scenarios_supply_binding"}


def _val(args):
    price, share, periods = args
    return SR.evaluate(np.asarray(price), np.asarray(share), SR.VALIDATION_SEEDS, periods)[0]


def run_dirs(setting, policy, tag):
    pat = str(L.ROOT / "results" / (".._scenarios_supply_binding" if setting == "S1" else "grid_small_dynamic_4_4") / "results" / "*_t2_BR_*share{}_*SDmentered*".format(policy))
    out = []
    for d in sorted(glob.glob(pat)):
        if d.endswith("OLDnoZeroInit"):
            continue
        for sub in glob.glob(d + "/*/"):
            if Path(sub, "validation_log.json").exists():
                out.append(Path(sub))
    return out


def curve(path):
    rows = list(csv.DictReader(open(path))) if Path(path).exists() else []
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True, choices=["S0", "S1"])
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    t1 = json.loads((L.WORK / "artifacts" / "v2_runs" / "t1_r6" / "{}.json".format(a.setting)).read_text())
    kw, _, _ = T1.preset_kw(a.setting, "sd_v2e", str(PRESET))
    folder = str(L.SETTINGS[a.setting]["folder"])
    jobs = {"P0 static (best p, s=0.75)": (t1["const_p_s075"]["p_star"], 0.75, 1),
            "P1 static (p*, s*)": (t1["p_star"], t1["s_star"], 1)}
    if "four_period" in t1:
        jobs["P2 static (4-period)"] = (t1["four_period"]["price"], t1["four_period"]["share"], 4)
    SR._init(folder, kw)
    with Pool(a.workers, initializer=SR._init, initargs=(folder, kw)) as pool:
        vals = dict(zip(jobs, pool.map(_val, list(jobs.values()))))
    ref = {"P0": vals["P0 static (best p, s=0.75)"], "P1": vals["P1 static (p*, s*)"], "P2": vals.get("P2 static (4-period)")}
    result = dict(setting=a.setting, static_validation=vals, runs=[])
    for pol in ("P0", "P1", "P2"):
        for d in run_dirs(a.setting, pol, ""):
            v = json.loads((d / "validation_log.json").read_text())
            hist = v["history"]
            best = max(hist, key=lambda r: r["validation_profit"])
            last = hist[-1]
            meta = json.loads((d / "metadata.json").read_text()) if (d / "metadata.json").exists() else {}
            warm = "res" in str(d.parent.name)
            tr = [float(r["reward"]) for r in curve(d / "train_log_100.csv")] if (d / "train_log_100.csv").exists() else []
            result["runs"].append(dict(policy=pol, dir=str(d.parent.name)[-80:], warm=warm,
                                       best_epoch=best["epoch"], best_val=best["validation_profit"], last_epoch=last["epoch"], last_val=last["validation_profit"],
                                       first_val=hist[0]["validation_profit"], static_ref=ref[pol],
                                       gap_best=(ref[pol] - best["validation_profit"]) / ref[pol] if ref[pol] else None,
                                       gap_last=(ref[pol] - last["validation_profit"]) / ref[pol] if ref[pol] else None,
                                       gap_vs_p1_static=(ref["P1"] - best["validation_profit"]) / ref["P1"],
                                       validation=[(r["epoch"], round(r["validation_profit"], 1)) for r in hist],
                                       train_reward=[round(float(r["reward"]), 1) for r in curve(d / "train_log_100.csv")][-100:] if tr else None))
    (OUT / "eval_{}.json".format(a.setting)).write_text(json.dumps(result, indent=1))
    print("static on validation days:", {k: round(x, 1) for k, x in vals.items()})
    for r in result["runs"]:
        print("{} best ep {:>3} val {:9.1f} | last {:9.1f} | first {:9.1f} | static {:9.1f} | gap best {:+.2%} last {:+.2%}".format(
            r["policy"], r["best_epoch"], r["best_val"], r["last_val"], r["first_val"], r["static_ref"], r["gap_best"], r["gap_last"]))


if __name__ == "__main__":
    main()
