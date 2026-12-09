#!/usr/bin/env python
"""Round 7: random-collapse check at the T1 optimum on the 20 CRN test days. Collapse = a test day's mean online fleet < 25% of the median over the days.
  python tools/collapse_at_sstar.py --t1dir <dir with S1.json ...> --settings S1 S2 S3 --out file.json"""
import argparse, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import signal_lib as L  # noqa
import static_reference as SR  # noqa
import t1_static as T1  # noqa
PRESET = str(L.WORK / "artifacts" / "nyc_driver_params" / "driver_model_v2e_draft.json")


def day(a):
    setting, w, p, s, seed = a
    kw = T1.preset_kw(setting, "sd_v2e", PRESET)[0]
    if w != 1.0:
        uw = json.loads((L.WORK / "artifacts" / "v2_runs" / "r7_gradient" / "uw_params.json").read_text())["{}|{}".format(w, setting)]
        kw["driver_signal_unmet_weight"] = w; kw["driver_kappa_mean"] = uw["kmean"]
    SR._init(str(L.SETTINGS[setting]["folder"]), kw)
    _, summ = SR.evaluate(p, s, [seed])
    return summ[0]["mean_active"], summ[0].get("profit")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t1dir", required=True); ap.add_argument("--w", type=float, default=1.0)
    ap.add_argument("--settings", nargs="+", default=["S1", "S2", "S3"]); ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    res = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for st in a.settings:
            t1 = json.loads((Path(a.t1dir) / (st + ".json")).read_text())
            seeds = SR.EVAL_SEEDS
            rows = list(ex.map(day, [(st, a.w, t1["p_star"], t1["s_star"], sd) for sd in seeds]))
            act = np.array([r[0] for r in rows]); med = float(np.median(act))
            res[st] = dict(p_star=t1["p_star"], s_star=t1["s_star"], n_days=len(act), median_active=med, collapsed_days=int((act < 0.25 * med).sum()),
                           min_active=float(act.min()), q=[float(x) for x in np.percentile(act, [5, 25, 50, 75, 95])])
            print(st, res[st], flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
