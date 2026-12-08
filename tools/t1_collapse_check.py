#!/usr/bin/env python
"""T1 check: do the 20 test days at the optimum contain collapsed days (daily mean online < 25% of the median)?
  python tools/t1_collapse_check.py S2 [--dir ../artifacts/v2_runs/t1_r6 --preset sd_v2e --preset_file FILE]"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import signal_lib as L  # noqa: E402
import static_reference as SR  # noqa: E402
import t1_static as T  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("setting")
ap.add_argument("--dir", default=str(T.OUT))
ap.add_argument("--preset", default="sd_v2")
ap.add_argument("--preset_file", default=None)
a = ap.parse_args()
path = Path(a.dir) / "{}.json".format(a.setting)
r = json.loads(path.read_text())
kw, _, _ = T.preset_kw(a.setting, a.preset, a.preset_file)
SR._init(str(L.SETTINGS[a.setting]["folder"]), kw)
out = {}
for label, p, s in (("optimum", r["p_star"], r["s_star"]), ("reference", 1.0, 0.75)):
    _, summ = SR.evaluate(p, s, SR.EVAL_SEEDS, 1)
    act = np.array([m["mean_active"] for m in summ])
    out[label] = dict(min_mean_active=float(act.min()), median_mean_active=float(np.median(act)), n_collapsed=int((act < 0.25 * np.median(act)).sum()),
                      n_days=len(act), low_supply_minutes_max=float(max(m["low_supply_minutes"] for m in summ)))
print(a.setting, json.dumps(out))
r["collapse_check_test_days"] = out
path.write_text(json.dumps(r, indent=1))
