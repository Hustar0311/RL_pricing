#!/usr/bin/env python
"""Round 5 task 3 check: do the T1 test days at the optimum contain collapsed days (daily mean online < 25% of the median)?"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import signal_lib as L  # noqa: E402
import static_reference as SR  # noqa: E402
import t1_static as T  # noqa: E402

setting = sys.argv[1]
r = json.loads((T.OUT / "{}.json".format(setting)).read_text())
kw, _, _ = T.preset_kw(setting)
SR._init(str(L.SETTINGS[setting]["folder"]), kw)
out = {}
for label, p, s in (("optimum", r["p_star"], r["s_star"]), ("reference", 1.0, 0.75)):
    _, summ = SR.evaluate(p, s, SR.EVAL_SEEDS, 1)
    act = np.array([m["mean_active"] for m in summ])
    out[label] = dict(min_mean_active=float(act.min()), median_mean_active=float(np.median(act)), n_collapsed=int((act < 0.25 * np.median(act)).sum()), n_days=len(act),
                      low_supply_minutes_max=float(max(m["low_supply_minutes"] for m in summ)))
print(setting, json.dumps(out))
r["collapse_check_test_days"] = out
(T.OUT / "{}.json".format(setting)).write_text(json.dumps(r, indent=1))
