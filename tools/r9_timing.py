#!/usr/bin/env python
"""Round 9 task 2: how much does the legacy decision order postpone driver decisions?  Frozen static policies, 20 CRN test days.
  python tools/r9_timing.py --workers 12
A decision is 'owed' from the minute a trip ends (T_d = 30: when it fell due during the trip and is still pending; T_d = 1: every arrival).
Under legacy it is drawn at the earliest one minute after arrival (after that minute's dispatch); every further minute the car is re-dispatched
first postpones it again.  delay = minutes from arrival to the draw.  'deferred' = delay >= 2 (re-dispatched at least once before deciding).
expected_offline_lost = sum over deferred decisions of (1 - P(stay online)) at arrival: the offline switches that the postponement removed.
Output: artifacts/v2_runs/r9_gate/timing_*.csv|json"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import signal_lib as L  # noqa: E402
import static_reference as SR  # noqa: E402
import evaluation as ev  # noqa: E402
import r9_gate as G  # noqa: E402

OUT = G.OUT
T3 = L.WORK / "artifacts" / "v2_runs" / "t3_static"
CELLS = [("S1", "M2", "b"), ("S1", "M2", "P1"), ("S0", "M2", "b"), ("S1", "M0", "b"), ("S1", "M1", "b")]
_ST = {}


def policy_of(cell, kind, tdir=T3):
    d = json.loads((tdir / "{}_{}_start_{}.json".format(cell[0], cell[1], kind)).read_text())
    return np.atleast_1d(d["p_star"]), np.atleast_1d(d["s_star"])


def new_kappa(setting):
    return json.loads(G.CAL.read_text())[setting]["kmean_new"]


def configs(cell):
    st, market, _ = cell
    if market == "M0":
        return {"legacy": G.kw_for(st, "legacy", market="M0"), "before_dispatch": G.kw_for(st, "before_dispatch", market="M0")}
    old = G.kw_for(st, "legacy", market=market)["driver_kappa_mean"]
    return {"legacy|old_kappa": G.kw_for(st, "legacy", old, market), "before_dispatch|old_kappa": G.kw_for(st, "before_dispatch", old, market),
            "before_dispatch|new_kappa": G.kw_for(st, "before_dispatch", new_kappa(st), market)}


def job(a):
    cell, tag, seed = a
    st, market, kind = cell
    kw = configs(cell)[tag]
    scenario = L.scenario_of(st)
    n = scenario[0].shape[0]
    price, share = policy_of(cell, kind)
    policy = ev.StaticPolicy(n, price, share, max(len(price), len(share)))
    owed, prev = {}, {}
    events = []
    td1 = kw.get("driver_decision_period", 1) == 1

    def observer(env, t):
        au = env.get_last_step_audit()
        pv = au["driver_decision_probability_vector"]
        for v in env.veh_list:
            vid = v.id
            if vid in owed:
                if owed[vid]["arr"] is None and v.state != 1:
                    owed[vid]["arr"] = t
                if np.isfinite(pv[vid]) and owed[vid]["arr"] is not None and t >= owed[vid]["arr"] + (0 if kw.get("driver_decision_timing") == "before_dispatch" else 1):
                    o = owed.pop(vid)
                    events.append((o["arr"], t - o["arr"], o["p_stay"], 0))
                    continue
            if vid not in owed:
                if td1:
                    if prev.get(vid) == 1 and v.state != 1:
                        owed[vid] = dict(arr=t, p_stay=env.driver_online_probability(v.profile, True) if env.use_driver_online_br else float(env.driver_utility(v.profile) >= 0))
                elif v.decision_pending:
                    owed[vid] = dict(arr=None if v.state == 1 else t,
                                     p_stay=env.driver_online_probability(v.profile, True) if env.use_driver_online_br else float(env.driver_utility(v.profile) >= 0))
            prev[vid] = v.state
    rec, nveh, _ = ev.run_policy(scenario, policy, seed, kw, minutes=None, observer=observer)
    m = ev.summarize(rec, nveh)
    act = np.array([r["active"] for r in rec], dtype=float)
    k = len(act) // 4
    row = dict(cell="{}_{}_{}".format(*cell), tag=tag, seed=seed, profit=m["profit"], mean_active=m["mean_active"],
               **{"active_q{}".format(i + 1): float(act[i * k:(i + 1) * k].mean()) for i in range(4)})
    ev_df = [dict(cell=row["cell"], tag=tag, seed=seed, period=min(int((a_ % 1440) * 4 // 1440), 3), delay=d, p_stay=p) for a_, d, p, _ in events]
    cens = [dict(period=min(int(((o["arr"] if o["arr"] is not None else 0) % 1440) * 4 // 1440), 3)) for o in owed.values() if o["arr"] is not None]
    row["owed_unresolved_at_end"] = len(cens)
    return row, ev_df


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    jobs = [(c, tag, s) for c in CELLS for tag in configs(c) for s in SR.EVAL_SEEDS]
    with Pool(a.workers) as pool:
        out = pool.map(job, jobs, chunksize=2)
    rows = pd.DataFrame([o[0] for o in out])
    ev_rows = pd.DataFrame([e for o in out for e in o[1]])
    OUT.mkdir(parents=True, exist_ok=True)
    rows.to_csv(OUT / "timing_runs.csv", index=False)
    ev_rows.to_csv(OUT / "timing_decisions.csv", index=False)
    agg = []
    for (cell, tag), g in ev_rows.groupby(["cell", "tag"]):
        nrun = rows[(rows.cell == cell) & (rows.tag == tag)].shape[0]
        for per in list(range(4)) + ["all"]:
            h = g if per == "all" else g[g.period == per]
            if not len(h):
                continue
            d = h.delay.values
            deferred = d >= 2
            agg.append(dict(cell=cell, tag=tag, period=per, decisions_per_day=len(h) / nrun, deferred_share=float(deferred.mean()),
                            delay_mean=float(d.mean()), delay_p50=float(np.percentile(d, 50)), delay_p90=float(np.percentile(d, 90)),
                            delay_mean_if_deferred=float(d[deferred].mean()) if deferred.any() else 0.0,
                            expected_offline_lost_per_day=float(((1 - h.p_stay.values) * deferred).sum() / nrun),
                            expected_offline_total_per_day=float((1 - h.p_stay.values).sum() / nrun)))
    pd.DataFrame(agg).to_csv(OUT / "timing_summary.csv", index=False)
    act = rows.groupby(["cell", "tag"])[["profit", "mean_active", "active_q1", "active_q2", "active_q3", "active_q4", "owed_unresolved_at_end"]].mean().round(2)
    act.to_csv(OUT / "timing_active.csv")
    pd.set_option("display.width", 250)
    print(pd.DataFrame(agg).round(3).to_string()); print(act.to_string())


if __name__ == "__main__":
    main()
