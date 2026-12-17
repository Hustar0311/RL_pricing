#!/usr/bin/env python
"""Round 5 task 3: T1 static references of the grid scenarios under the final driver model (preset sd_v2, passenger M2).
  python tools/t1_static.py --setting S0 --workers 12
Runs static_reference (const_p -> const_ps -> four_period, full spec range: p in {1/3, 0.4..3.0 step 0.1} + fine pass 0.025,
s in 0.05..1.2 step 0.05), then re-evaluates on the 20 CRN test days: the (p*, s*) optimum, the constant-p optimum at s = 0.75,
the reference (p = 1, s = 0.75) and the 4-period policy, with orders and the realised driver hourly pay.
Writes artifacts/v2_runs/t1_sd_v2/<setting>.json with the preset name, the preset file sha256 and the commit.
"""
import argparse
import json
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import signal_lib as L  # noqa: E402
import static_reference as SR  # noqa: E402
import driver_preset as DP  # noqa: E402

OUT = L.WORK / "artifacts" / "v2_runs" / "t1_sd_v2"


def preset_kw(setting, preset="sd_v2", path=None, passenger_model="M2"):
    data, digest = DP.load(path)
    p = data["presets"][preset]
    sc = p["scenarios"].get(setting) or p["scenarios"][L.SETTINGS[setting]["alias"]]   # round 14: new settings use the entry of their alias in files that do not list them (original-rules preset)
    st = L.SETTINGS[setting]
    kw = dict(use_passenger_entry_br=st["entry"], passenger_model=passenger_model, passenger_wait_sensitivity=st["gamma"],
              use_driver_online_br=True, driver_state_dependence=True, beta_driver=sc["theta_d"], driver_kappa_mean=sc["kappa_mean"],
              driver_kappa_delta=sc["kappa_delta"], driver_decision_period=int(p["decision_period"]),
              driver_earnings_signal=p["earnings_signal"], driver_signal_scale=float(sc.get("signal_scale", 1.0)))
    if passenger_model == "M0":   # M0 = original passenger rule: the entry mechanism is off
        kw["use_passenger_entry_br"] = False
    if p.get("rule") == "threshold":   # round-8 M0: original driver threshold rule, T_d = 1, no state dependence
        kw.update(use_driver_online_br=False, driver_state_dependence=False)
        for k in ("driver_kappa_mean", "driver_kappa_delta"):
            kw.pop(k, None)
    if p.get("decision_timing"):
        kw["driver_decision_timing"] = p["decision_timing"]
    if p.get("signal_unmet_weight") is not None:
        kw["driver_signal_unmet_weight"] = float(p["signal_unmet_weight"])
    if p.get("signal_demand", "served") != "served":
        kw["driver_signal_demand"] = p["signal_demand"]
    if sc.get("vp_floor", 0.0):
        kw["driver_vp_floor"] = sc["vp_floor"]
    return kw, digest, data.get("status")


def describe(price, share, periods, label):
    mean, summ = SR.evaluate(np.atleast_1d(price) if periods > 1 else price, np.atleast_1d(share) if periods > 1 else share, SR.EVAL_SEEDS, periods)
    g = lambda k: np.array([m[k] for m in summ])
    ci = lambda x: float(1.96 * np.std(x, ddof=1) / np.sqrt(len(x)))
    return dict(label=label, price=np.asarray(price).tolist(), share=np.asarray(share).tolist(), n_days=len(summ),
                profit=float(g("profit").mean()), profit_ci=ci(g("profit")), orders=float(g("orders").mean()), orders_ci=ci(g("orders")),
                driver_hourly=float(g("driver_hourly").mean()), driver_hourly_ci=ci(g("driver_hourly")),
                mean_active=float(g("mean_active").mean()), take_rate=float(g("take_rate").mean()),
                revenue=float(g("revenue").mean()), switches_per_vehicle_day=float(g("switches_per_vehicle_day").mean()),
                low_supply_minutes=float(g("low_supply_minutes").mean()), consumer_surplus=float(g("consumer_surplus").mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True, choices=["S0", "S1", "S2", "S3"])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--preset", default="sd_v2"); ap.add_argument("--preset_file", default=None); ap.add_argument("--passenger_model", default="M2"); ap.add_argument("--out", default=None)
    ap.add_argument("--unmet_weight", type=float, default=1.0, help="diagnostic: weight w on unmatched fares in the entered signal; kappa_mean is read from r7_gradient/uw_params.json")
    a = ap.parse_args()
    kw, digest, status = preset_kw(a.setting, a.preset, a.preset_file, a.passenger_model)
    if a.unmet_weight != 1.0:
        uw = json.loads((L.WORK / "artifacts" / "v2_runs" / "r7_gradient" / "uw_params.json").read_text())["{}|{}".format(a.unmet_weight, a.setting)]
        kw["driver_signal_unmet_weight"] = a.unmet_weight
        kw["driver_kappa_mean"] = uw["kmean"]
    folder = str(L.SETTINGS[a.setting]["folder"])
    SR._init(folder, kw)
    t0 = time.time()
    with Pool(a.workers, initializer=SR._init, initargs=(folder, kw)) as pool:
        cp = SR.const_p(pool)
        res = SR.const_ps(pool)
        res["four_period"] = SR.four_period(pool, res["p_star"], res["s_star"])
    res["const_p_s075"] = {k: v for k, v in cp.items() if k not in ("coarse", "fine")}
    res["evaluations"] = [
        describe(res["p_star"], res["s_star"], 1, "optimum (p*, s*)"),
        describe(cp["p_star"], 0.75, 1, "best price at s = 0.75"),
        describe(1.0, 0.75, 1, "reference p = 1, s = 0.75"),
        describe(res["four_period"]["price"], res["four_period"]["share"], 4, "4-period static optimum")]
    res["metadata"] = dict(setting=a.setting, preset=a.preset, preset_file=a.preset_file, preset_file_sha256=digest, preset_file_status=status, config=kw,
                           commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(L.ROOT)).decode().strip(),
                           worktree_dirty=bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=str(L.ROOT)).decode().strip()),
                           search_seeds=SR.SEARCH_SEEDS, eval_seeds=[SR.EVAL_SEEDS[0], SR.EVAL_SEEDS[-1]], elapsed_min=(time.time() - t0) / 60.0)
    out = Path(a.out) if a.out else OUT
    name = a.setting + ("" if a.passenger_model == "M2" else "_" + a.passenger_model)
    out.mkdir(parents=True, exist_ok=True)
    (out / "{}.json".format(name)).write_text(json.dumps(res, indent=1))
    print(json.dumps({"p*": res["p_star"], "s*": res["s_star"], "boundary_p": res["boundary_p"], "boundary_s": res["boundary_s"],
                      "evaluations": res["evaluations"], "elapsed_min": res["metadata"]["elapsed_min"]}, indent=1))


if __name__ == "__main__":
    main()
