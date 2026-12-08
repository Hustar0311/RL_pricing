#!/usr/bin/env python
"""Round 6 task 3: NYC T1 under plan (a): s fixed at 0.75, price scan p in [1/3, 3] (coarse 0.1, fine 0.025), plus the 4-period
static price optimum (price only).  sd_v2 preset, passenger M2.
  python tools/t1_nyc.py --setting NYC30_M2 --workers 14
Writes artifacts/v2_runs/t1_r6/<setting>_a.json (preset name, file sha256, commit in the metadata).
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
from t1_static import describe  # noqa: E402

OUT = L.WORK / "artifacts" / "v2_runs" / "t1_r6"
KEY = {"NYC242_M2": "nyc242", "NYC30_M2": "nyc30"}


def kw_for(setting, preset="sd_v2"):
    data, digest = DP.load()
    p = data["presets"][preset]
    sc = p["scenarios"][KEY[setting]]
    st = L.SETTINGS[setting]
    kw = dict(use_passenger_entry_br=True, passenger_model="M2", passenger_wait_sensitivity=st["gamma"], use_driver_online_br=True,
              driver_state_dependence=True, beta_driver=sc["theta_d"], driver_kappa_mean=sc["kappa_mean"], driver_kappa_delta=sc["kappa_delta"],
              driver_decision_period=int(p["decision_period"]), driver_earnings_signal=p["earnings_signal"], driver_signal_scale=1.0)
    return kw, digest, data.get("status")


def price_four_period(pool, p0, generations=5, population=12, seed=0):
    rs = np.random.RandomState(seed)
    mean = np.full(4, p0)
    lo, hi = np.full(4, 1 / 3), np.full(4, 3.0)
    sigma = np.full(4, 0.2)
    f = lambda xs: pool.map(SR._job4, [(x, np.full(4, 0.75), SR.SEARCH_SEEDS) for x in xs])
    best, best_val = mean.copy(), f([mean])[0]
    for _ in range(generations):
        cand = np.clip(mean + sigma * rs.randn(population, 4), lo, hi)
        vals = np.array(f(list(cand)))
        order = np.argsort(vals)[::-1][: population // 3]
        mean = cand[order].mean(0)
        if vals[order[0]] > best_val:
            best, best_val = cand[order[0]].copy(), float(vals[order[0]])
        sigma *= 0.8
    for _ in range(1):
        for d in range(4):
            for sign in (+1, -1):
                trial = best.copy(); trial[d] = np.clip(trial[d] + sign * 0.05, lo[d], hi[d])
                v = f([trial])[0]
                if v > best_val:
                    best, best_val = trial, v
    return dict(price=best.tolist(), search_profit=float(best_val))


def _eval_one(args):
    price, share, periods, seed = args
    return SR.evaluate(price, share, (seed,), periods)[1][0]


def describe_pooled(pool, price, share, periods, label):
    """Same numbers as t1_static.describe, one test day per worker (the serial version takes hours on NYC-242)."""
    price, share = np.asarray(price), np.asarray(share)
    pr, sh = (price.tolist(), share.tolist()) if periods > 1 else (float(price), float(share))
    summ = pool.map(_eval_one, [(np.asarray(pr) if periods > 1 else pr, np.asarray(sh) if periods > 1 else sh, periods, s) for s in SR.EVAL_SEEDS])
    g = lambda k: np.array([m[k] for m in summ])
    ci = lambda x: float(1.96 * np.std(x, ddof=1) / np.sqrt(len(x)))
    return dict(label=label, price=price.tolist(), share=share.tolist(), n_days=len(summ), profit=float(g("profit").mean()), profit_ci=ci(g("profit")),
                orders=float(g("orders").mean()), orders_ci=ci(g("orders")), driver_hourly=float(g("driver_hourly").mean()), driver_hourly_ci=ci(g("driver_hourly")),
                mean_active=float(g("mean_active").mean()), take_rate=float(g("take_rate").mean()), revenue=float(g("revenue").mean()),
                switches_per_vehicle_day=float(g("switches_per_vehicle_day").mean()), low_supply_minutes=float(g("low_supply_minutes").mean()),
                consumer_surplus=float(g("consumer_surplus").mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True, choices=list(KEY))
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    kw, digest, status = kw_for(a.setting)
    folder = str(L.SETTINGS[a.setting]["folder"])
    if a.setting == "NYC242_M2":
        SR.MINUTES = 2880   # two-day evaluations (a 7-day dd_test run costs 3.5x more)
    SR._init(folder, kw)
    t0 = time.time()
    with Pool(a.workers, initializer=SR._init, initargs=(folder, kw)) as pool:
        cp = SR.const_p(pool)
        fp = price_four_period(pool, cp["p_star"])
        res = dict(const_p=cp, four_period=fp)
        res["evaluations"] = [describe_pooled(pool, cp["p_star"], 0.75, 1, "best price, s = 0.75"), describe_pooled(pool, 1.0, 0.75, 1, "reference p = 1, s = 0.75"),
                              describe_pooled(pool, fp["price"], [0.75] * 4, 4, "4-period price optimum, s = 0.75")]
    res["metadata"] = dict(setting=a.setting, plan="(a) s fixed 0.75", preset="sd_v2", preset_file_sha256=digest, preset_file_status=status, config=kw,
                           commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(L.ROOT)).decode().strip(),
                           elapsed_min=(time.time() - t0) / 60.0, eval_minutes=SR.MINUTES or "whole dd_test (10080)", search_seeds=SR.SEARCH_SEEDS, eval_seeds=[SR.EVAL_SEEDS[0], SR.EVAL_SEEDS[-1]])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "{}_a.json".format(a.setting)).write_text(json.dumps(res, indent=1))
    print(json.dumps({"p*": cp["p_star"], "evaluations": res["evaluations"], "elapsed_min": res["metadata"]["elapsed_min"]}, indent=1))


if __name__ == "__main__":
    main()
