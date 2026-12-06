#!/usr/bin/env python
"""Grid-scenario consistency of the driver models (pure simulation, no training).

Driver models compared at p = 1, s = 0.75 (CRN days, 1440-min warm-up from dd_train, evaluation = dd_test day):
  v0     threshold rule, every-minute decision (T_d = 1)
  v2     logit, T_d = 30, no state dependence (current V2 default)
  v2sd   logit, T_d = 30, state dependence with a given kappa_delta; kappa_mean is solved per scenario so that
         the mean number of online vehicles equals the v0 threshold rule (+-1%)
Also the S1 key properties: served/entered, d ln(online)/d ln(pay) (pay = s p F0, s +-5%), arc elasticity of served
orders in s (0.6 -> 0.9).
  python tools/grid_consistency.py --kappa_delta 5.0 --out OUT.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
import evaluation as ev  # noqa: E402

SCEN = {"S0": ("grid_small_dynamic/4/4", 1.0, 0.1), "S1": ("../scenarios/supply_binding", 1.0, 0.5),
        "S2": ("../scenarios/supply_binding_mid", 0.3, 0.5), "S3": ("../scenarios/supply_binding_high", 0.1, 0.5)}
SEEDS = (1, 2, 3, 4, 5, 6)


def config(model, theta, gamma, kappa_mean=0.0, kappa_delta=0.0):
    kw = dict(use_passenger_entry_br=True, passenger_model="M2", passenger_wait_sensitivity=gamma,
              use_driver_online_br=(model != "v0"), beta_driver=theta,
              driver_decision_period=1 if model == "v0" else 30)
    if model == "v2sd":
        kw.update(driver_state_dependence=True, driver_kappa_mean=kappa_mean, driver_kappa_delta=kappa_delta)
    return kw


def measure(scenario, kw, share=0.75, seeds=SEEDS):
    n = scenario[0].shape[0]
    out = []
    for sd in seeds:
        rec, nveh, _ = ev.run_policy(scenario, ev.StaticPolicy(n, 1.0, share), sd, kw)
        m = ev.summarize(rec, nveh)
        m["entered"] = float(sum(r["entered"] for r in rec))
        out.append(m)
    keys = ["mean_active", "switches_per_vehicle_day", "orders", "entered", "driver_hourly", "profit"]
    res = {k: float(np.mean([o[k] for o in out])) for k in keys}
    res["served_over_entered"] = res["orders"] / max(res["entered"], 1e-12)
    return res


def solve_kappa_mean(scenario, theta, gamma, kdelta, target_active, seeds=(1, 2, 3)):
    k_prev, k, hist = None, 0.0, []
    for _ in range(10):
        a = measure(scenario, config("v2sd", theta, gamma, k, kdelta), seeds=seeds)["mean_active"]
        hist.append((k, a))
        err = a / target_active - 1.0
        if abs(err) < 0.01:
            break
        if k_prev is None:
            k_new = k + (1.0 if err < 0 else -1.0)
        else:
            (k0, a0), (k1, a1) = hist[-2], hist[-1]
            slope = (a1 - a0) / (k1 - k0) if k1 != k0 else 0
            slope = slope if slope > 1e-6 else target_active * 0.05
            k_new = k - (a - target_active) / slope
        k_prev, k = k, float(np.clip(k_new, -12, 12))
    return min(hist, key=lambda h: abs(h[1] / target_active - 1.0))[0]


def key_properties(scenario, kw):
    q = lambda s: measure(scenario, kw, share=s)
    base = q(0.75)
    lo, hi = q(0.75 * 0.95), q(0.75 * 1.05)
    e_online = float((np.log(hi["mean_active"]) - np.log(lo["mean_active"])) / (np.log(1.05) - np.log(0.95)))
    a, b = q(0.6), q(0.9)
    e_served = float((np.log(b["orders"]) - np.log(a["orders"])) / (np.log(0.9) - np.log(0.6)))
    return dict(served_over_entered=base["served_over_entered"], online_elasticity_to_pay=e_online,
                served_elasticity_to_share=e_served)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kappa_delta", type=float, required=True)
    ap.add_argument("--scenarios", nargs="+", default=list(SCEN))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    result = {}
    for name in a.scenarios:
        folder, theta, gamma = SCEN[name]
        scenario = ev.load_scenario(folder)
        v0 = measure(scenario, config("v0", theta, gamma))
        v2 = measure(scenario, config("v2", theta, gamma))
        km = solve_kappa_mean(scenario, theta, gamma, a.kappa_delta, v0["mean_active"])
        sd = measure(scenario, config("v2sd", theta, gamma, km, a.kappa_delta))
        result[name] = dict(theta_d=theta, gamma_p=gamma, kappa_delta=a.kappa_delta, kappa_mean=km, v0=v0, v2=v2, v2sd=sd)
        if name == "S1":
            result[name]["key"] = {m: key_properties(scenario, config(m, theta, gamma, km, a.kappa_delta))
                                   for m in ("v0", "v2", "v2sd")}
        print(name, json.dumps({k: result[name][k] for k in ("kappa_mean",)}),
              "v0 %.1f/%.2f  v2 %.1f/%.2f  sd %.1f/%.2f" % (
                  v0["mean_active"], v0["switches_per_vehicle_day"], v2["mean_active"], v2["switches_per_vehicle_day"],
                  sd["mean_active"], sd["switches_per_vehicle_day"]), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
