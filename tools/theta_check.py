#!/usr/bin/env python
"""NYC theta_d self-consistency check (stage C): pure simulation, no training.

One run = warm-up (last 1440 min of dd_train, Poisson demand) + evaluation minutes on dd_test
(fractional demand rounded to counts), p == 1, driver pay = 0.75 * comp * p * F0, staggered
T_d decisions.  Demand draws use a private RandomState(seed) so they are common random numbers
across theta and comp.  Writes one per-minute CSV per run.

  python tools/theta_check.py --theta 0.63 --seed 1 --comp 1.0 [--rule v0] --out DIR
"""
import argparse
import json
import os
import resource
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from center import Platform  # noqa: E402
from sim import Environment  # noqa: E402
import data_loading  # noqa: E402

DATA = ROOT.parent / "RL_pricing_baseline" / "nyc_small"


def run(theta, seed, comp, rule, minutes, warmup, td_period, window, lam, alpha, data=DATA, quiet=False,
        kappa_mean=None, kappa_delta=None, track_states=False):
    td, tt, vp = (np.load(data / n) for n in ("td.npy", "tt.npy", "vp.npy"))
    dd_train = data_loading.load_demand(str(data / "dd_train.npy"))
    dd_test = data_loading.load_demand(str(data / "dd_test.npy"))
    zones = td.shape[0]
    stub = types.SimpleNamespace(num_zone=zones, travel_time=tt)
    np.random.seed(seed)
    demand_rng = np.random.RandomState(1000 + seed)
    cfg = types.SimpleNamespace(
        use_passenger_entry_br=False, use_driver_online_br=(rule == "logit"), beta_driver=theta,
        action_mode="joint", br_random_seed=seed, seed=seed, driver_decision_period=td_period,
        income_window=window, loss_aversion=lam, reference_alpha=alpha,
        driver_state_dependence=kappa_delta is not None, driver_kappa_mean=kappa_mean or 0.0,
        driver_kappa_delta=kappa_delta or 0.0)
    env = Environment(td, tt, vp, zones, frequency=1, br_config=cfg)
    price, comp_vec = np.ones(zones), np.full(zones, comp * 1.0)
    horizon = dd_train.shape[0]
    t0 = time.time()
    for k in range(warmup):
        t = horizon - 1440 + k
        _, sched = Platform.batch_matching(stub, np.sum(env.pass_count, axis=(0, 2)), env.veh_count)
        env.step(demand_rng.poisson(np.asarray(dd_train[t])).astype(int), sched, price, comp_vec)
    rows = []
    for t in range(minutes):
        _, sched = Platform.batch_matching(stub, np.sum(env.pass_count, axis=(0, 2)), env.veh_count)
        rates = np.asarray(dd_test[t])
        base = np.floor(rates)
        demand = (base + demand_rng.binomial(1, rates - base)).astype(int)
        res = env.step(demand, sched, price, comp_vec)
        st = env.get_last_step_stats()
        rows.append(dict(t=t, fare=res[0], expense=res[1], served=res[2], left=res[3], omega=env.avg_profit,
                         reference=env.reference_income, active=env.active_veh,
                         idle=int(env.veh_count.sum()), potential=float(demand.sum()),
                         switch_on=st["driver_switch_online_count"], switch_off=st["driver_switch_offline_count"],
                         decisions=st["driver_decision_count"],
                         pay=env.last_step_audit["driver_payment_total"]))
        if track_states:
            st_arr = np.fromiter((v.state for v in env.veh_list), dtype=np.int8, count=len(env.veh_list))
            rows[-1]["n_offline"] = int((st_arr == 2).sum())
            rows[-1]["eps"] = _eps_minute(env, vp, st_arr, theta)
        if not quiet and t % 720 == 0:
            print("t=%d active=%d omega=%.3f %.0fs" % (t, env.active_veh, env.avg_profit, time.time() - t0), flush=True)
    meta = dict(theta=theta, seed=seed, comp=comp, rule=rule, minutes=minutes, warmup=warmup, T_d=td_period,
                T_omega=window, Lambda=lam, alpha_R=alpha, seconds=time.time() - t0,
                peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, n_vehicles=len(vp))
    return pd.DataFrame(rows), vp, meta


def _eps_minute(env, vp, states, theta):
    """(numerator, denominator) of eps_sim for one minute with each vehicle's own state offset."""
    omega = env.avg_profit
    kap = np.where(states == 2, env.kappa_off, env.kappa_on) if env.driver_state_dependence else np.zeros(len(vp))
    z = np.clip((omega - vp) / theta + kap, -60, 60)
    sig = 1.0 / (1.0 + np.exp(-z))
    return (float((sig * (1 - sig) * omega / theta).sum()), float(sig.sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--theta", type=float, required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--comp", type=float, default=1.0)
    ap.add_argument("--rule", choices=["logit", "v0"], default="logit")
    ap.add_argument("--minutes", type=int, default=2880)
    ap.add_argument("--warmup", type=int, default=1440)
    ap.add_argument("--td", type=int, default=30)
    ap.add_argument("--window", type=int, default=30)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--alpha", type=float, default=0.00848)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    frame, vp, meta = run(a.theta, a.seed, a.comp, a.rule, a.minutes, a.warmup, a.td, a.window, a.lam, a.alpha)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name = "{}_th{:g}_c{:g}_s{}".format(a.rule, a.theta, a.comp, a.seed)
    frame.to_csv(out / (name + ".csv"), index=False)
    (out / (name + ".json")).write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
