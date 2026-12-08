#!/usr/bin/env python
"""Round 5 task 2: fleet collapse under the state-dependent driver model.
  python tools/s2_collapse.py repro            # seed 10, s = 0.7125, S2, available signal: per-minute series + figure
  python tools/s2_collapse.py freq --settings S1 S2 S3 --seeds 20 --workers 8
  python tools/s2_collapse.py freq --settings NYC242_M2 --seeds 4 --workers 4
Collapse = daily mean online vehicles below 25% of the median over seeds of the same (setting, signal, share).
Output: artifacts/v2_runs/s2_collapse/
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import signal_lib as L  # noqa: E402
import signal_diag as D  # noqa: E402

OUT = L.WORK / "artifacts" / "v2_runs" / ("signal_entered" if __import__("os").environ.get("R6") else "s2_collapse")
CAL = bool(os.environ.get("CAL"))
SHARES = (0.6, 0.7, 0.75, 0.8, 0.9)


def patch_reentry(eps):
    """Diagnostic only (plan B): an offline driver goes online with probability at least eps per decision."""
    import sim
    if not getattr(sim.Environment, "_reentry_patched", False):
        orig = sim.Environment.driver_online_probability

        def prob(self, profile, currently_online=None):
            p = orig(self, profile, currently_online)
            return p if currently_online else max(p, sim.Environment._reentry_eps)
        sim.Environment.driver_online_probability = prob
        sim.Environment._reentry_patched = True
    sim.Environment._reentry_eps = float(eps)


def series(setting, signal, share, seed, kw_over=None, model="sd", demand="served", reentry=0.0):
    patch_reentry(reentry)
    kw = D.model_kw(setting, model, signal)
    if demand != "served":
        kw["driver_signal_demand"] = demand
    if CAL and demand == "entered":
        kw["driver_kappa_mean"] = json.loads((L.WORK / "artifacts" / "v2_runs" / "signal_entered" / "entered_params.json").read_text())[setting]["kmean_entered"]
    kw.update(kw_over or {})
    scenario = L.scenario_of(setting)
    n = scenario[0].shape[0]
    rec, nveh, env = L.ev.run_policy(scenario, L.ev.StaticPolicy(n, 1.0, share), seed, kw, minutes=L.SETTINGS[setting]["minutes"])
    df = pd.DataFrame({k: [r[k] for r in rec] for k in ("t", "active", "idle", "busy", "omega", "switch_on", "switch_off", "served", "entered", "left", "fare", "driver_pay")})
    return df, nveh, env


def repro(a):
    OUT.mkdir(parents=True, exist_ok=True)
    cases = [("bad", a.seed, a.share), ("ref", a.ref_seed, a.share)]
    res = {}
    for name, seed, share in cases:
        df, nveh, env = series(a.setting, a.signal, share, seed)
        df.to_csv(OUT / "series_{}_{}_{}_seed{}_s{}.csv".format(a.setting, a.signal, name, seed, share), index=False)
        res[name] = df
        d = df
        print("\n== {} seed {} s {}: fleet {}  mean active {:.2f}  min active {}  NaN omega {}  inf omega {}".format(
            name, seed, share, nveh, d.active.mean(), d.active.min(), int(d.omega.isna().sum()), int(np.isinf(d.omega).sum())))
        hr = d.groupby(d.t // 60).agg(active=("active", "mean"), idle=("idle", "mean"), omega=("omega", "mean"),
                                       on=("switch_on", "sum"), off=("switch_off", "sum"), served=("served", "sum"), entered=("entered", "sum"))
        print(hr.round(2).iloc[:48].to_string())
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(4, 2, figsize=(13, 9), sharex=True)
        for j, (name, seed, share) in enumerate(cases):
            d = res[name]
            ax[0, j].plot(d.t / 60, d.active); ax[0, j].set_title("{} (seed {}, s={})".format(name, seed, share)); ax[0, j].set_ylabel("online")
            ax[1, j].plot(d.t / 60, d.idle); ax[1, j].set_ylabel("idle")
            ax[2, j].plot(d.t / 60, d.omega); ax[2, j].set_ylabel("omega")
            ax[3, j].plot(d.t / 60, d.switch_on.rolling(30).sum(), label="go online /30min")
            ax[3, j].plot(d.t / 60, d.switch_off.rolling(30).sum(), label="go offline /30min"); ax[3, j].legend(); ax[3, j].set_xlabel("hour")
        fig.tight_layout(); fig.savefig(OUT / "repro_{}_{}.png".format(a.setting, a.signal), dpi=110)
    except Exception as e:  # plotting is optional
        print("plot skipped:", e)


def _job(x):
    setting, signal, share, seed, model, demand, reentry = x
    df, nveh, env = series(setting, signal, share, seed, model=model, demand=demand, reentry=reentry)
    n = len(df)
    last = df.iloc[-n // 4:]
    return dict(setting=setting, model=model, demand=demand, reentry=reentry, signal=signal, share=share, seed=seed, fleet=nveh, mean_active=float(df.active.mean()),
                min_active=int(df.active.min()), last_quarter_active=float(last.active.mean()),
                served=float(df.served.sum() / (n / 1440.0)), min_active_after_240=int(df.active.iloc[240:].min()))


def _dk_job(x):
    setting, signal, share, seed, dk = x
    df, nveh, env = series(setting, signal, share, seed, kw_over=dict(driver_kappa_delta=dk))
    return dict(setting=setting, signal=signal, share=share, seed=seed, kappa_delta=dk, mean_active=float(df.active.mean()), min_active=int(df.active.min()))


def dk(a):
    """Sensitivity of the collapse to the state-dependence gap (kappa_mean fixed)."""
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(a.setting, a.signal, a.share, sd, d) for d in (0.0, 1.0, 2.0, 3.0, 3.7) for sd in range(1, a.seeds + 1)]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(_dk_job, jobs, chunksize=1))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "dk_{}_{}_s{}.csv".format(a.setting, a.signal, a.share), index=False)
    med = df.groupby("kappa_delta").mean_active.transform("median")
    df["collapsed"] = df.mean_active < 0.25 * med
    print(df.groupby("kappa_delta").agg(n=("seed", "size"), median_active=("mean_active", "median"), min_active_mean=("mean_active", "min"), collapsed=("collapsed", "sum")).round(2).to_string())


def _nights_job(x):
    setting, signal, share, seed, days, demand, reentry = x
    patch_reentry(reentry)
    td, tt, vp, dd_test, dd_train = L.scenario_of(setting)
    kw = D.model_kw(setting, "sd", signal)
    if demand != "served":
        kw["driver_signal_demand"] = demand
    if CAL and demand == "entered":
        kw["driver_kappa_mean"] = json.loads((L.WORK / "artifacts" / "v2_runs" / "signal_entered" / "entered_params.json").read_text())[setting]["kmean_entered"]
    import numpy as np
    np.random.seed(seed)
    env = L.ev.make_env(td, tt, vp, L.ev.br_config(seed, **kw))
    matcher = L.ev.make_matcher(tt)
    pol = L.ev.StaticPolicy(td.shape[0], 1.0, share)
    rs = np.random.RandomState(seed)
    rates = np.concatenate([np.tile(np.asarray(dd_train)[-1440:], (days, 1, 1)), np.asarray(dd_test)])
    act = np.zeros(len(rates))
    for t in range(len(rates)):
        a_ = pol.act(env, t)
        _, sched = matcher(np.sum(env.pass_count, axis=(0, 2)), env.veh_count)
        env.step(L.ev._entry(env, rs, L.ev._round_fractional(rs, rates[t]), a_.price), sched, a_.price, a_.compensation)
        act[t] = env.active_veh
    daily = [float(act[1440 * k:1440 * (k + 1)].mean()) for k in range(days + 1)]
    return dict(setting=setting, share=share, seed=seed, days=days, daily_mean_active=daily, min_active=float(act.min()), final_active=float(act[-1]))


def nights(a):
    """Multi-night exposure: warm-up of `--days` days + the test day; the first day in which the fleet drops to <= 10%."""
    jobs = [(a.setting, a.signal, a.share, sd, a.days, a.demand, a.reentry) for sd in range(1, a.seeds + 1)]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(_nights_job, jobs, chunksize=1))
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT.parent / "signal_entered" / "nights_{}_{}_s{}_d{}_{}_B{}.csv".format(a.setting, a.signal, a.share, a.days, a.demand, a.reentry), index=False)
    D_ = np.array(df.daily_mean_active.tolist())
    coll = D_ < 0.25 * np.median(D_, axis=0)
    print(a.setting, a.signal, "s =", a.share, a.demand, "B", a.reentry, "cal" if CAL else "", "| runs", len(df),
          "| runs with a collapsed day:", int(coll.any(axis=1).sum()), "| collapsed days per day-index:", coll.sum(axis=0).tolist(),
          "| median daily active:", np.round(np.median(D_, axis=0), 1).tolist())


def freq(a):
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(st, sg, s, sd, a.model, a.demand, a.reentry) for st in a.settings for sg in a.signals for s in a.shares for sd in range(1, a.seeds + 1)]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(_job, jobs, chunksize=1))
    df = pd.DataFrame(rows)
    tag = "_".join(a.settings) + ("" if a.demand == "served" else "_entered") + ("" if not a.reentry else "_B{}".format(a.reentry)) + ("_cal" if CAL else "") + a.tag +  ("" if a.model == "sd" else "_" + a.model)
    df.to_csv(OUT / "freq_{}_runs.csv".format(tag), index=False)
    med = df.groupby(["setting", "model", "demand", "reentry", "signal", "share"]).mean_active.transform("median")
    df["collapsed"] = df.mean_active < 0.25 * med
    print(df.groupby(["setting", "model", "demand", "reentry", "signal", "share"]).agg(n=("seed", "size"), median_active=("mean_active", "median"),
                                                          min_active=("mean_active", "min"), collapsed=("collapsed", "sum")).round(2).to_string())
    print(df.groupby(["setting", "model", "demand", "reentry", "signal"]).collapsed.agg(["sum", "count", "mean"]).round(4).to_string())
    df.to_csv(OUT / "freq_{}_runs.csv".format(tag), index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["repro", "freq", "dk", "nights"])
    ap.add_argument("--setting", default="S2"); ap.add_argument("--signal", default="available")
    ap.add_argument("--seed", type=int, default=10); ap.add_argument("--ref_seed", type=int, default=1); ap.add_argument("--share", type=float, default=0.7125)
    ap.add_argument("--settings", nargs="+", default=["S1", "S2", "S3"]); ap.add_argument("--signals", nargs="+", default=["available", "online"])
    ap.add_argument("--shares", type=float, nargs="+", default=list(SHARES)); ap.add_argument("--model", default="sd"); ap.add_argument("--demand", default="served"); ap.add_argument("--reentry", type=float, default=0.0); ap.add_argument("--tag", default=""); ap.add_argument("--days", type=int, default=3); ap.add_argument("--seeds", type=int, default=20); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    {"repro": repro, "freq": freq, "dk": dk, "nights": nights}[a.which](a)
