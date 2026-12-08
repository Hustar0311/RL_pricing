#!/usr/bin/env python
"""Round 7 task 1: check sd_v2e.
  units    : theta_d, kappa_mean, kappa_mean*theta_d, kappa_delta*theta_d for S1-S3 under sd_v2 and sd_v2e
  measure  : standard measurement (served/entered, online elasticity to pay, served elasticity to s = the round-6 eps_Q) for S1-S3, both presets
  split    : omega numerator split into dispatched fare and unmatched ('lost') fare, per s, S1 and S3, both presets
  python tools/r7_gradient.py {units|measure|split} [--workers 6]
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import signal_lib as L  # noqa: E402
import t1_static as T1  # noqa: E402
import evaluation as ev  # noqa: E402

OUT = L.WORK / "artifacts" / "v2_runs" / "r7_gradient"
PRESET_E = str(L.WORK / "artifacts" / "nyc_driver_params" / "driver_model_v2e_draft.json")
PRESETS = {"sd_v2": ("sd_v2", None), "sd_v2e": ("sd_v2e", PRESET_E)}
SHARES = (0.05, 0.15, 0.25, 0.35, 0.5, 0.75)


def kw_of(setting, preset):
    name, path = PRESETS[preset]
    return T1.preset_kw(setting, name, path)[0]


def units():
    rows = []
    for preset in PRESETS:
        for s in ("S1", "S2", "S3"):
            kw = kw_of(s, preset)
            th, k, dk = kw["beta_driver"], kw["driver_kappa_mean"], kw["driver_kappa_delta"]
            rows.append(dict(preset=preset, setting=s, theta_d=th, kappa_mean=k, kappa_theta=k * th, delta_theta=dk * th))
    return rows


def _std(a):
    setting, preset, share, seed = a
    r = L.run_one(setting, kw_of(setting, preset), share, seed)
    return dict(share=share, seed=seed, mean_active=r["mean_active"], served=r["served"], entered=r["entered"])


def measure(ex):
    out = {}
    for preset in PRESETS:
        for s in ("S1", "S2", "S3"):
            seeds = L.std_seeds(s)
            jobs = [(s, preset, sh, sd) for sh in L.STD_SHARES for sd in seeds]
            rows = list(ex.map(_std, jobs))
            by = {(r["share"], r["seed"]): r for r in rows}
            lo, mid, hi = 0.75 * 0.95, 0.75, 0.75 * 1.05
            e_on = [(np.log(by[(hi, sd)]["mean_active"]) - np.log(by[(lo, sd)]["mean_active"])) / (np.log(1.05) - np.log(0.95)) for sd in seeds]
            e_sv = [(np.log(by[(0.9, sd)]["served"]) - np.log(by[(0.6, sd)]["served"])) / (np.log(0.9) - np.log(0.6)) for sd in seeds]
            so = [by[(mid, sd)]["served"] / by[(mid, sd)]["entered"] for sd in seeds]
            out["{}|{}".format(preset, s)] = dict(served_over_entered=L.ci95(so), online_elasticity_to_pay=L.ci95(e_on),
                                                 served_elasticity_to_share=L.ci95(e_sv), n_seeds=len(seeds))
            print(preset, s, out["{}|{}".format(preset, s)], flush=True)
    return out


def _split(a):
    setting, preset, share, seed = a
    kw = kw_of(setting, preset)
    acc = dict(lost_w=0.0, inc_w=0.0, n=0, lost=0.0, inc=0.0)
    scenario = L.scenario_of(setting)
    n = scenario[0].shape[0]

    def observer(env, t):
        au = env.get_last_step_audit()
        den = au["driver_income_denominator"]
        acc["lost_w"] += au["driver_signal_lost_basis"] / den
        acc["inc_w"] += au["driver_income_basis"] / den
        acc["lost"] += au["driver_signal_lost_basis"]
        acc["inc"] += au["driver_income_basis"]
        acc["n"] += 1

    rec, nveh, _ = ev.run_policy(scenario, ev.StaticPolicy(n, 1.0, share), seed, kw, minutes=L.SETTINGS[setting]["minutes"], observer=observer)
    g = lambda k: np.array([r[k] for r in rec], dtype=float)
    active, pay, served, entered = g("active"), g("driver_pay"), g("served"), g("entered")
    return dict(preset=preset, setting=setting, share=share, seed=seed, mean_active=float(active.mean()),
                hourly=float(pay.sum() / max(active.sum() / 60.0, 1e-9)), served_over_entered=float(served.sum() / max(entered.sum(), 1)),
                lost_share_of_numerator=acc["lost"] / max(acc["inc"], 1e-9), lost_share_of_omega=acc["lost_w"] / max(acc["inc_w"], 1e-9),
                omega=float(g("omega").mean()))


def split(ex):
    jobs = [(s, p, sh, sd) for p in PRESETS for s in ("S1", "S3") for sh in SHARES for sd in (1, 2, 3, 4)]
    rows = list(ex.map(_split, jobs))
    import collections
    agg = collections.defaultdict(list)
    for r in rows:
        agg[(r["preset"], r["setting"], r["share"])].append(r)
    res = []
    for k, v in sorted(agg.items()):
        m = lambda f: float(np.mean([x[f] for x in v]))
        res.append(dict(preset=k[0], setting=k[1], share=k[2], mean_active=m("mean_active"), hourly=m("hourly"), served_over_entered=m("served_over_entered"),
                        lost_share_of_numerator=m("lost_share_of_numerator"), lost_share_of_omega=m("lost_share_of_omega"), omega=m("omega")))
        print(res[-1], flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["units", "measure", "split"])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.which == "units":
        res = units()
        for r in res:
            print(r)
    else:
        with ProcessPoolExecutor(a.workers) as ex:
            res = (measure if a.which == "measure" else split)(ex)
    (OUT / "{}.json".format(a.which)).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
