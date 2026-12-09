#!/usr/bin/env python
"""Round 7 gradient diagnosis: weight w on unmatched-request fares in the 'entered' income signal (diagnostic only; presets untouched).
  python tools/unmet_weight.py cal      --ws 0.1 0.25 0.5 --workers 4   re-calibrate kappa_mean per (w, setting) so that the online fleet at p=1, s=0.75 hits the V0 target
  python tools/unmet_weight.py scan     ...  S1, S3 (and S2): s in {0.05,0.15,0.35,0.75}: online vehicles, unmatched share of the numerator, hourly pay
  python tools/unmet_weight.py measure  ...  standard measurement: served/entered, online elasticity to pay, served elasticity to s (0.6 -> 0.9), 95% CI
  python tools/unmet_weight.py collapse ...  S2, S3 x s in {0.30,0.45,0.60} x 100 seeds, collapse = daily mean online < 25% of the seed median (round 5)
Output: artifacts/v2_runs/r7_gradient/uw_*.json|csv"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import signal_lib as L  # noqa: E402
import t1_static as T1  # noqa: E402
import evaluation as ev  # noqa: E402
from signal_calibrate import secant  # noqa: E402

OUT = L.WORK / "artifacts" / "v2_runs" / "r7_gradient"
PARAMS = OUT / "uw_params.json"
PRESET_E = str(L.WORK / "artifacts" / "nyc_driver_params" / "driver_model_v2e_draft.json")


def kw_w(setting, w, kmean=None):
    """sd_v2e driver model of the setting with unmet weight w (kappa_mean recalibrated when given)."""
    kw = dict(T1.preset_kw(setting, "sd_v2e", PRESET_E)[0])
    if w != 1.0:
        kw["driver_signal_unmet_weight"] = w
    if kmean is not None:
        kw["driver_kappa_mean"] = kmean
    return kw


def kappa(setting, w):
    if w == 1.0:
        return None
    return json.loads(PARAMS.read_text())["{}|{}".format(w, setting)]["kmean"]


def _cal_job(a):
    setting, w, k, seed = a
    r = L.run_one(setting, kw_w(setting, w, k), 0.75, seed)
    return r["mean_active"]


def cal(a):
    OUT.mkdir(parents=True, exist_ok=True)
    target = {k: v["target_active"] for k, v in L.load_params().items()}
    params = json.loads(PARAMS.read_text()) if PARAMS.exists() else {}
    with ProcessPoolExecutor(a.workers) as ex:
        for w in a.ws:
            for st in a.settings:
                seeds = L.SETTINGS[st]["seeds"] + (5, 6) * (len(L.SETTINGS[st]["seeds"]) < 6)
                f = lambda k: float(np.mean(list(ex.map(_cal_job, [(st, w, k, s) for s in seeds]))))
                k0 = kw_w(st, 1.0)["driver_kappa_mean"]
                k, act, hist = secant(f, k0, k0 + 1.0, target[st], -40, 40, maxit=12)
                params["{}|{}".format(w, st)] = dict(w=w, setting=st, kmean=k, active=act, target_active=target[st], kmean_w1=k0, hist=hist)
                PARAMS.write_text(json.dumps(params, indent=1))
                print(w, st, "kmean %.3f (w=1: %.3f) active %.2f target %.2f" % (k, k0, act, target[st]), flush=True)


def _scan_job(a):
    setting, w, share, seed = a
    kw = kw_w(setting, w, kappa(setting, w))
    scenario = L.scenario_of(setting)
    n = scenario[0].shape[0]
    acc = dict(lost=0.0, raw=0.0, inc=0.0)

    def observer(env, t):
        au = env.get_last_step_audit()
        acc["lost"] += au["driver_signal_lost_basis"]
        acc["raw"] += au["driver_signal_lost_basis_raw"]
        acc["inc"] += au["driver_income_basis"]

    rec, _, _ = ev.run_policy(scenario, ev.StaticPolicy(n, 1.0, share), seed, kw, minutes=L.SETTINGS[setting]["minutes"], observer=observer)
    g = lambda k: np.array([r[k] for r in rec], dtype=float)
    active, pay, served, entered = g("active"), g("driver_pay"), g("served"), g("entered")
    return dict(setting=setting, w=w, share=share, seed=seed, mean_active=float(active.mean()),
                hourly=float(pay.sum() / max(active.sum() / 60.0, 1e-9)), served_over_entered=float(served.sum() / max(entered.sum(), 1)),
                unmet_share_of_numerator=acc["lost"] / max(acc["inc"], 1e-9), unmet_raw_share_if_w1=acc["raw"] / max(acc["inc"] - acc["lost"] + acc["raw"], 1e-9))


def scan(a):
    jobs = [(st, w, sh, sd) for w in a.ws for st in a.settings for sh in (0.05, 0.15, 0.35, 0.75) for sd in (1, 2, 3, 4)]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(_scan_job, jobs))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "uw_scan_runs.csv", index=False)
    tab = df.groupby(["setting", "w", "share"]).mean(numeric_only=True).drop(columns="seed").round(3)
    tab.to_csv(OUT / "uw_scan.csv")
    print(tab.to_string())


def _std_job(a):
    setting, w, share, seed = a
    r = L.run_one(setting, kw_w(setting, w, kappa(setting, w)), share, seed)
    return dict(share=share, seed=seed, mean_active=r["mean_active"], served=r["served"], entered=r["entered"])


def measure(a):
    out = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for w in a.ws:
            for s in a.settings:
                seeds = L.std_seeds(s)
                rows = list(ex.map(_std_job, [(s, w, sh, sd) for sh in L.STD_SHARES for sd in seeds]))
                by = {(r["share"], r["seed"]): r for r in rows}
                lo, mid, hi = 0.75 * 0.95, 0.75, 0.75 * 1.05
                e_on = [(np.log(by[(hi, sd)]["mean_active"]) - np.log(by[(lo, sd)]["mean_active"])) / (np.log(1.05) - np.log(0.95)) for sd in seeds]
                e_sv = [(np.log(by[(0.9, sd)]["served"]) - np.log(by[(0.6, sd)]["served"])) / (np.log(0.9) - np.log(0.6)) for sd in seeds]
                so = [by[(mid, sd)]["served"] / by[(mid, sd)]["entered"] for sd in seeds]
                out["{}|{}".format(w, s)] = dict(served_over_entered=L.ci95(so), online_elasticity_to_pay=L.ci95(e_on), served_elasticity_to_share=L.ci95(e_sv), n_seeds=len(seeds))
                print(w, s, out["{}|{}".format(w, s)], flush=True)
    (OUT / "uw_measure.json").write_text(json.dumps(out, indent=1))


def _col_job(a):
    setting, w, share, seed = a
    r = L.run_one(setting, kw_w(setting, w, kappa(setting, w)), share, seed)
    return dict(setting=setting, w=w, share=share, seed=seed, mean_active=r["mean_active"])


def collapse(a):
    jobs = [(st, w, sh, sd) for w in a.ws for st in a.settings for sh in (0.30, 0.45, 0.60) for sd in range(1, a.seeds + 1)]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(_col_job, jobs, chunksize=4))
    df = pd.DataFrame(rows)
    med = df.groupby(["setting", "w", "share"]).mean_active.transform("median")
    df["collapsed"] = df.mean_active < 0.25 * med
    df.to_csv(OUT / "uw_collapse_runs.csv", index=False)
    tab = df.groupby(["setting", "w", "share"]).agg(freq=("collapsed", "mean"), n=("collapsed", "size"), median_active=("mean_active", "median")).round(3)
    tab.to_csv(OUT / "uw_collapse.csv")
    print(tab.to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["cal", "scan", "measure", "collapse"])
    ap.add_argument("--ws", nargs="+", type=float, default=[0.1, 0.25, 0.5])
    ap.add_argument("--settings", nargs="+", default=["S1", "S2", "S3"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=100)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"cal": cal, "scan": scan, "measure": measure, "collapse": collapse}[a.which](a)


if __name__ == "__main__":
    main()
