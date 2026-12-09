#!/usr/bin/env python
"""Round 7 task 4: NYC scenarios under the entered signal with unmatched weight w (diagnostic).
  python tools/nyc_uw.py check --keys nyc30 nyc242 --ws 1 0.1 --workers 2     online fleet at p=1, s=0.75 vs the V0 target (preset kappa_mean)
  python tools/nyc_uw.py cal   --keys nyc30_sb nyc242_sb --w 0.1 --workers 2  re-calibrate kappa_mean to the target
  python tools/nyc_uw.py scan  --keys nyc30 nyc30_sb nyc242_sb --w 0.1 --workers 2   p = 1, s scan (profit, online, served/entered, driver hourly)
Output: artifacts/v2_runs/nyc_uw/"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import signal_lib as L  # noqa: E402
import driver_preset as DP  # noqa: E402
from signal_calibrate import secant  # noqa: E402

OUT = L.WORK / "artifacts" / "v2_runs" / "nyc_uw"
PRESET = L.WORK / "artifacts" / "nyc_driver_params" / "driver_model_v2e_draft.json"
FOLDER = {"nyc30": "NYC30_M2", "nyc242": "NYC242_M2", "nyc30_sb": L.WORK / "scenarios" / "nyc30_sb", "nyc242_sb": L.WORK / "scenarios" / "nyc242_sb"}


def setting_of(key):
    if key in ("nyc30", "nyc242"):
        return FOLDER[key]
    name = key.upper()
    if name not in L.SETTINGS:
        base = dict(L.SETTINGS["NYC30_M2" if key == "nyc30_sb" else "NYC242_M2"])
        base["folder"] = FOLDER[key]
        L.SETTINGS[name] = base
    return name


def kw_of(key, w, kmean=None):
    data, _ = DP.load(str(PRESET))
    p = data["presets"]["sd_v2e"]
    sc = p["scenarios"][key]
    st = L.SETTINGS[setting_of(key)]
    kw = dict(use_passenger_entry_br=True, passenger_model="M2", passenger_wait_sensitivity=st["gamma"], use_driver_online_br=True,
              driver_state_dependence=True, beta_driver=sc["theta_d"], driver_kappa_mean=sc["kappa_mean"] if kmean is None else kmean,
              driver_kappa_delta=sc["kappa_delta"], driver_decision_period=int(p["decision_period"]), driver_earnings_signal=p["earnings_signal"],
              driver_signal_scale=float(sc.get("signal_scale", 1.0)), driver_signal_demand=p["signal_demand"])
    if w != 1.0:
        kw["driver_signal_unmet_weight"] = w
    return kw


def target_of(key):
    return L.load_params()["NYC30_M2" if key.startswith("nyc30") else "NYC242_M2"]["target_active"]


def _run(a):
    key, w, kmean, share, seed = a
    r = L.run_one(setting_of(key), kw_of(key, w, kmean), share, seed)
    return dict(key=key, w=w, kmean=kmean, share=share, seed=seed, **{k: r[k] for k in ("mean_active", "served", "entered", "served_over_entered", "driver_hourly", "profit", "utilization") if k in r})


def check(a):
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for key in a.keys:
            for w in a.ws:
                r = list(ex.map(_run, [(key, w, None, 0.75, s) for s in a.seeds]))
                act = float(np.mean([x["mean_active"] for x in r])); t = target_of(key)
                rows.append(dict(key=key, w=w, active=act, target=t, deviation_pct=100 * (act / t - 1)))
                print(rows[-1], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "check.json").write_text(json.dumps(rows, indent=1))


def cal(a):
    OUT.mkdir(parents=True, exist_ok=True)
    f_ = OUT / "cal.json"
    params = json.loads(f_.read_text()) if f_.exists() else {}
    with ProcessPoolExecutor(a.workers) as ex:
        for key in a.keys:
            t = target_of(key)
            k0 = kw_of(key, 1.0)["driver_kappa_mean"]
            f = lambda k: float(np.mean([x["mean_active"] for x in ex.map(_run, [(key, a.w, k, 0.75, s) for s in a.seeds])]))
            k, act, hist = secant(f, k0, k0 + 0.5, t, -15, 15, maxit=10)
            params["{}|{}".format(a.w, key)] = dict(key=key, w=a.w, kmean=k, active=act, target=t, kmean_w1=k0, hist=hist)
            f_.write_text(json.dumps(params, indent=1))
            print(key, "kmean %.4f (w=1 preset %.4f) active %.1f target %.1f" % (k, k0, act, t), flush=True)


def scan(a):
    f_ = OUT / "cal.json"
    params = json.loads(f_.read_text()) if f_.exists() else {}
    jobs = []
    for key in a.keys:
        k = params.get("{}|{}".format(a.w, key), {}).get("kmean")
        jobs += [(key, a.w, k, sh, s) for sh in L.SHARES for s in a.seeds]
    jobs.sort(key=lambda j: -j[3])
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(_run, jobs, chunksize=1))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "scan_w{}_{}.csv".format(a.w, "_".join(a.keys)), index=False)
    print(df.groupby(["key", "share"])[["mean_active", "served_over_entered", "driver_hourly", "profit"]].mean().round(2).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["check", "cal", "scan"])
    ap.add_argument("--keys", nargs="+", required=True)
    ap.add_argument("--ws", nargs="+", type=float, default=[1.0, 0.1])
    ap.add_argument("--w", type=float, default=0.1)
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2])
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    {"check": check, "cal": cal, "scan": scan}[a.which](a)


if __name__ == "__main__":
    main()
