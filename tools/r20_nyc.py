#!/usr/bin/env python
"""Round 20 P2-b: NYC-30 supply sensitivity (nyc30_sb x M2).  Two cells, both with kappa_mean re-calibrated to target B (M0 online fleet of THAT scenario under before_dispatch at p = 1, s = 0.75,
search seeds 1, 2 as tools/r10_cal.py; secant tolerance 0.2 %):
  thd : theta_d x 0.5 (0.435275 -> 0.2176375), scenario unchanged (target = the nyc30_sb M0 fleet of artifacts/v2_runs/r10/target_B.json)
  c05 : reservation-income dispersion x 0.5: vp' = mean(vp) + 0.5 (vp - mean(vp)), mean unchanged, standard deviation exactly halved, no clipping needed (min stays positive); every other file identical.
  python tools/r20_nyc.py scenario            -> ../scenarios/nyc30_sb_c05
  python tools/r20_nyc.py cal [--workers 14]  -> ../artifacts/v2_runs/r20/nyc_kappa.json   (local, a few minutes per point)"""
import argparse, json, shutil, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import signal_lib as L, nyc_uw as N, r10_cal as C, t3_nyc_static as T3  # noqa
from signal_calibrate import secant  # noqa

W = L.WORK
BASE = W / "scenarios" / "nyc30_sb"
C05 = W / "scenarios" / "nyc30_sb_c05"
OUT = W / "artifacts/v2_runs/r20/nyc_kappa.json"
THETA_HALF = 0.435275 * 0.5


def scenario():
    C05.mkdir(parents=True, exist_ok=True)
    for f in sorted(BASE.iterdir()):
        if f.name not in ("vp.npy", "scenario.json"):
            shutil.copy(f, C05 / f.name)
    vp = np.load(BASE / "vp.npy")
    new = vp.mean() + 0.5 * (vp - vp.mean())
    assert new.min() > 0 and np.isclose(new.mean(), vp.mean()) and np.isclose(new.std(), 0.5 * vp.std())
    np.save(C05 / "vp.npy", new)
    meta = json.loads((BASE / "scenario.json").read_text())
    meta.update(derived_from="nyc30_sb", profile_concentration=0.5, note="vp' = mean + 0.5 (vp - mean); all other files identical to nyc30_sb")
    (C05 / "scenario.json").write_text(json.dumps(meta, indent=2))
    print("vp mean %.6f -> %.6f, std %.6f -> %.6f, min %.4f -> %.4f" % (vp.mean(), new.mean(), vp.std(), new.std(), vp.min(), new.min()))


def register(name, folder):
    base = L.SETTINGS[N.setting_of("nyc30_sb")]
    L.SETTINGS[name] = dict(base, folder=folder)
    return name


def _run(a):
    name, folder, kw, seed = a
    register(name, Path(folder))
    return L.run_one(name, kw, 0.75, seed)["mean_active"]


def cal(workers):
    T3.SUFFIX = "_bd"
    kw0 = T3.build_kw("sb30")
    base_target = json.loads((W / "artifacts/v2_runs/r10/target_B.json").read_text())["nyc30_sb"]["target_B"]
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as ex:
        def fleet(folder, kw):
            return float(np.mean(list(ex.map(_run, [("R20NYC", str(folder), kw, s) for s in (1, 2)]))))
        res["base"] = dict(kappa_preset=kw0["driver_kappa_mean"], theta_d=kw0["beta_driver"], target_B=base_target, m0_fleet=fleet(BASE, C.m0_of(kw0)), fleet_at_preset=fleet(BASE, kw0))
        print("base", res["base"], flush=True); OUT.write_text(json.dumps(res, indent=1))
        for key, folder, over in (("thd", BASE, dict(beta_driver=THETA_HALF)), ("c05", C05, {})):
            kw = dict(kw0, **over)
            target = base_target if key == "thd" else fleet(C05, C.m0_of(kw0))
            f = lambda k: fleet(folder, dict(kw, driver_kappa_mean=float(k)))
            k0 = kw0["driver_kappa_mean"]
            kB, act, hist = secant(f, k0, k0 + 0.4, target, -15, 15, tol=0.002, maxit=14)
            res[key] = dict(theta_d=kw["beta_driver"], scenario=folder.name, target_B=target, kmean_B=float(kB), active_B=float(act), rel_error=float(act / target - 1), hist=hist)
            OUT.write_text(json.dumps(res, indent=1)); print(key, {a: (round(b, 5) if isinstance(b, float) else b) for a, b in res[key].items() if a != "hist"}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["scenario", "cal"]); ap.add_argument("--workers", type=int, default=14); a = ap.parse_args()
    scenario() if a.cmd == "scenario" else cal(a.workers)
