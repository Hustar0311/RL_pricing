#!/usr/bin/env python
"""Round 15 task B / C: scenarios, kappa calibration and the preset file configs/driver_model_v2e_w025_bdB_f2b.json (existing presets are never edited).
  python tools/r15_settings.py scenarios   -> B: supply_binding_{m525,c05,c025}[_s1.._s3] (benchmark generator, one distribution field changed; seed 0 = benchmark instance, seeds 1-3 = instances s1-s3)
                                              C: supply_binding_s{1,2,3}_{f24,f48} (24 = first 24 vehicles of the instance; 48 = generator with fleet_multiplier 3, first 32 profiles asserted equal)
  python tools/r15_settings.py cal [--workers 14]   -> artifacts/v2_runs/r11/f2b_kappa.json   kappa (target B) on seed 0 of each distribution:
                                              target = M0 (V0, original rules) online fleet of THAT scenario under before_dispatch at p = 1, s = 0.75 (same definition as round 10 target B)
  python tools/r15_settings.py preset      -> the preset file (seeds 1-3 use the seed-0 kappa of their distribution, not re-calibrated; F4 instances kappa 1.6032)
  python tools/r15_settings.py check       -> asserts scenario.json differs from the matching base instance only in the intended fields"""
import argparse, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import signal_lib as L, r9_gate as G  # noqa
import make_scenario as MS  # noqa
from signal_calibrate import secant  # noqa

W = L.WORK; CFG = L.ROOT / "configs"; SC = W / "scenarios"; KFILE = W / "artifacts/v2_runs/r11/f2b_kappa.json"
FAM = {"m525": dict(profile_scale=5.25, profile_concentration=1.0), "c05": dict(profile_scale=5.0, profile_concentration=0.5), "c025": dict(profile_scale=5.0, profile_concentration=0.25)}
BASE_KAPPA = 1.6032


def _gen(name, seed, fam):
    MS.main(["--name", name, "--fleet_multiplier", "2", "--demand_scale", "3.0", "--profile_jitter", "0.05", "--seed", str(seed),
             "--profile_scale", str(FAM[fam]["profile_scale"]), "--profile_concentration", str(FAM[fam]["profile_concentration"])])


def scenarios():
    import contextlib, io
    for fam in FAM:
        for r in range(4):
            with contextlib.redirect_stdout(io.StringIO()):
                _gen("supply_binding_%s" % fam + ("_s%d" % r if r else ""), r, fam)
    for r in (1, 2, 3):
        base = SC / ("supply_binding_s%d" % r); meta = json.loads((base / "scenario.json").read_text()); vp = np.load(base / "vp.npy")
        arr = MS.build(Path(meta["source"]), 3, meta["profile_scale"], meta["demand_scale"], meta["profile_jitter"], meta["seed"])
        assert np.allclose(arr["vp"][:32], vp), "s%d: first 32 profiles differ" % r
        t = SC / ("supply_binding_s%d_f48" % r); t.mkdir(exist_ok=True)
        for k, v in arr.items(): np.save(t / (k + ".npy"), v)
        (t / "scenario.json").write_text(json.dumps(dict(meta, name=t.name, fleet_multiplier=3, vehicles=len(arr["vp"]), profile_mean=float(arr["vp"].mean()), note="instance generator, fleet_multiplier 3; first 32 vp equal the instance"), indent=2))
        t = SC / ("supply_binding_s%d_f24" % r); t.mkdir(exist_ok=True)
        import shutil
        for k in ("td", "tt", "dd_train", "dd_test", "permutation", "permutation2"): shutil.copy(base / (k + ".npy"), t / (k + ".npy"))
        np.save(t / "vp.npy", vp[:24])
        (t / "scenario.json").write_text(json.dumps(dict(meta, name=t.name, vehicles=24, profile_mean=float(vp[:24].mean()), note="first 24 of the instance's 32 reservation profiles"), indent=2))
    check()


def check():
    ign = {"name", "output_root", "profile_mean", "vehicles", "note", "dd_test_total", "fleet_multiplier", "resample_profiles"}
    for fam in FAM:
        for r in range(4):
            n = "supply_binding_%s" % fam + ("_s%d" % r if r else ""); b = "supply_binding" + ("_s%d" % r if r else "")
            a_, b_ = json.loads((SC / n / "scenario.json").read_text()), json.loads((SC / b / "scenario.json").read_text())
            diff = sorted(k for k in set(a_) | set(b_) if k not in ign and a_.get(k, 1.0 if k == "profile_concentration" else None) != b_.get(k, 1.0 if k == "profile_concentration" else None))
            want = sorted(FAM_FIELDS[fam]); assert diff == want, (n, diff, want)
            va, vb = np.load(SC / n / "vp.npy"), np.load(SC / b / "vp.npy")
            for k in ("td", "tt", "dd_train", "dd_test"): assert np.array_equal(np.load(SC / n / (k + ".npy")), np.load(SC / b / (k + ".npy")))
            print(n, "differs from", b, "only in", diff, "| mean %.4f vs %.4f, std %.4f vs %.4f" % (va.mean(), vb.mean(), va.std(), vb.std()))
    for r in (1, 2, 3):
        for k, nv in (("f24", 24), ("f48", 48)):
            v = np.load(SC / ("supply_binding_s%d_%s" % (r, k)) / "vp.npy"); b = np.load(SC / ("supply_binding_s%d" % r) / "vp.npy")
            assert len(v) == nv and np.allclose(v[:24], b[:24]) and (nv == 24 or np.allclose(v[:32], b))
    print("instances f24/f48 ok")


FAM_FIELDS = {"m525": ["profile_scale"], "c05": ["profile_concentration"], "c025": ["profile_concentration"]}


def _run(a):
    setting, kw, share, seed = a
    return L.run_one(setting, kw, share, seed)


def cal(workers):
    res = json.loads(KFILE.read_text()) if KFILE.exists() else {}
    with ProcessPoolExecutor(workers) as ex:
        for st in ("S1m525", "S1c05", "S1c025"):
            sd = G.seeds_of(st)
            tg = float(np.mean([r["mean_active"] for r in ex.map(_run, [(st, G.kw_for(st, "before_dispatch", market="M0"), 0.75, s) for s in sd])]))
            mean = lambda k: float(np.mean([r["mean_active"] for r in ex.map(_run, [(st, G.kw_for(st, "before_dispatch", k), 0.75, s) for s in sd])]))
            kB, act, hist = secant(mean, BASE_KAPPA, BASE_KAPPA + 0.3, tg, -40, 40, maxit=14)
            rs = list(ex.map(_run, [(st, G.kw_for(st, "before_dispatch", kB), 0.75, s) for s in sd]))
            res[st] = dict(target_B=tg, kmean_B=kB, active_B=float(np.mean([r["mean_active"] for r in rs])), eps_sd_B=float(np.mean([r["eps_sd"] for r in rs])), hist=hist)
            KFILE.write_text(json.dumps(res, indent=1)); print(st, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[st].items() if k != "hist"}, flush=True)


def kappa_of(n):
    st = L.SETTINGS[n]
    if st.get("distribution"):
        k = json.loads(KFILE.read_text()) if KFILE.exists() else {}
        return float(k.get("S1" + st["distribution"], {"kmean_B": BASE_KAPPA})["kmean_B"])
    return BASE_KAPPA


def preset():
    out = {"status": "v2_round15", "date": "2026-12-17", "presets": {},
           "note": "Round 15: copies of sd_v2e_w025 and sd_v2e_w025_bdB plus entries for the round-15 settings of tools/signal_lib.py (S1m525*, S1c05*, S1c025*: reservation-income mean / dispersion split, kappa re-calibrated to target B on seed 0 "
                   "of each distribution and reused on seeds 1-3; S1r?f24 / S1r?f48: instance with 24 / 48 vehicles, kappa 1.6032). Existing preset files are untouched. Source: " + str(KFILE)}
    for fname, pname in (("driver_model_v2e_w025.json", "sd_v2e_w025"), ("driver_model_v2e_w025_bdB.json", "sd_v2e_w025_bdB")):
        p = json.loads((CFG / fname).read_text())["presets"][pname]
        for n, st in L.SETTINGS.items():
            if st.get("preset_file") == L.F2B_FILE:
                p["scenarios"][n] = dict(theta_d=st["theta"], kappa_mean=round(kappa_of(n), 4), kappa_delta=3.7, vp_floor=0.0, factor=st["factor"]["changed"])
        out["presets"][pname] = p
    (CFG / L.F2B_FILE).write_text(json.dumps(out, indent=1)); print({n: round(kappa_of(n), 4) for n, st in L.SETTINGS.items() if st.get("preset_file") == L.F2B_FILE})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["scenarios", "cal", "preset", "check"]); ap.add_argument("--workers", type=int, default=14); a = ap.parse_args()
    {"scenarios": scenarios, "cal": lambda: cal(a.workers), "preset": preset, "check": check}[a.cmd]()
