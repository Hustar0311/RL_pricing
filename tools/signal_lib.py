#!/usr/bin/env python
"""Shared pieces of the round-3 driver-signal work: settings, driver-model configs, one CRN run -> metrics,
the standard measurement protocol (whole days, after a 1440-min warm-up, CRN seeds, 95% CI).

Driver models (``model``): v0 = threshold rule T_d=1; v2 = logit T_d=30 stateless; sd = logit T_d=30 with state
dependence (kappa_delta = 3.7, kappa_mean per setting / signal).  ``signal``: available (current) | online.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
import evaluation as ev  # noqa: E402

WORK = ROOT.parent
OUT_DIAG = WORK / "artifacts" / "v2_runs" / "signal_diag"
OUT_SIG = WORK / "artifacts" / "nyc_driver_params" / "v2_signal"
PARAMS_JSON = OUT_DIAG / "signal_params.json"
KDELTA = 3.7
SHARES = [0.05, 0.15, 0.25, 0.35, 0.5, 0.75, 0.95, 1.2]

# theta: logit scale of the stateless model; sd_theta/kmean: state-dependent model (round-2 values, available signal)
SETTINGS = {
    "NYC242": dict(folder=WORK / "RL_pricing_baseline" / "nyc_small", minutes=2880, entry=False, gamma=0.1,
                   theta=0.63, sd_theta=0.2, kmean=0.0, seeds=(1, 2)),
    "NYC242_M2": dict(folder=WORK / "RL_pricing_baseline" / "nyc_small", minutes=2880, entry=True, gamma=0.1,
                      theta=0.63, sd_theta=0.2, kmean=0.0, seeds=(1, 2)),
    "NYC30_M2": dict(folder=WORK / "scenarios" / "nyc_agg30", minutes=2880, entry=True, gamma=0.1,
                     theta=0.63, sd_theta=0.2, kmean=0.0, seeds=(1, 2)),
    "S0": dict(folder=ROOT / "grid_small_dynamic" / "4" / "4", minutes=None, entry=True, gamma=0.1,
               theta=1.0, sd_theta=1.0, kmean=0.0, seeds=(1, 2, 3, 4)),
    "S1": dict(folder=WORK / "scenarios" / "supply_binding", minutes=None, entry=True, gamma=0.5,
               theta=1.0, sd_theta=1.0, kmean=-0.11, seeds=(1, 2, 3, 4)),
    "S2": dict(folder=WORK / "scenarios" / "supply_binding_mid", minutes=None, entry=True, gamma=0.5,
               theta=0.3, sd_theta=0.3, kmean=1.0, seeds=(1, 2, 3, 4)),
    "S3": dict(folder=WORK / "scenarios" / "supply_binding_high", minutes=None, entry=True, gamma=0.5,
               theta=0.1, sd_theta=0.1, kmean=2.49, seeds=(1, 2, 3, 4)),
}
# round 14 (single-factor settings; every one differs from the benchmark S1 in exactly one factor, see FACTORS).  alias = setting whose
# entry the original-rules preset file (m0_v0rules, no scenarios for these) uses; preset_file = configs/ file with their driver-model entries.
F2_FILE = "driver_model_v2e_w025_bdB_f2.json"
FACTORS = {}


def _new(folder, theta, factor, alias="S1"):
    FACTORS_KEY = dict(factor)
    return dict(folder=WORK / "scenarios" / folder, minutes=None, entry=True, gamma=0.5, theta=theta, sd_theta=theta, kmean=0.0, seeds=(1, 2, 3, 4),
                alias=alias, preset_file=F2_FILE, factor=FACTORS_KEY)


_B = dict(instance="supply_binding", theta_d=1.0, kappa="target B", fleet=32)
for _name, _folder, _theta, _chg in (
        ("S1t05", "supply_binding", 0.5, "theta_d = 0.5 (kappa re-calibrated to target B)"), ("S1t03", "supply_binding", 0.3, "theta_d = 0.3 (kappa re-calibrated to target B)"),
        ("S1t01", "supply_binding", 0.1, "theta_d = 0.1 (kappa re-calibrated to target B)"),
        ("S1f24", "supply_binding_f24", 1.0, "24 vehicles (first 24 of the benchmark 32; kappa unchanged)"), ("S1f48", "supply_binding_f48", 1.0, "48 vehicles (benchmark 32 + 16 copies; kappa unchanged)"),
        ("S1r1", "supply_binding_s1", 1.0, "scenario instance seed 1"), ("S1r2", "supply_binding_s2", 1.0, "scenario instance seed 2"), ("S1r3", "supply_binding_s3", 1.0, "scenario instance seed 3"),
        ("S1r1t01", "supply_binding_s1", 0.1, "instance seed 1, theta_d = 0.1 (kappa of the benchmark instance, not re-calibrated)"),
        ("S1r2t01", "supply_binding_s2", 0.1, "instance seed 2, theta_d = 0.1 (kappa of the benchmark instance, not re-calibrated)"),
        ("S1r3t01", "supply_binding_s3", 0.1, "instance seed 3, theta_d = 0.1 (kappa of the benchmark instance, not re-calibrated)")):
    SETTINGS[_name] = _new(_folder, _theta, dict(changed=_chg, benchmark="S1: supply_binding seed 0, theta_d 1.0, kappa 1.6032, M2, before_dispatch, q = 1"))
# round 15 (split of the reservation-income distribution into mean / dispersion, and F4 / disclosure on instances s1-s3): own driver-model file
F2B_FILE = "driver_model_v2e_w025_bdB_f2b.json"
_BASE15 = "S1: supply_binding seed 0 (profile_scale 5.0, concentration 1.0), theta_d 1.0, kappa 1.6032, M2, before_dispatch, q = 1"
for _fam, _desc in (("m525", "reservation-income MEAN only: profile_scale 5.0 -> 5.25 (concentration 1.0)"),
                    ("c05", "reservation-income DISPERSION only: profile_concentration 1.0 -> 0.5 (profile_scale 5.0)"),
                    ("c025", "reservation-income DISPERSION only: profile_concentration 1.0 -> 0.25 (profile_scale 5.0)")):
    for _r in range(4):
        _n = "S1%s" % _fam + ("r%d" % _r if _r else "")
        _f = "supply_binding_%s" % _fam + ("_s%d" % _r if _r else "")
        SETTINGS[_n] = _new(_f, 1.0, dict(changed=_desc + ("; instance seed %d, kappa from the seed-0 calibration of this distribution" % _r if _r else "; kappa re-calibrated to target B on seed 0"), benchmark=_BASE15))
        SETTINGS[_n]["preset_file"] = F2B_FILE
        SETTINGS[_n]["distribution"] = _fam
for _r in (1, 2, 3):
    for _k, _veh in (("f24", 24), ("f48", 48)):
        _n = "S1r%d%s" % (_r, _k)
        SETTINGS[_n] = _new("supply_binding_s%d_%s" % (_r, _k), 1.0, dict(changed="instance seed %d with %d vehicles (kappa 1.6032 unchanged)" % (_r, _veh), benchmark=_BASE15))
        SETTINGS[_n]["preset_file"] = F2B_FILE
_CACHE = {}


def scenario_of(setting):
    key = str(SETTINGS[setting]["folder"])
    if key not in _CACHE:
        _CACHE[key] = ev.load_scenario(key)
    return _CACHE[key]


def load_params():
    return json.loads(PARAMS_JSON.read_text()) if PARAMS_JSON.exists() else {}


def build_kw(setting, model, signal="available", c=1.0, kmean=None, kdelta=KDELTA, floor=0.0, period=None, theta=None, demand="served", passenger_model="M2", unmet_weight=1.0):
    st = SETTINGS[setting]
    kw = dict(use_passenger_entry_br=st["entry"], passenger_model=passenger_model, passenger_wait_sensitivity=st["gamma"],
              use_driver_online_br=(model != "v0"), driver_decision_period=1 if model == "v0" else 30,
              beta_driver=(st["sd_theta"] if model == "sd" else st["theta"]) if theta is None else theta,
              driver_earnings_signal=signal, driver_signal_scale=c)
    if floor:
        kw["driver_vp_floor"] = floor
    if demand != "served":
        kw["driver_signal_demand"] = demand
        if unmet_weight != 1.0:
            kw["driver_signal_unmet_weight"] = unmet_weight
    if period is not None and model != "v0":
        kw["driver_decision_period"] = period
    if model == "sd":
        kw.update(driver_state_dependence=True, driver_kappa_mean=st["kmean"] if kmean is None else kmean,
                  driver_kappa_delta=kdelta)
    return kw


def run_one(setting, kw, share, seed, price=1.0, minutes=None):
    """One CRN run (warm-up 1440 min from dd_train, then the evaluation window).  Returns a metrics dict."""
    st = SETTINGS[setting]
    scenario = scenario_of(setting)
    n = scenario[0].shape[0]
    vp = scenario[2]
    minutes = minutes or st["minutes"]
    online_minutes = np.zeros(len(vp))
    eps_acc = np.zeros(4)  # eps_SD numerator/denominator, eps_LR numerator/denominator
    theta_d = kw.get("beta_driver", 1.0)
    logit = kw.get("use_driver_online_br", False)

    def observer(env, t):
        states = np.fromiter((v.state for v in env.veh_list), dtype=np.int8, count=len(env.veh_list))
        online_minutes[:] += (states != 2)
        if logit and t % 5 == 0:
            om, vpe = env.avg_profit, np.asarray(env.veh_profiles)
            z = (om - vpe) / theta_d
            sd = env.driver_state_dependence
            kap = np.where(states == 2, env.kappa_off, env.kappa_on) if sd else 0.0
            sg = 1.0 / (1.0 + np.exp(-np.clip(z + kap, -60, 60)))
            eps_acc[0] += (sg * (1 - sg) * om / theta_d).sum()
            eps_acc[1] += sg.sum()
            if sd:
                sx = 1.0 / (1.0 + np.exp(-np.clip(z + env.kappa_off, -60, 60)))
                cx = 1.0 / (1.0 + np.exp(-np.clip(z + env.kappa_on, -60, 60)))
                pi = sx / (sx + 1 - cx)
                eps_acc[2] += (pi * (1 - pi) * om / theta_d * ((1 - sx) + cx)).sum()
                eps_acc[3] += pi.sum()

    rec, nveh, _ = ev.run_policy(scenario, ev.StaticPolicy(n, price, share), seed, kw, minutes=minutes, observer=observer)
    T = len(rec)
    days = T / 1440.0
    g = lambda k: np.array([r[k] for r in rec], dtype=float)
    active, busy, idle, omega = g("active"), g("busy"), g("idle"), g("omega")
    pay, fare, expense, served, entered = g("driver_pay"), g("fare"), g("expense"), g("served"), g("entered")
    sw = g("switch_on") + g("switch_off")
    hr = (np.arange(T) // 60) % 24
    hourly = lambda x, how: [float(getattr(x[hr == h], how)()) for h in range(24)]
    online_hours = active.sum() / 60.0
    out = dict(
        mean_active=float(active.mean()), utilization=float(busy.sum() / max(active.sum(), 1e-9)),
        mean_idle=float(idle.mean()), omega=float(omega.mean()),
        driver_hourly=float(pay.sum() / max(online_hours, 1e-9)),
        pay_per_order=float(pay.sum() / max(served.sum(), 1e-9)), served=float(served.sum() / days),
        entered=float(entered.sum() / days), served_over_entered=float(served.sum() / max(entered.sum(), 1e-9)),
        profit=float((fare - expense).sum() / days), driver_pay_day=float(pay.sum() / days),
        switches_per_vehicle_day=float(sw.sum() / (nveh * days)),
        omega_hourly=hourly(omega, "mean"), active_hourly=hourly(active, "mean"),
        switches_hourly=[float(sw[hr == h].sum() / days) for h in range(24)],
        eps_sd=float(eps_acc[0] / eps_acc[1]) if eps_acc[1] > 0 else float("nan"),
        eps_lr=float(eps_acc[2] / eps_acc[3]) if eps_acc[3] > 0 else float("nan"),
        online_share_vp_le043=float(online_minutes[vp <= 0.43].mean() / T) if (vp <= 0.43).any() else float("nan"),
        vp_le0=int((vp <= 0).sum()), vp_le005=int((vp <= 0.05).sum()),
        online_share_vp_le0=float(online_minutes[vp <= 0].mean() / T) if (vp <= 0).any() else float("nan"),
        online_share_vp_le005=float(online_minutes[vp <= 0.05].mean() / T) if (vp <= 0.05).any() else float("nan"))
    return out


def ci95(x):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float(x.mean()), float("nan")
    from scipy import stats
    return float(x.mean()), float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


# --------------------------------------------------------------------------- standard measurement protocol
STD_SEEDS = {"NYC242": (1, 2, 3, 4), "NYC242_M2": (1, 2, 3, 4), "NYC30_M2": (1, 2, 3, 4)}
STD_SHARES = (0.6, 0.75 * 0.95, 0.75, 0.75 * 1.05, 0.9)


def std_seeds(setting):
    return STD_SEEDS.get(setting, (1, 2, 3, 4, 5, 6))


def _std_job(a):
    setting, kw, share, seed = a
    r = run_one(setting, kw, share, seed)
    return dict(share=share, seed=seed, mean_active=r["mean_active"], served=r["served"], entered=r["entered"])


def standard_measure(setting, kw, executor=None):
    """The V2 standard measurement protocol: whole days (1440-min days; NYC runs are two days), 1440-min warm-up from
    dd_train under the same policy, CRN seeds (same demand / passenger / driver streams across shares), and
    t-based 95% confidence intervals over seeds.  Returns for p = 1, s = 0.75:
      served_over_entered; online_elasticity_to_pay (d ln online / d ln pay, s +-5%); served_elasticity_to_share
      (arc, s 0.6 -> 0.9).  Each as (mean, half-width of the 95% CI)."""
    seeds = std_seeds(setting)
    jobs = [(setting, kw, s, sd) for s in STD_SHARES for sd in seeds]
    rows = list(executor.map(_std_job, jobs)) if executor is not None else [_std_job(j) for j in jobs]
    by = {(r["share"], r["seed"]): r for r in rows}
    lo, mid, hi = 0.75 * 0.95, 0.75, 0.75 * 1.05
    e_on = [(np.log(by[(hi, sd)]["mean_active"]) - np.log(by[(lo, sd)]["mean_active"])) / (np.log(1.05) - np.log(0.95)) for sd in seeds]
    e_sv = [(np.log(by[(0.9, sd)]["served"]) - np.log(by[(0.6, sd)]["served"])) / (np.log(0.9) - np.log(0.6)) for sd in seeds]
    so = [by[(mid, sd)]["served"] / by[(mid, sd)]["entered"] for sd in seeds]
    act = [by[(mid, sd)]["mean_active"] for sd in seeds]
    return dict(served_over_entered=ci95(so), online_elasticity_to_pay=ci95(e_on), served_elasticity_to_share=ci95(e_sv),
                mean_active=ci95(act), n_seeds=len(seeds))
