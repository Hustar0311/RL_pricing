#!/usr/bin/env python
"""Aggregate the stage-C runs written by tools/theta_check.py into the self-consistency tables."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT.parent / "artifacts" / "nyc_driver_params" / "v2_check" / "runs"
OUT = RUNS.parent
EPS_DATA, EPS_LO, EPS_HI = 0.416, 0.249, 0.557
THETAS = [0.09, 0.2, 0.4, 0.63, 1.0, 1.5, 2.03]
SEEDS = [1, 2, 3]
TARGET_SWITCHES, SWITCH_FLAG = 1.91, 3 * 1.91


def load(rule, theta, comp, seed):
    base = RUNS / "{}_th{:g}_c{:g}_s{}".format(rule, theta, comp, seed)
    return pd.read_csv(str(base) + ".csv"), json.loads(Path(str(base) + ".json").read_text())


def eps_sim(omega, vp, theta):
    """sum_t sum_n sigma(1-sigma)(omega_t/theta) / sum_t sum_n sigma, sigma_n = sigma((omega_t - h_n)/theta)."""
    z = (omega[:, None] - vp[None, :]) / theta
    sig = 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))
    return float((sig * (1 - sig) * omega[:, None] / theta).sum() / sig.sum())


def hourly(series):
    return series.groupby((series.index // 60) % 24).mean()


def main():
    vp = np.load(ROOT.parent / "RL_pricing_baseline" / "nyc_small" / "vp.npy")
    n_veh = len(vp)
    rows, curves, v0_rows = [], {}, []
    v0 = {s: load("v0", 1, 1.0, s)[0] for s in SEEDS}
    for s in SEEDS:
        f = v0[s]
        v0_rows.append(dict(seed=s, mean_active=f.active.mean(), omega_mean=f.omega.mean(),
                            omega_18_22=hourly(f.omega).loc[18:22].mean(), omega_night_min=hourly(f.omega).min(),
                            switches=(f.switch_on + f.switch_off).sum() / n_veh / 2))
    v0_df = pd.DataFrame(v0_rows)
    for th in THETAS:
        per_seed = []
        for s in SEEDS:
            f, meta = load("logit", th, 1.0, s)
            lo, hi = load("logit", th, 0.95, s)[0], load("logit", th, 1.05, s)[0]
            eq = (np.log(hi.active.mean()) - np.log(lo.active.mean())) / (np.log(1.05) - np.log(0.95))
            hr = hourly(f.omega)
            per_seed.append(dict(
                theta=th, seed=s, eps_sim=eps_sim(f.omega.to_numpy(), vp, th), eps_equilibrium=eq,
                mean_active=f.active.mean(), active_ratio_v0=f.active.mean() / v0[s].active.mean(),
                omega_mean=f.omega.mean(), omega_18_22=hr.loc[18:22].mean(), omega_night_min=hr.min(),
                omega_day_max=hr.max(), switches_per_vehicle_day=(f.switch_on + f.switch_off).sum() / n_veh / 2,
                seconds=meta["seconds"]))
            curves.setdefault(th, []).append(hr.to_numpy())
        rows.append(pd.DataFrame(per_seed))
    allruns = pd.concat(rows)
    allruns.to_csv(OUT / "theta_check_runs.csv", index=False)
    agg = allruns.groupby("theta").agg(
        eps_sim=("eps_sim", "mean"), eps_sim_min=("eps_sim", "min"), eps_sim_max=("eps_sim", "max"),
        eps_eq=("eps_equilibrium", "mean"), eps_eq_min=("eps_equilibrium", "min"), eps_eq_max=("eps_equilibrium", "max"),
        mean_active=("mean_active", "mean"), active_ratio_v0=("active_ratio_v0", "mean"),
        omega_mean=("omega_mean", "mean"), omega_18_22=("omega_18_22", "mean"), omega_night_min=("omega_night_min", "mean"),
        switches=("switches_per_vehicle_day", "mean"), switches_min=("switches_per_vehicle_day", "min"),
        switches_max=("switches_per_vehicle_day", "max")).reset_index()
    agg["in_data_interval"] = agg.eps_sim.between(EPS_LO, EPS_HI)
    agg["state_dependence_flag"] = agg.switches > SWITCH_FLAG
    agg.to_csv(OUT / "theta_check_summary.csv", index=False)
    pd.DataFrame({th: np.mean(c, axis=0) for th, c in curves.items()}).rename_axis("hour").to_csv(OUT / "theta_check_omega_hourly.csv")
    v0_df.to_csv(OUT / "theta_check_v0_reference.csv", index=False)
    inside = agg[agg.in_data_interval]
    choice = None
    if len(inside):
        choice = float(inside.iloc[(inside.eps_sim - EPS_DATA).abs().argmin()].theta)
    result = dict(selected_theta=choice, rule="eps_sim inside [0.249, 0.557] and closest to 0.416; none inside -> report only",
                  v0_reference=v0_df.mean().to_dict())
    (OUT / "theta_check_result.json").write_text(json.dumps(result, indent=1))
    pd.set_option("display.width", 220)
    print(agg.round(3).to_string())
    print(v0_df.round(3).to_string())
    print(result)


if __name__ == "__main__":
    main()
