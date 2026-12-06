#!/usr/bin/env python
"""Task 5: re-evaluate the round-2 candidates against the same-definition data elasticity.
eps_sim (state dependent):  sum sigma(1-sigma) omega/theta / sum sigma, sigma per vehicle with its own state offset (already in the round-2
confirm tables).  eps_LR_sim: steady-state online share pi_n = s_n/(s_n+q_n) per vehicle and minute,
  s = sigma(z + k_off), c = 1-q = sigma(z + k_on), z = (omega - h_n)/theta;  eps_LR = sum pi (1-pi) omega/theta [(1-s)+c] / sum pi.
Reads the per-minute omega of the round-2 confirm runs; writes artifacts/nyc_driver_params/v2_signal/candidates_eps.csv.
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
W = ROOT.parent
CAL = W / "artifacts" / "nyc_driver_params" / "v2_calib"
OUT = W / "artifacts" / "nyc_driver_params" / "v2_signal"
vp = np.load(W / "RL_pricing_baseline" / "nyc_small" / "vp.npy")


def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def eps_lr(omega, theta, kon, koff):
    num = den = 0.0
    for a in range(0, len(omega), 20000):
        pass
    om = omega[::5]
    z = (om[:, None] - vp[None, :]) / theta
    s, c = sig(z + koff), sig(z + kon)
    pi = s / (s + 1 - c)
    return float((pi * (1 - pi) * om[:, None] / theta * ((1 - s) + c)).sum() / pi.sum())


def main():
    conf = pd.read_csv(CAL / "confirm_stage3.csv")
    rows = []
    for (th, km, kd), g in conf.groupby(["theta", "kappa_mean", "kappa_delta"]):
        lr = []
        for sd in g.seed:
            f = pd.read_csv(CAL / "runs" / "conf_th{:g}_km{:.3f}_kd{:g}_c1_s{}.csv".format(th, km, kd, sd))
            lr.append(eps_lr(f.omega.to_numpy(), th, km + kd / 2, km - kd / 2))
        rows.append(dict(theta=th, kappa_mean=km, kappa_delta=kd, state_dependence=True, eps_sim=g.eps_sim.mean(),
                         eps_lr_sim=float(np.mean(lr)), active_ratio=g.active_ratio_v0.mean(), switches=g.switches_per_vehicle_day.mean()))
    chk = W / "artifacts" / "nyc_driver_params" / "v2_check"
    summ = pd.read_csv(chk / "theta_check_summary.csv")
    for th in (0.2, 0.63):
        r = summ[np.isclose(summ.theta, th)].iloc[0]
        rows.append(dict(theta=th, kappa_mean=0.0, kappa_delta=0.0, state_dependence=False, eps_sim=r.eps_sim, eps_lr_sim=r.eps_sim,
                         active_ratio=r.active_ratio_v0, switches=r.switches))
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "candidates_eps.csv", index=False)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
