#!/usr/bin/env python
"""Validation tables for a calibrated state-dependent driver model (not calibration targets).

Per hour of day, averaged over seeds: omega-bar vs the V0 threshold rule, online share, stop / start hazards.
Hazard conversion: events per at-risk vehicle-hour (stops: switch_off / online vehicles, starts: switch_on /
offline vehicles, minute counts summed over the hour); the hourly probability is 1 - exp(-rate).  The data table
(data_target_moments_Cp.csv) defines start_hazard over drivers offline >= 2 h and stop_hazard over in-shift drivers,
so the sim start hazard (all offline vehicles at risk) is only comparable in shape.
  python tools/calib_validation.py --cell 0.2:0.000:3.7 --out OUT.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CAL = ROOT.parent / "artifacts" / "nyc_driver_params" / "v2_calib"
V0 = ROOT.parent / "artifacts" / "nyc_driver_params" / "v2_check" / "runs"
DATA = ROOT.parent / "artifacts" / "nyc_driver_params" / "csv" / "data_target_moments_Cp.csv"


def hourly(frames):
    rows = []
    for f in frames:
        n = int(f.n_vehicles.iloc[0]) if "n_vehicles" in f else 1365
        h = f.t // 60 % 24
        off = f.n_offline if "n_offline" in f else n - f.active
        g = pd.DataFrame(dict(h=h, omega=f.omega, online=f.active / n, stops=f.switch_off, starts=f.switch_on,
                              on_min=f.active, off_min=off))
        a = g.groupby("h").agg(omega=("omega", "mean"), online_share=("online", "mean"), stops=("stops", "sum"),
                               starts=("starts", "sum"), on_min=("on_min", "sum"), off_min=("off_min", "sum"))
        days = len(f) / 1440.0
        a["stop_rate"] = a.stops / (a.on_min / 60.0)
        a["start_rate"] = a.starts / np.maximum(a.off_min / 60.0, 1e-9)
        rows.append(a[["omega", "online_share", "stop_rate", "start_rate"]])
    return sum(rows) / len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True, help="theta:kappa_mean:kappa_delta (kappa_mean as in the run file name)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    th, km, kd = a.cell.split(":")
    cal = [pd.read_csv(CAL / "runs" / "conf_th{:g}_km{:.3f}_kd{:g}_c1_s{}.csv".format(float(th), float(km), float(kd), s))
           for s in a.seeds]
    v0 = [pd.read_csv(V0 / "v0_th1_c1_s{}.csv".format(s)) for s in a.seeds]
    hc, h0 = hourly(cal), hourly(v0)
    data = pd.read_csv(DATA).set_index("hour")
    out = pd.DataFrame(dict(omega_cal=hc.omega, omega_v0=h0.omega, online_share_cal=hc.online_share,
                            online_share_v0=h0.online_share, online_share_data=data.online_share,
                            stop_prob_cal=1 - np.exp(-hc.stop_rate), stop_hazard_data=data.stop_hazard_given_in_shift,
                            start_prob_cal=1 - np.exp(-hc.start_rate),
                            start_hazard_data=data.start_hazard_given_offline2h))
    out.to_csv(a.out)
    print(out.round(3).to_string())
    print("corr(online_share cal, data) = %.3f; corr(stop cal, data) = %.3f; corr(start cal, data) = %.3f" % (
        out.online_share_cal.corr(out.online_share_data), out.stop_prob_cal.corr(out.stop_hazard_data),
        out.start_prob_cal.corr(out.start_hazard_data)))
    print("omega corr cal/v0 = %.3f, mean cal %.3f v0 %.3f" % (out.omega_cal.corr(out.omega_v0), out.omega_cal.mean(), out.omega_v0.mean()))


if __name__ == "__main__":
    main()
