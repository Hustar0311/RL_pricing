#!/usr/bin/env python
"""Round 5 task 2: where does a collapse start (warm-up included) and is the low-omega state absorbing?
  python tools/s2_collapse_trace.py --setting S2 --signal available --share 0.7125 --seeds 1 2 3 ... 12
Per seed: minute of first drop below 25% of the final-fleet median, omega at that time, go-online probability of the
offline vehicles at the collapsed omega.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import signal_lib as L  # noqa: E402
import signal_diag as D  # noqa: E402
ev = L.ev


def run(setting, signal, share, seed, extra=None, model="sd"):
    kw = D.model_kw(setting, model, signal)
    kw.update(extra or {})
    td, tt, vp, dd_test, dd_train = L.scenario_of(setting)
    n = td.shape[0]
    np.random.seed(seed)
    env = ev.make_env(td, tt, vp, ev.br_config(seed, **kw))
    matcher = ev.make_matcher(tt)
    pol = ev.StaticPolicy(n, 1.0, share)
    rs = np.random.RandomState(seed)
    warm = np.asarray(dd_train[-1440:])
    series = []
    for phase, rates in (("warm", warm), ("eval", np.asarray(dd_test))):
        for t in range(len(rates)):
            a = pol.act(env, t)
            _, sched = matcher(np.sum(env.pass_count, axis=(0, 2)), env.veh_count)
            pot = ev._round_fractional(rs, rates[t])
            env.step(ev._entry(env, rs, pot, a.price), sched, a.price, a.compensation)
            st = env.get_last_step_stats()
            series.append((phase, env.active_veh, env.avg_profit, st["driver_switch_online_count"], st["driver_switch_offline_count"]))
    return env, series, vp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", default="S2"); ap.add_argument("--signal", default="available")
    ap.add_argument("--model", default="sd"); ap.add_argument("--share", type=float, default=0.7125); ap.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 13)))
    a = ap.parse_args()
    print("setting", a.setting, a.signal, "s", a.share)
    for seed in a.seeds:
        env, ser, vp = run(a.setting, a.signal, a.share, seed, model=a.model)
        act = np.array([x[1] for x in ser]); om = np.array([x[2] for x in ser])
        fleet = len(vp)
        low = np.where(act <= 0.1 * fleet)[0]
        first = int(low[0]) if len(low) else None
        # return probability of the offline fleet at the final omega
        off = np.array([v.profile for v in env.veh_list if v.state == 2])
        z = (om[-1] - off) / env.beta_driver + (env.kappa_off if env.driver_state_dependence else 0.0) if len(off) else np.array([])
        pr = 1 / (1 + np.exp(-np.clip(z, -60, 60)))
        print("seed {:2d}: first minute with active<=10% of fleet: {}  min active {}  final active {}  omega(final) {:.2f}  offline vp min {:.2f}  expected go-online per decision (offline fleet): {:.4f}".format(
            seed, first, int(act.min()), int(act[-1]), om[-1], off.min() if len(off) else float('nan'), pr.sum() if len(pr) else 0.0))
        if first is not None:
            lo = max(first - 60, 0)
            print("   active / omega around the drop (every 10 min from {}):".format(lo), [(int(act[i]), round(float(om[i]), 2)) for i in range(lo, min(first + 120, len(act)), 15)])
            print("   phase at first drop:", ser[first][0])


if __name__ == "__main__":
    main()
