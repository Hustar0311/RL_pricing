#!/usr/bin/env python
"""Round 24: how long a higher driver share takes to pay back in the full market.

Base policy: price 1.425, share 0.30 all day.  At the start of a half hour the whole world (environment with its random
generators, the demand stream, the global NumPy state) is copied; one branch pays share 0.35 and the other 0.25 during
that half hour, then both return to 0.30 and run on to 24 hours after the fork (the demand day repeats).  Exogenous
demand is identical in the two branches; passenger and driver draws drift apart once the states differ.

  python tools/r24_payback.py run --market base|q0 --seed 401 --out <dir>      (one job: 16 forks of one day)
  python tools/r24_payback.py report --out <dir>                                (tables from all jobs)"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s1_market  # noqa: E402
import evaluation as ev  # noqa: E402

PRICE, SHARE, STEP = 1.425, 0.30, 0.05
HALF, DAY, AFTER = 30, 1440, 1440
FORK_HALF_HOURS = tuple(12 * period + k for period in range(4) for k in (1, 4, 7, 10))   # 2nd, 5th, 8th, 11th of each 6 h
SEEDS = tuple(range(401, 411))
MARKETS = dict(base={}, q0=dict(driver_dropoff_decision_prob=0.0))
SERIES = ("profit", "online", "orders", "driver_pay", "waiting")


class World:
    """One simulator state plus everything random that drives it; step() is the minute of evaluation.simulate."""

    def __init__(self, env, rs, matcher, rates):
        self.env, self.rs, self.matcher, self.rates = env, rs, matcher, rates
        self.n = env.num_zone

    def step(self, t, share):
        env = self.env
        action = ev.StaticPolicy(self.n, PRICE, share).act(env, t)
        _, schedule = self.matcher(np.sum(env.pass_count, axis=(0, 2)), env.veh_count)
        potential = ev._round_fractional(self.rs, self.rates[t % len(self.rates)])
        actual = ev._entry(env, self.rs, potential, action.price)
        result = env.step(actual, schedule, action.price, action.compensation)
        audit = env.get_last_step_audit()
        return (result[0] - result[1], env.active_veh, result[2], audit["driver_payment_total"], float(env.pass_count.sum()))

    def fork(self):
        matcher, rates, env_rs = self.matcher, self.rates, copy.deepcopy((self.env, self.rs))
        return World(env_rs[0], env_rs[1], matcher, rates)


def branch(world, saved_global, t0, share):
    np.random.set_state(saved_global)
    twin = world.fork()
    rows = [twin.step(t, share if t < t0 + HALF else SHARE) for t in range(t0, t0 + AFTER)]
    return np.asarray(rows, dtype=float)


def build_world(market, seed, changes):
    np.random.seed(seed)
    cfg = s1_market.config(market, seed, **changes)
    env = ev.make_env(market["td"], market["tt"], market["vp"], cfg)
    rates = np.asarray(market["test_rates"][:DAY])
    world = World(env, np.random.RandomState(seed), ev.make_matcher(market["tt"]), rates)
    warm = np.asarray(market["train_rates"][-DAY:])
    world.rates = warm
    for t in range(DAY):
        world.step(t, SHARE)
    world.rates = rates
    return world


def run(a):
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    market = s1_market.load(out / "scratch" / "{}_{}".format(a.market, a.seed))
    world = build_world(market, a.seed, MARKETS[a.market])
    diffs, t = [], 0
    for half in FORK_HALF_HOURS:
        t0 = half * HALF
        while t < t0:
            world.step(t, SHARE)
            t += 1
        saved = np.random.get_state()
        high, low = branch(world, saved, t0, SHARE + STEP), branch(world, saved, t0, SHARE - STEP)
        np.random.set_state(saved)
        diffs.append((high - low) / (2 * STEP))
    np.savez_compressed(out / "{}_seed{}.npz".format(a.market, a.seed), diff=np.asarray(diffs, dtype=np.float64),
                        half_hours=np.asarray(FORK_HALF_HOURS), series=np.asarray(SERIES))


HORIZONS = (30, 120, 240, 480, 720, 1440)
GAMMAS = (0.99, 0.997, 0.999, 1.0)
REFERENCE_12H = {0.99: ((-458, 32), (-341, 45), (-437, 32), (-706, 20)), 1.0: ((-218, 136), (331, 118), (152, 70), (-637, 106))}


def mean_ci(values):
    """Mean and 95% half width over fork pairs (the cluster)."""
    values = np.asarray(values, dtype=float)
    return float(values.mean()), float(1.96 * values.std(ddof=1) / np.sqrt(values.size)) if values.size > 1 else float("nan")


def payback(curve):
    """First minute after a loss at which the cumulative curve is non-negative again, and whether it turns negative later."""
    negative = np.flatnonzero(curve < 0)
    if negative.size == 0:
        return dict(first_loss=None, payback_minute=None, negative_again=False)
    start = int(negative[0])
    back = np.flatnonzero(curve[start:] >= 0)
    if back.size == 0:
        return dict(first_loss=start + 1, payback_minute=None, negative_again=False)
    k = start + int(back[0])
    return dict(first_loss=start + 1, payback_minute=k + 1, negative_again=bool((curve[k:] < 0).any()))


def analyse(diff):
    """diff: (pairs, minutes, series) for one period of one market."""
    profit = diff[:, :, 0]
    cumulative = profit.cumsum(1)
    weights = {g: g ** np.arange(profit.shape[1]) for g in GAMMAS}
    out = dict(pairs=int(diff.shape[0]),
               cumulative={str(h): mean_ci(cumulative[:, h - 1]) for h in HORIZONS},
               discounted={str(g): {str(h): mean_ci((profit[:, :h] * weights[g][:h]).sum(1)) for h in HORIZONS} for g in GAMMAS},
               payback=payback(cumulative.mean(0)),
               paths={name: {str(h): mean_ci(diff[:, h - 1, i] if name in ("online", "waiting") else diff[:, :h, i].sum(1))
                             for h in HORIZONS} for i, name in enumerate(SERIES) if i},
               curve=[float(x) for x in cumulative.mean(0)])
    return out


def report(a):
    out = Path(a.out).resolve()
    result = {}
    for market in MARKETS:
        files = sorted(out.glob("{}_seed*.npz".format(market)))
        data = [np.load(f) for f in files]
        if not data:
            continue
        diff = np.concatenate([d["diff"] for d in data])
        half = np.concatenate([d["half_hours"] for d in data])
        result[market] = dict(seeds=len(files), periods=[analyse(diff[half // 12 == k]) for k in range(4)])
    (out / "payback.json").write_text(json.dumps(result))
    for market, r in result.items():
        print("==", market, "seeds", r["seeds"])
        for k, p in enumerate(r["periods"]):
            print(" period", k + 1, "pairs", p["pairs"], "cum", " ".join("{}h {:.0f}±{:.0f}".format(int(h) / 60, *v) for h, v in p["cumulative"].items()),
                  "payback", p["payback"])
            for g in ("0.99", "0.999"):
                print("    g", g, " ".join("{:.0f}±{:.0f}".format(*v) for v in p["discounted"][g].values()))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    one = sub.add_parser("run")
    one.add_argument("--market", choices=list(MARKETS), required=True)
    one.add_argument("--seed", type=int, required=True)
    one.add_argument("--out", required=True)
    rep = sub.add_parser("report")
    rep.add_argument("--out", required=True)
    a = ap.parse_args()
    run(a) if a.what == "run" else report(a)


if __name__ == "__main__":
    main()
