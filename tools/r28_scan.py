#!/usr/bin/env python
"""Round 28 C2 / C3: static checks of the Chen-style model in the round-25 market.

  python tools/r28_scan.py --part table|grid|onesided|inertia|calibrated --out <json> [--workers 8]

Every cell is the mean over test days 201-203 (after the usual one-day warm-up).
  table      price 1.0, share 0.30, beta_c x beta_p grid: passenger entry rate and driver online rate
  grid       price 0.5..3.0 x share 0.05..0.75 at the three check points
  onesided   driver reward multiplier fixed at 1 (share = 0.75 / price), price only, at the three check points
  inertia    constant solution with inertia off / on, a 30-minute opportunity window and a per-minute reservation, at the three points
  calibrated the same constant solution in the current model, for comparison
  reference  constant solution (1.425, 0.30) for several reservation conversions tau (--tau 0.25,0.5,...)
  conversion one tau (--tau 2.5): price 0.5..4.0 x share grid, the one-sided price line and the constant solution
  screen     constant solution for every tau x driver scale m (--tau, --beta-p): points (0.5, m) and (1, m/2), rational
  joint      screen plus the price 1.0..4.0 x share grid for the same points
  fine       screen plus a fine share grid near the lower bound (0.01..0.25) x price 1.5..3.25 for the same points"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s1_market  # noqa: E402
import chen  # noqa: E402
import evaluation as ev  # noqa: E402

SEEDS = ev.TEST_SEEDS[:3]
BETAS = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0)
POINTS = dict(rational=(0.0, 0.0), middle=(0.5, 0.5), asymmetric=(1.0, 0.25))
PRICES = tuple(0.5 + 0.25 * k for k in range(11))
SHARES = tuple(round(0.05 + 0.1 * k, 2) for k in range(8))
ONESIDED_PRICES = tuple(round(0.625 + 0.125 * k, 3) for k in range(20))     # 0.625 .. 3.0
CONSTANT = (1.425, 0.30)
MARKET = None


def day(job):
    seed = job["seed"]
    changes = dict(job["changes"])
    np.random.seed(seed)
    env = ev.make_env(MARKET["td"], MARKET["tt"], MARKET["vp"], s1_market.config(MARKET, seed, **changes))
    policy = ev.StaticPolicy(env.num_zone, job["price"], job["share"])
    records = ev.simulate(env, policy, np.asarray(MARKET["test_rates"][:1440]), seed, ev.make_matcher(MARKET["tt"]),
                          warmup_rates=np.asarray(MARKET["train_rates"][-1440:]))
    m = ev.summarize(records, len(MARKET["vp"]))
    potential = sum(r["potential"] for r in records)
    if env.behavior_model == "chen":
        potential /= float(env._sigmoid_probability(env.anchor_c, env.beta_passenger))
    return dict(profit=m["profit"], orders=m["orders"], online=m["mean_active"] / len(MARKET["vp"]),
                entry=sum(r["entered"] for r in records) / potential)


def cells(jobs, pool):
    """Run every (cell, seed) and average the seeds."""
    flat = [dict(cell, seed=seed) for cell in jobs for seed in SEEDS]
    results = pool.map(day, flat, chunksize=1)
    out = []
    for i, cell in enumerate(jobs):
        days = results[i * len(SEEDS):(i + 1) * len(SEEDS)]
        row = dict(cell)
        for key in ("profit", "orders", "online", "entry"):
            values = [d[key] for d in days]
            row[key] = float(np.mean(values))
        row["profit_sd"] = float(np.std([d["profit"] for d in days], ddof=1))
        out.append(row)
    return out


def chen_changes(fare, minutes, dist, beta_c, beta_p, **extra):
    return dict(behavior_model="chen", chen_value_dist=dist, chen_beta_c=beta_c, chen_beta_p=beta_p,
                chen_standard_fare=fare, chen_standard_minutes=minutes, **extra)


def main():
    global MARKET
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["table", "grid", "onesided", "inertia", "calibrated", "reference", "conversion", "screen", "joint", "fine"])
    ap.add_argument("--beta-p", default="0.5", help="driver scales m of parts screen / joint")
    ap.add_argument("--tau", default="", help="minutes of a standard order in b = 0.75 vp tau / F (default: mean trip time)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    MARKET = s1_market.load(out.parent / "scratch" / a.part)
    fare, minutes = chen.standard_order(MARKET["td"], MARKET["tt"], np.asarray(MARKET["train_rates"][-1440:]))
    reserve = chen.reservation(MARKET["vp"], 0.75, minutes, fare)
    info = dict(standard_fare=fare, standard_minutes=minutes, vp=[float(np.min(MARKET["vp"])), float(np.mean(MARKET["vp"])), float(np.max(MARKET["vp"]))],
                reservation=[float(reserve.min()), float(reserve.mean()), float(reserve.max())], seeds=list(SEEDS))
    price, share = CONSTANT
    jobs = []
    for dist in ("common", "lognormal"):
        if a.part == "table":
            jobs += [dict(dist=dist, beta_c=bc, beta_p=bp, price=1.0, share=0.30, changes=chen_changes(fare, minutes, dist, bc, bp))
                     for bc in BETAS for bp in BETAS]
        for name, (bc, bp) in POINTS.items():
            changes = chen_changes(fare, minutes, dist, bc, bp)
            if a.part == "grid":
                jobs += [dict(dist=dist, point=name, price=p, share=s, changes=changes) for p in PRICES for s in SHARES]
            if a.part == "onesided":
                jobs += [dict(dist=dist, point=name, price=p, share=0.75 / p, changes=changes) for p in ONESIDED_PRICES]
            if a.part == "inertia":
                for label, extra in (("off", {}), ("on", dict(chen_inertia=True)), ("window30", dict(chen_ratio_window=30)),
                                     ("window30_on", dict(chen_ratio_window=30, chen_inertia=True)),
                                     ("tau1", dict(chen_standard_minutes=1.0)),          # reservation per minute instead of per trip
                                     ("tau1_window30", dict(chen_standard_minutes=1.0, chen_ratio_window=30))):
                    jobs.append(dict(dist=dist, point=name, variant=label, price=price, share=share, changes=dict(changes, **extra)))
    if a.part == "calibrated":
        jobs = [dict(variant="inertia_on", price=price, share=share, changes={}),
                dict(variant="inertia_off", price=price, share=share, changes=dict(driver_kappa_delta=0.0))]
    if a.part in ("reference", "conversion"):
        jobs = []
        for tau in [float(x) for x in a.tau.split(",")]:
            for dist in ("common", "lognormal"):
                for name, (bc, bp) in POINTS.items():
                    changes = chen_changes(fare, tau, dist, bc, bp)
                    base = dict(tau=tau, dist=dist, point=name, changes=changes)
                    jobs.append(dict(base, kind="reference", price=price, share=share))
                    if a.part == "conversion":
                        jobs += [dict(base, kind="grid", price=p, share=s) for p in PRICES + (3.25, 3.5, 3.75, 4.0) for s in SHARES]
                        jobs += [dict(base, kind="onesided", price=p, share=0.75 / p)
                                 for p in ONESIDED_PRICES + tuple(round(3.125 + 0.125 * k, 3) for k in range(8))]
    if a.part in ("screen", "joint", "fine"):
        jobs = []
        scales = [float(x) for x in a.beta_p.split(",")]
        points = [("rational", 0.0, 0.0, 0.0)] + [(n, bc, m * f, m) for m in scales for n, bc, f in (("middle", 0.5, 1.0), ("asymmetric", 1.0, 0.5))]
        for tau in [float(x) for x in a.tau.split(",")]:
            for dist in ("common", "lognormal"):
                for name, bc, bp, m in points:
                    base = dict(tau=tau, dist=dist, point=name, m=m, beta_c=bc, beta_p=bp, changes=chen_changes(fare, tau, dist, bc, bp))
                    jobs.append(dict(base, kind="reference", price=price, share=share))
                    if a.part == "joint":
                        jobs += [dict(base, kind="grid", price=p, share=s) for p in PRICES[2:] + (3.25, 3.5, 3.75, 4.0) for s in SHARES]
                    if a.part == "fine":
                        jobs += [dict(base, kind="grid", price=1.5 + 0.25 * i, share=s) for i in range(8)
                                 for s in (0.01, 0.03, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25)]
    with Pool(a.workers) as pool:
        rows = cells(jobs, pool)
    for row in rows:
        row.pop("changes")
    out.write_text(json.dumps(dict(info=info, rows=rows)))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
