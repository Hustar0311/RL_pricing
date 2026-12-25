#!/usr/bin/env python
"""Round 28b: lock the calibre of the Chen-style model (tau fixed, participation constant and valuation location
calibrated once under full rationality, beta levels on a pre-set utility scale), then check four points.

  python tools/r28b_calibrate.py --part calibrate --dir <out>            -> calibrate.json
  python tools/r28b_calibrate.py --part grid --dir <out> [--points ...]  -> grid_<point>.json   (needs calibrate.json)

Every number is the mean of 5 evaluation runs (seeds 201-205) of one held-out demand day, each after one discarded
warm-up day.  All conditions use the same seeds."""
import argparse
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s1_market  # noqa: E402
import chen  # noqa: E402
import evaluation as ev  # noqa: E402

SEEDS = ev.TEST_SEEDS[:5]
REF = (1.425, 0.30)
TARGET_ONLINE = 0.452
TAU, WINDOW, SIGMA = 3.7, 30, 0.451
LEVELS = dict(low=0.25, mid=0.5, high=1.0)
# (k_passenger, k_driver): beta = k x standard deviation of the valuation / of the reservation income
POINTS = {"rational": (0.0, 0.0), "both_mid": (0.5, 0.5), "pass_high_driver_low": (1.0, 0.25),
          "pass_low_driver_high": (0.25, 1.0), "both_mid_inertia": (0.5, 0.5), "rational_instant": (0.0, 0.0)}
PRICES = tuple(round(0.5 + 0.25 * i, 2) for i in range(13)) + (4.0, 4.5, 5.0)          # 0.5 .. 3.5 by 0.25, then 0.5
SHARES = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.45, 0.55, 0.65, 0.75)
FIXED_SHARES = (0.05, 0.10, 0.15, 0.30)
MARKET = None


def day(job):
    seed = job["seed"]
    np.random.seed(seed)
    env = ev.make_env(MARKET["td"], MARKET["tt"], MARKET["vp"], s1_market.config(MARKET, seed, **job["changes"]))
    policy = ev.StaticPolicy(env.num_zone, job["price"], job["share"])
    records = ev.simulate(env, policy, np.asarray(MARKET["test_rates"][:1440]), seed, ev.make_matcher(MARKET["tt"]),
                          warmup_rates=np.asarray(MARKET["train_rates"][-1440:]))
    m = ev.summarize(records, len(MARKET["vp"]))
    # entry rate = entrants / potential market, potential market = observed demand / anchor share (both models)
    anchor = float(env._sigmoid_probability(env.anchor_c, env.beta_passenger))
    return dict(profit=m["profit"], orders=m["orders"], online=m["mean_active"] / len(MARKET["vp"]),
                entry=anchor * sum(r["entered"] for r in records) / sum(r["potential"] for r in records))


def cells(pool, jobs):
    flat = [dict(cell, seed=seed) for cell in jobs for seed in SEEDS]
    results = pool.map(day, flat, chunksize=1)
    out = []
    for i, cell in enumerate(jobs):
        days = results[i * len(SEEDS):(i + 1) * len(SEEDS)]
        row = {k: v for k, v in cell.items() if k != "changes"}
        for key in ("profit", "orders", "online", "entry"):
            row[key] = float(np.mean([d[key] for d in days]))
        row["profit_sd"] = float(np.std([d["profit"] for d in days], ddof=1))
        row["profit_days"] = [d["profit"] for d in days]
        out.append(row)
    return out


def changes(c, mu, beta_c, beta_p, window=WINDOW, inertia=False):
    return dict(behavior_model="chen", chen_value_dist="lognormal", chen_value_mu=mu, chen_value_sigma=SIGMA,
                chen_constant=c, chen_beta_c=beta_c, chen_beta_p=beta_p, chen_ratio_window=window, chen_inertia=inertia,
                chen_standard_fare=MARKET["fare"], chen_standard_minutes=TAU)


def at_reference(pool, ch):
    return cells(pool, [dict(price=REF[0], share=REF[1], changes=ch)])[0]


def bisect(f, lo, hi, target, steps, increasing=True):
    """-> (x, f(x)) closest to target among the evaluated points."""
    best = None
    for _ in range(steps):
        x = 0.5 * (lo + hi)
        value = f(x)
        if best is None or abs(value - target) < abs(best[1] - target):
            best = (x, value)
        if (value < target) == increasing:
            lo = x
        else:
            hi = x
    return best


def calibrate(pool, window, inertia=False, iterations=3):
    """Alternate: c (driver online rate) then mu (passenger entry rate), both at beta = 0."""
    current = at_reference(pool, {})
    target_entry = current["entry"]
    c, mu, log = 0.0, 0.278, []
    for it in range(iterations):
        c, online = bisect(lambda x: at_reference(pool, changes(x, mu, 0.0, 0.0, window, inertia))["online"],
                           -4.0, 8.0, TARGET_ONLINE, 12)
        mu, entry = bisect(lambda x: at_reference(pool, changes(c, x, 0.0, 0.0, window, inertia))["entry"],
                           -1.0, 2.0, target_entry, 11)
        row = at_reference(pool, changes(c, mu, 0.0, 0.0, window, inertia))
        log.append(dict(iteration=it + 1, c=c, mu=mu, online=row["online"], entry=row["entry"], profit=row["profit"]))
        print(json.dumps(log[-1]), flush=True)
        if abs(row["online"] - TARGET_ONLINE) < 0.005 and abs(row["entry"] - target_entry) < 0.005:
            break
    return dict(c=c, mu=mu, online=log[-1]["online"], entry=log[-1]["entry"], profit=log[-1]["profit"], log=log,
                target_online=TARGET_ONLINE, target_entry=target_entry, current_model=current)


def main():
    global MARKET
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["calibrate", "grid"])
    ap.add_argument("--dir", required=True)
    ap.add_argument("--points", default=",".join(POINTS))
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    out = Path(a.dir).resolve()
    MARKET = s1_market.load(out / "scratch" / (a.part + "_" + a.points.split(",")[0]))
    MARKET["fare"], _ = chen.standard_order(MARKET["td"], MARKET["tt"], np.asarray(MARKET["train_rates"][-1440:]))
    with Pool(a.workers) as pool:          # forked after MARKET is complete
        if a.part == "calibrate":
            reserve = chen.reservation(MARKET["vp"], 0.75, TAU, MARKET["fare"])
            main_cal = calibrate(pool, WINDOW)
            mu = main_cal["mu"]
            sd_c = math.exp(mu + SIGMA ** 2 / 2) * math.sqrt(math.exp(SIGMA ** 2) - 1)
            sd_p = float(np.std(reserve))
            result = dict(tau=TAU, window=WINDOW, sigma=SIGMA, seeds=list(SEEDS), standard_fare=MARKET["fare"],
                          reservation=dict(min=float(reserve.min()), mean=float(reserve.mean()), max=float(reserve.max()), sd=sd_p),
                          sd_c=sd_c, sd_p=sd_p, kappa_delta=float(MARKET["args"].driver_kappa_delta), main=main_cal,
                          beta={name: dict(k=k, beta_c=k * sd_c, beta_p=k * sd_p) for name, k in LEVELS.items()},
                          inertia_same_constant=at_reference(pool, changes(main_cal["c"], mu, 0.0, 0.0, WINDOW, True)),
                          instant_same_constant=at_reference(pool, changes(main_cal["c"], mu, 0.0, 0.0, 1)),
                          instant_recalibrated=calibrate(pool, 1))
            (out / "calibrate.json").write_text(json.dumps(result, indent=1))
            print("done")
            return
        cal = json.loads((out / "calibrate.json").read_text())
        for name in a.points.split(","):
            kc, kp = POINTS[name]
            beta_c, beta_p = kc * cal["sd_c"], kp * cal["sd_p"]
            base = cal["instant_recalibrated"] if name == "rational_instant" else cal["main"]
            ch = changes(base["c"], base["mu"], beta_c, beta_p, 1 if name == "rational_instant" else WINDOW,
                         name.endswith("inertia"))
            seen = {}

            def run(pairs, kind):
                new = []
                for p, s in pairs:
                    key = (round(p, 4), round(s, 4))
                    if key not in seen:
                        seen[key] = None
                        new.append(dict(price=key[0], share=key[1], kind=kind, changes=ch))
                for row in cells(pool, new):
                    seen[(row["price"], row["share"])] = row

            run([(p, s) for p in PRICES for s in SHARES], "grid")
            # one-sided: driver pay of a standard order fixed at the reward multiplier 1 (share = 0.75 / price)
            run([(p, 0.75 / p) for p in tuple(round(1.0 + 0.25 * i, 3) for i in range(17))], "onesided")

            def best(rows):
                return max(rows, key=lambda r: r["profit"])

            def one_sided_rows():
                return [r for r in seen.values() if abs(r["share"] - 0.75 / r["price"]) < 1e-3]

            # refine: price step 0.05, share step 0.025 around the best point, re-centred until it stops moving
            for _ in range(4):
                top = best(seen.values())
                run([(p, s) for p in (top["price"] + 0.05 * i for i in range(-5, 6)) if 0.5 <= p <= 5.0
                     for s in (top["share"] + 0.025 * j for j in range(-3, 4)) if 0.05 - 1e-9 <= s <= 0.75 + 1e-9], "fine")
                if best(seen.values()) is top:
                    break
            top1 = best(one_sided_rows())
            run([(p, 0.75 / p) for p in (top1["price"] + 0.025 * i for i in range(-4, 5)) if p >= 1.0], "onesided")
            for share in FIXED_SHARES:
                at = best([r for r in seen.values() if abs(r["share"] - share) < 1e-3])
                run([(p, share) for p in (at["price"] + 0.05 * i for i in range(-4, 5)) if 0.5 <= p <= 5.0], "fixed")
            fixed = {str(s): best([r for r in seen.values() if abs(r["share"] - s) < 1e-3]) for s in FIXED_SHARES}
            result = dict(point=name, beta_c=beta_c, beta_p=beta_p, c=base["c"], mu=base["mu"], two_sided=best(seen.values()),
                          one_sided=best(one_sided_rows()), fixed_share=fixed, rows=list(seen.values()))
            (out / "grid_{}.json".format(name)).write_text(json.dumps(result))
            t, o = result["two_sided"], result["one_sided"]
            print(name, "two", t["price"], t["share"], round(t["profit"]), "one", o["price"], round(o["profit"]),
                  "online", round(t["online"], 3), flush=True)


if __name__ == "__main__":
    main()
