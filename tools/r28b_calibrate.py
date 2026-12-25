#!/usr/bin/env python
"""Round 28b: lock the calibre of the Chen-style model (tau fixed, participation constant and valuation location
calibrated once under full rationality, beta levels on a pre-set utility scale), then check four points.

  python tools/r28b_calibrate.py --part calibrate --dir <out>            -> calibrate.json
  python tools/r28b_calibrate.py --part supply --dir <out>               -> calibrate.json (round 28c: c and the
      reservation scale lambda fitted to the current model's online rate at shares 0.15 / 0.30 / 0.55, seeds 301-305)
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
CACHE = None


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


def simulate_jobs(pool, flat):
    """pool.map(day) with an optional on-disk cache (CACHE = path), so that an interrupted search resumes."""
    if CACHE is None:
        return pool.map(day, flat, chunksize=1)
    keys = [json.dumps([job["seed"], job["price"], job["share"], job["changes"]], sort_keys=True) for job in flat]
    known = {}
    if CACHE.exists():
        for line in CACHE.read_text().splitlines():
            key, value = json.loads(line)
            known[key] = value
    todo = [(k, job) for k, job in zip(keys, flat) if k not in known]
    with CACHE.open("a") as handle:
        for start in range(0, len(todo), 140):
            part = todo[start:start + 140]
            for (k, _), value in zip(part, pool.map(day, [job for _, job in part], chunksize=1)):
                known[k] = value
                handle.write(json.dumps([k, value]) + "\n")
            handle.flush()
    return [known[k] for k in keys]


def cells(pool, jobs):
    flat = [dict(cell, seed=seed) for cell in jobs for seed in SEEDS]
    results = simulate_jobs(pool, flat)
    out = []
    for i, cell in enumerate(jobs):
        days = results[i * len(SEEDS):(i + 1) * len(SEEDS)]
        row = {k: v for k, v in cell.items() if k != "changes"}
        for key in ("profit", "orders", "online", "entry"):
            row[key] = float(np.mean([d[key] for d in days]))
        row["profit_sd"] = float(np.std([d["profit"] for d in days], ddof=1)) if len(days) > 1 else 0.0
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


SUPPLY_SHARES = (0.15, 0.30, 0.55)
SUPPLY_TARGETS = (0.304, 0.451, 0.643)          # current model, price 1.425 (round 28b diag_supply.json)
CAL_SEEDS = tuple(range(301, 306))


def supply_loss(rows):
    return sum((r["online"] - t) ** 2 for r, t in zip(rows, SUPPLY_TARGETS))


def fit_supply(pool, mu, lams, cs):
    """Least squares over a (lambda, c) grid at beta = 0 -> (loss, lambda, c, online rates, best on the grid edge)."""
    global TAU
    jobs = []
    for lam in lams:
        for c in cs:
            TAU = float(lam)
            ch = changes(float(c), mu, 0.0, 0.0)
            jobs += [dict(price=REF[0], share=s, lam=float(lam), c=float(c), changes=ch) for s in SUPPLY_SHARES]
    rows = cells(pool, jobs)
    triples = [rows[i:i + 3] for i in range(0, len(rows), 3)]
    index = min(range(len(triples)), key=lambda i: supply_loss(triples[i]))
    i, j = divmod(index, len(cs))
    best = triples[index]
    edge = i in (0, len(lams) - 1) or j in (0, len(cs) - 1)
    return supply_loss(best), best[0]["lam"], best[0]["c"], [r["online"] for r in best], edge


def calibrate_supply(pool):
    """Global (lambda, c) scan, refinement re-centred while the best point is on the edge, then mu (entry rate at
    share 0.30); repeated until mu stops moving."""
    global TAU, SEEDS
    SEEDS = CAL_SEEDS
    current = [at_reference_share(pool, {}, s) for s in SUPPLY_SHARES]
    target_entry = current[1]["entry"]
    mu, log = 0.2574078125, []
    for it in range(3):
        if it == 0:                         # global scan once; later iterations only follow mu
            loss, lam, c, online, edge = fit_supply(pool, mu, np.geomspace(0.05, 0.8, 17), np.linspace(-0.2, 0.4, 21))
            print(json.dumps(dict(stage="scan", it=it + 1, loss=loss, lam=lam, c=c, online=online, edge=edge)), flush=True)
            spans = ((1.18, 0.03), (1.06, 0.01), (1.02, 0.003))
        else:
            loss, spans = float("inf"), ((1.12, 0.02), (1.04, 0.007), (1.015, 0.003))
        for span_l, span_c in spans:
            for _ in range(6):
                l2, lam2, c2, online2, edge = fit_supply(pool, mu, lam * np.geomspace(1 / span_l, span_l, 7),
                                                         c + np.linspace(-span_c, span_c, 7))
                moved = l2 < loss - 1e-9
                if moved:
                    loss, lam, c, online = l2, lam2, c2, online2
                if not (moved and edge):
                    break
            print(json.dumps(dict(stage="refine", it=it + 1, loss=loss, lam=lam, c=c, online=online)), flush=True)
        TAU = lam
        previous = mu
        mu, _ = bisect(lambda x: at_reference(pool, changes(c, x, 0.0, 0.0))["entry"], mu - 0.15, mu + 0.15, target_entry, 9)
        rows = [at_reference_share(pool, changes(c, mu, 0.0, 0.0), s) for s in SUPPLY_SHARES]
        log.append(dict(iteration=it + 1, lam=lam, c=c, mu=mu, online=[r["online"] for r in rows], entry=rows[1]["entry"]))
        print(json.dumps(log[-1]), flush=True)
        if abs(mu - previous) < 0.005:
            break
    last = log[-1]
    return dict(lam=last["lam"], c=last["c"], mu=last["mu"], online=last["online"], entry=last["entry"], log=log,
                shares=list(SUPPLY_SHARES), targets=list(SUPPLY_TARGETS), target_entry=target_entry,
                residuals=[o - t for o, t in zip(last["online"], SUPPLY_TARGETS)],
                current_model_on_calibration_seeds=[dict(share=r["share"], online=r["online"], entry=r["entry"]) for r in current],
                seeds=list(CAL_SEEDS))


def at_reference_share(pool, ch, share):
    return cells(pool, [dict(price=REF[0], share=share, changes=ch)])[0]


def main():
    global MARKET, TAU, CACHE
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["calibrate", "supply", "grid"])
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
        if a.part == "supply":
            CACHE = out / "supply_cache.jsonl"
            fit = calibrate_supply(pool)
            lam, mu = fit["lam"], fit["mu"]
            reserve = chen.reservation(MARKET["vp"], 0.75, lam, MARKET["fare"])
            sd_c = math.exp(mu + SIGMA ** 2 / 2) * math.sqrt(math.exp(SIGMA ** 2) - 1)
            sd_p = float(np.std(reserve))
            result = dict(tau=lam, window=WINDOW, sigma=SIGMA, standard_fare=MARKET["fare"], sd_c=sd_c, sd_p=sd_p,
                          reservation=dict(min=float(reserve.min()), mean=float(reserve.mean()), max=float(reserve.max()), sd=sd_p),
                          drivers_with_b_below_c=int((reserve < fit["c"]).sum()), main=fit,
                          beta={name: dict(k=k, beta_c=k * sd_c, beta_p=k * sd_p) for name, k in LEVELS.items()})
            (out / "calibrate.json").write_text(json.dumps(result, indent=1))
            print("done")
            return
        cal = json.loads((out / "calibrate.json").read_text())
        TAU = cal["tau"]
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
            top = best(seen.values())                     # online response to one share step at the optimal price
            run([(top["price"], top["share"] + d) for d in (-0.05, 0.05) if top["share"] + d >= 0.05 - 1e-9], "step")
            result = dict(point=name, beta_c=beta_c, beta_p=beta_p, c=base["c"], mu=base["mu"], two_sided=best(seen.values()),
                          one_sided=best(one_sided_rows()), fixed_share=fixed, rows=list(seen.values()),
                          share_step={str(d): seen[(top["price"], round(top["share"] + d, 4))]["online"] - top["online"]
                                      for d in (-0.05, 0.05) if (top["price"], round(top["share"] + d, 4)) in seen})
            (out / "grid_{}.json".format(name)).write_text(json.dumps(result))
            t, o = result["two_sided"], result["one_sided"]
            print(name, "two", t["price"], t["share"], round(t["profit"]), "one", o["price"], round(o["profit"]),
                  "online", round(t["online"], 3), flush=True)


if __name__ == "__main__":
    main()
