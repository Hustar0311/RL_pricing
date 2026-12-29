#!/usr/bin/env python
"""Round 36: does the solver's error change the conclusions?  Pooled-fit fork search, a day-profit reference plan and the
corrected 60-minute condition.  Method, criteria and seeds: artifacts/v2_runs/r36/R36_PLAN.md.  Every part is resumable.

  --part a0                                   scoring noise of the round-35 forward plan (8 new seeds)
  --part known                                the search step on known answers (round-33 tests; the two-period model is a diagnostic)
  --part gate                                 the two-dimensional gate of the supplement
  --part run --cond A|B|C1|C2 --behaviour rational|both_mid     searches, D_day, self-check and evaluation of one condition"""
import argparse
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r29  # noqa: E402
import r34  # noqa: E402
import r35  # noqa: E402
import two_stage as ts  # noqa: E402

RUNS = r29.ROOT.parent / "artifacts" / "v2_runs"
SCENARIOS = r29.ROOT.parent / "scenarios"
BEHAVIOURS = r34.BEHAVIOURS
STARTS = tuple(range(0, 1440, 30))
SHIFT = {1: (0.0, 0.0), 2: (0.20, -0.06), 3: (-0.20, 0.06)}      # start of repeat 1-3 relative to the all-day plan
# window = short horizon = driver decision period; replace = minutes a candidate is held in the fork
CONDS = dict(
    A=dict(market="r32_g16", window=30, replace=30, rule="pooled", short=(1, 2, 3), forward=(1, 2, 3), dday=(1, 2, 3)),
    B=dict(market=None, window=30, replace=30, rule="pooled", short=(1, 2), forward=(), dday=(1, 2)),
    C1=dict(market=None, window=60, replace=30, rule="single", short=(1, 2), forward=(), dday=()),
    C2=dict(market=None, window=60, replace=60, rule="pooled", short=(1, 2), forward=(), dday=(1,)))
ITERATIONS = dict(short=12, forward=12)
SEARCH_DAYS = 32          # per search iteration: the first 16 seeds fork at the whole hours, the last 16 at the half hours
DDAY_GROUPS, DDAY_DAYS = 8, 8                                  # steps 1 and 2: plan i uses day group i % 8
EVAL_BASE = dict(A=30001, B=31001, C1=32001, C2=33001)
EVAL_DAYS = 600
# every search and every D_day repeat gets its own seed block
SEARCHES = [(c, b, kind, rep) for c, v in CONDS.items() for b in BEHAVIOURS for kind in ("short", "forward")
            for rep in v[kind]]
DDAYS = [(c, b, rep) for c, v in CONDS.items() for b in BEHAVIOURS for rep in v["dday"]]
C2_CONSTANT_SEEDS = tuple(range(10500, 10516))
NOISE_SEEDS = tuple(range(10600, 10608))
SELF_SEEDS = tuple(range(10700, 10732))


def search_seeds(cond, b, kind, rep):
    first = 12000 + SEARCH_DAYS * SEARCHES.index((cond, b, kind, rep))
    return tuple(range(first, first + SEARCH_DAYS))


def search_starts(n):
    """Starts of seed number n of one iteration."""
    return STARTS[0::2] if n < SEARCH_DAYS // 2 else STARTS[1::2]


def seed_statistics(results):
    """results of the SEARCH_DAYS forks in seed order -> (mean [periods, candidates], standard error with the two halves of
    the seeds, which fork at different starts, as strata)."""
    half = SEARCH_DAYS // 2
    parts = [by_period(np.stack([r[0] for r in results[i * half:(i + 1) * half]]), search_starts(i * half)) for i in (0, 1)]
    mean = (parts[0].mean(0) + parts[1].mean(0)) / 2
    se = np.sqrt(sum(p.var(0, ddof=1) / half for p in parts)) / 2
    return mean, se


# ---------------------------------------------------------------- fork
def fork(job):
    """One seed: run the plan; at each start hold each candidate for job["replace"] minutes, then follow the plan again.
    -> (profit of the H minutes minus the unchanged plan [starts, candidates], unchanged profit of the first 30 [starts])."""
    theta, H, starts, replace = job["theta"], job["H"], job["starts"], job["replace"]
    warm, day = r34.demand("single", job["seed"], job["it"])
    ch = r29.changes(job["b"], False)
    plan = r34.Plan(dict(theta=theta), 2)
    env, rs, matcher = r34.warmed(job["seed"], ch, plan, warm)
    wanted, saved, base = set(starts), {}, np.zeros(max(starts) + H)
    for t in range(len(base)):
        if t in wanted:
            saved[t] = r29.clone(env, rs)
        base[t] = r29.minute(env, rs, matcher, day[t], *r29.action(theta, t))
    out = np.zeros((len(starts), len(job["candidates"][0])))
    for i, t0 in enumerate(starts):
        env0, rs0, state0 = saved[t0]
        now = r29.action(theta, t0)
        for c, (price, share) in enumerate(job["candidates"][t0 // 360]):
            if (price, share) == tuple(now):
                continue
            env1, rs1, _ = r29.clone(env0, rs0)
            np.random.set_state(state0)
            profit = sum(r29.minute(env1, rs1, matcher, day[t], *((price, share) if t < t0 + replace else r29.action(theta, t)))
                         for t in range(t0, t0 + H))
            out[i, c] = profit - base[t0:t0 + H].sum()
    return out, np.array([base[t0:t0 + 30].sum() for t0 in starts])


def by_period(scores, starts):
    """[seeds, starts, candidates] -> [seeds, periods, candidates]."""
    period = np.array([t // 360 for t in starts])
    return np.stack([scores[:, period == k].mean(1) for k in range(4)], 1)


# ---------------------------------------------------------------- the pooled step
def pooled_step(history, theta):
    """history: [(candidates [4][n], mean score [4][n])] of the iterations so far.  Per period one quadratic in
    (price, share) on every scored point inside the current candidate box, one intercept per iteration ->
    (step per period to the maximum inside the box, coefficients)."""
    lo, hi = r29.PRICE_BOUNDS[2]
    steps, coefs = [], []
    for k in range(4):
        p, s = theta[0][k], theta[1][k]
        rows = []
        for j, (cands, mean) in enumerate(history):
            for (price, share), y in zip(cands[k], mean[k]):
                if abs(price - p) <= 0.30 + 1e-9 and abs(share - s) <= 0.10 + 1e-9:
                    rows.append((j, price - p, share - s, y))
        used = sorted({r[0] for r in rows})
        X = np.array([[float(r[0] == j) for j in used] + [r[1], r[1] ** 2, r[2], r[2] ** 2, r[1] * r[2]] for r in rows])
        coef = np.linalg.lstsq(X, np.array([r[3] for r in rows]), rcond=None)[0][len(used):]
        x = np.linspace(max(-0.30, lo - p), min(0.30, hi - p), 121)
        y = np.linspace(max(-0.10, r29.FLOOR - s), min(0.10, r29.CEILING - s), 81)
        X1, Y1 = np.meshgrid(x, y, indexing="ij")
        value = coef[0] * X1 + coef[1] * X1 ** 2 + coef[2] * Y1 + coef[3] * Y1 ** 2 + coef[4] * X1 * Y1
        i, j = np.unravel_index(np.argmax(value), value.shape)
        steps.append((float(X1[i, j]), float(Y1[i, j])))
        coefs.append(coef.tolist())
    return steps, coefs


def start_theta(constant, rep):
    dp, ds = SHIFT[rep]
    p = float(np.clip(constant[0][0] + dp, *r29.PRICE_BOUNDS[2]))
    s = float(np.clip(constant[1][0] + ds, r29.FLOOR, r29.CEILING))
    return [[p] * 4, [s] * 4]


def search(pool, out, cond, b, kind, rep, constant, deadline):
    c = CONDS[cond]
    H = c["window"] if kind == "short" else 240
    path = out / "search" / "{}_{}_{}.json".format(b, kind, rep)
    data = json.loads(path.read_text()) if path.exists() else dict(H=H, rule=c["rule"], iterations=[])
    seeds = search_seeds(cond, b, kind, rep)
    its = data["iterations"]
    theta = its[-1]["after"] if its else start_theta(constant, rep)
    while len(its) < ITERATIONS[kind]:
        if time.time() > deadline:
            return False
        t0 = time.time()
        cands = r29.candidates_of(theta, 2)
        results = pool.map(fork, [dict(seed=s, it=len(its) + 1, b=b, H=H, replace=c["replace"], starts=search_starts(n),
                                       theta=theta, candidates=cands) for n, s in enumerate(seeds)], chunksize=1)
        mean, se = seed_statistics(results)
        record = dict(before=theta, candidates=cands, mean=mean.tolist(), se=se.tolist())
        if c["rule"] == "pooled":
            steps, record["coef"] = pooled_step([(r["candidates"], r["mean"]) for r in its] + [(cands, mean)], theta)
        else:                                                     # C1: the round-34 update, only the starts changed
            steps = r29.best_step(theta, 2, cands, mean)
        theta = r29.moved(theta, 2, steps)
        record.update(steps=steps, after=theta, seconds=time.time() - t0)
        its.append(record)
        path.write_text(json.dumps(data))
        print(cond, b, kind, rep, len(its), "price", [round(x, 3) for x in theta[0]], "share", [round(x, 3) for x in theta[1]],
              round(record["seconds"]), "s", flush=True)
    data["final"] = (its[-1]["after"] if c["rule"] == "pooled" else np.mean([r["after"] for r in its[-3:]], axis=0).tolist())
    path.write_text(json.dumps(data))
    return True


def dday_first(n):
    """Seed block of one D_day repeat: +0..63 step 1, +64..127 step 2, +128..427 confirmation."""
    return 40000 + 1000 * n


# ---------------------------------------------------------------- D_day: the best four-period plan for the whole day
def profits(pool, b, plans, seeds, warm):
    """-> [plans, days] profit of the measured day after a warm-up day with the all-day plan."""
    jobs = [dict(kind="single", b=b, sides=2, seed=s, spec=dict(theta=t), warm=warm) for t in plans for s in seeds]
    values = [r["profit"] for r in pool.map(r34.day_job, jobs, chunksize=1)]
    return np.array(values).reshape(len(plans), len(seeds))


def day_jobs(plans, days):
    """[(plan number or -1 for the all-day plan, day)]: plan i on its day group, the all-day plan on all days."""
    groups = [list(days[g * DDAY_DAYS:(g + 1) * DDAY_DAYS]) for g in range(DDAY_GROUPS)]
    return [(-1, d) for d in days] + [(i, d) for i in range(len(plans)) for d in groups[i % DDAY_GROUPS]]


def paired_differences(pool, b, plans, days, constant):
    """Per plan the mean over its days of (profit - profit of the all-day plan on the same day)."""
    todo = day_jobs(plans, days)
    values = [r["profit"] for r in pool.map(r34.day_job, [dict(kind="single", b=b, sides=2, seed=d, warm=constant,
                                                              spec=dict(theta=constant if i < 0 else plans[i]))
                                                         for i, d in todo], chunksize=1)]
    base = {d: v for (i, d), v in zip(todo, values) if i < 0}
    total = np.zeros(len(plans))
    for (i, d), v in zip(todo, values):
        if i >= 0:
            total[i] += v - base[d]
    return total / DDAY_DAYS


def design(plans, centre, adjacent=False):
    """plans [n, 2, 4] -> intercept, per period (p, s, p^2, s^2, ps), optionally the products with the next period."""
    d = np.asarray(plans) - np.asarray(centre)
    p, s = d[:, 0], d[:, 1]
    cols = [np.ones(len(d))]
    for k in range(4):
        cols += [p[:, k], s[:, k], p[:, k] ** 2, s[:, k] ** 2, p[:, k] * s[:, k]]
    if adjacent:
        for k in range(4):
            j = (k + 1) % 4
            cols += [p[:, k] * p[:, j], s[:, k] * s[:, j], p[:, k] * s[:, j], s[:, k] * p[:, j]]
    return np.stack(cols, 1)


def surface_maximum(plans, y, centre, half):
    coef = np.linalg.lstsq(design(plans, centre), y, rcond=None)[0]
    lo, hi = r29.PRICE_BOUNDS[2]
    best = [[0.0] * 4, [0.0] * 4]
    for k in range(4):
        p0, s0 = centre[0][k], centre[1][k]
        x = np.linspace(max(-half[0], lo - p0), min(half[0], hi - p0), 201)
        z = np.linspace(max(-half[1], r29.FLOOR - s0), min(half[1], r29.CEILING - s0), 161)
        X, Z = np.meshgrid(x, z, indexing="ij")
        a, b, c, d, e = coef[1 + 5 * k:6 + 5 * k]
        value = a * X + b * Z + c * X ** 2 + d * Z ** 2 + e * X * Z
        i, j = np.unravel_index(np.argmax(value), value.shape)
        best[0][k], best[1][k] = float(p0 + X[i, j]), float(s0 + Z[i, j])
    return best


def held_out(plans, y, centre):
    """8-fold error of the additive surface and of the one with adjacent-period products."""
    out = {}
    for name, adjacent in (("additive", False), ("adjacent", True)):
        X, error = design(plans, centre, adjacent), np.zeros(len(y))
        for f in range(8):
            test = (np.arange(len(y)) // DDAY_GROUPS) % 8 == f        # a fold mixes the day groups
            coef = np.linalg.lstsq(X[~test], y[~test], rcond=None)[0]
            error[test] = X[test] @ coef - y[test]
        out[name] = float(np.sqrt((error ** 2).mean()))
    return out


def dday(pool, out, cond, b, rep, constant, forward, deadline):
    path = out / "dday" / "{}_{}.json".format(b, rep)
    data = json.loads(path.read_text()) if path.exists() else {}
    n = DDAYS.index((cond, b, rep))
    first = dday_first(n)
    centre, half = constant, (0.25, 0.08)
    for step, count, offset in (("step1", 128, 0), ("step2", 256, 64)):
        if step not in data:
            if time.time() > deadline:
                return False
            if step == "step2":
                centre, half = data["step1"]["maximum"], (0.125, 0.04)
            rng = np.random.default_rng([36, n, int(step[-1])])
            plans = np.asarray(centre)[None] + rng.uniform(-1, 1, (count, 2, 4)) * np.array(half)[None, :, None]
            plans[:, 0] = np.clip(plans[:, 0], *r29.PRICE_BOUNDS[2])
            plans[:, 1] = np.clip(plans[:, 1], r29.FLOOR, r29.CEILING)
            y = paired_differences(pool, b, plans.tolist(), range(first + offset, first + offset + DDAY_GROUPS * DDAY_DAYS),
                                   constant)
            data[step] = dict(centre=centre, half=half, plans=plans.tolist(), y=y.tolist(),
                              maximum=surface_maximum(plans, y, centre, half), held_out=held_out(plans, y, centre))
            path.write_text(json.dumps(data))
            print(cond, b, "dday", rep, step, "held out", data[step]["held_out"], flush=True)
    if "chosen" not in data:
        if time.time() > deadline:
            return False
        names = ["constant", "step1", "step2", "forward"]
        plans = [constant, data["step1"]["maximum"], data["step2"]["maximum"], forward]
        values = profits(pool, b, plans, range(first + 128, first + 428), constant)
        means = values.mean(1)
        data["confirm"] = {n_: dict(theta=t, mean=float(m)) for n_, t, m in zip(names, plans, means)}
        data["chosen"] = names[int(np.argmax(means))]
        data["final"] = data["confirm"][data["chosen"]]["theta"]
        path.write_text(json.dumps(data))
        print(cond, b, "dday", rep, "chosen", data["chosen"], {k: round(v["mean"]) for k, v in data["confirm"].items()},
              flush=True)
    return True


# ---------------------------------------------------------------- A4: can the short-sighted plan still improve itself?
def self_check(pool, out, cond, b, rep, deadline):
    path = out / "self" / "{}_{}.npz".format(b, rep)
    if path.exists():
        return True
    if time.time() > deadline:
        return False
    theta = json.loads((out / "search" / "{}_short_{}.json".format(b, rep)).read_text())["final"]
    cands = [[(theta[0][k], theta[1][k]) if dp == 0 and ds == 0 else
              (float(np.clip(theta[0][k] + dp / 2, *r29.PRICE_BOUNDS[2])),
               float(np.clip(theta[1][k] + ds / 2, r29.FLOOR, r29.CEILING))) for dp, ds in r29.CANDIDATES[2]] for k in range(4)]
    results = pool.map(fork, [dict(seed=s, it=99, b=b, H=CONDS[cond]["window"], replace=30, starts=STARTS, theta=theta,
                                   candidates=cands) for s in SELF_SEEDS], chunksize=1)
    np.savez_compressed(path, scores=by_period(np.stack([r[0] for r in results]), STARTS),
                        base=np.stack([r[1] for r in results]), theta=np.array(theta), candidates=np.array(cands))
    print(cond, b, "self check", rep, flush=True)
    return True


# ---------------------------------------------------------------- one condition
def setup(cond, out):
    c = CONDS[cond]
    r29.load_market(out / "scratch" / "market", str(SCENARIOS / c["market"]) if c["market"] else None)
    if c["window"] != 30:
        r29.OVERRIDE.update(chen_ratio_window=c["window"], driver_decision_period=c["window"])
    if cond == "C2":
        r29.OVERRIDE.update(driver_phase_spread=True)


def constant_of(cond, b, out):
    if cond == "A":
        return r34.constant_of(RUNS / "r35" / "g16", "single", b, 2)
    if cond == "B":
        return r34.constant_of(RUNS / "r34", "single", b, 2)
    return r34.constant_of(RUNS / "r35" / "w60" if cond == "C1" else out, "single", b, 2)


def earlier(cond, b):
    """The plans of the earlier round for this condition: {name: theta}."""
    if cond == "B":
        return {"old_short": r34.period_plan(RUNS / "r34", "single", b, 2, 30)[0],
                "old_forward": r34.period_plan(RUNS / "r34", "single", b, 2, 240)[0]}
    name, window = ("g16", 30) if cond == "A" else ("w60", 60)
    read = lambda H: json.loads((RUNS / "r35" / name / "search" / "single_{}_2_{}_constant.json".format(b, H)).read_text())["final"]
    return {"old_short": read(window), "old_forward": read(240)}


def run(a, folder):
    cond, b, c = a.cond, a.behaviour, CONDS[a.cond]
    out = folder / cond
    for sub in ("search", "dday", "self", "constant", "scratch"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    setup(cond, out)
    deadline, t0 = time.time() + a.budget, time.time()
    with Pool(a.workers) as pool:
        if cond == "C2":
            r34.SEARCH_SEEDS = C2_CONSTANT_SEEDS
            old = r34.constant_of(RUNS / "r35" / "w60", "single", b, 2)
            base = r34.constant_of(RUNS / "r34", "single", b, 2)
            for start, t in (("old", old), ("base", base)):
                r34.constant_search(pool, out, "single", b, 2, start, t[0][0], t[1][0])
        constant = constant_of(cond, b, out)
        before = earlier(cond, b)
        tasks = [(search, (pool, out, cond, b, kind, rep, constant, deadline)) for kind in ("forward", "short")
                 for rep in c[kind]]
        tasks += [(dday, (pool, out, cond, b, rep, constant, before["old_forward"], deadline)) for rep in c["dday"]]
        with ThreadPoolExecutor(len(tasks)) as threads:
            done = list(threads.map(lambda t: t[0](*t[1]), tasks))
        print("searches done", done.count(True), "of", len(done), round(time.time() - t0), "s", flush=True)
        if cond == "A" and all(done):
            done += [self_check(pool, out, cond, b, rep, deadline) for rep in c["short"]]
        if not all(done):
            print("remaining", done.count(False), flush=True)
            return
        plans = {"constant": constant}
        if cond != "C2":
            plans.update(before)
        for kind in ("short", "forward"):
            for rep in c[kind]:
                plans["{}{}".format(kind, rep)] = json.loads((out / "search" / "{}_{}_{}.json".format(b, kind, rep)).read_text())["final"]
        for rep in c["dday"]:
            plans["dday{}".format(rep)] = json.loads((out / "dday" / "{}_{}.json".format(b, rep)).read_text())["final"]
        jobs = [dict(name=name, seed=s, kind="single", b=b, sides=2, spec=dict(theta=theta), warm=constant)
                for name, theta in plans.items() for s in range(EVAL_BASE[cond], EVAL_BASE[cond] + EVAL_DAYS)]
        (out / "plans_{}.json".format(b)).write_text(json.dumps(plans))
        print("remaining", r35.evaluate(pool, out / "eval_{}.json".format(b), jobs, 640, deadline), flush=True)
    print("total", round(time.time() - t0), "s", flush=True)


# ---------------------------------------------------------------- A0: scoring noise
def a0(a, folder):
    r29.load_market(folder / "scratch" / "a0", str(SCENARIOS / "r32_g16"))
    out = {}
    with Pool(a.workers) as pool:
        for b in BEHAVIOURS:
            for kind, H in (("forward", 240), ("short", 30)):
                theta = json.loads((RUNS / "r35" / "g16" / "search" / "single_{}_2_{}_constant.json".format(b, H)).read_text())["final"]
                cands = r29.candidates_of(theta, 2)
                results = pool.map(fork, [dict(seed=s, it=99, b=b, H=H, replace=30, starts=STARTS, theta=theta, candidates=cands)
                                          for s in NOISE_SEEDS], chunksize=1)
                scores = np.stack([r[0] for r in results])                   # [seeds, starts, candidates]
                period = np.array([t // 360 for t in STARTS])
                single = [float(np.median(scores[:, period == k][..., 1:].std((0, 1), ddof=1))) for k in range(4)]
                halves = by_period(scores[:, 0::2], STARTS[0::2])            # 6 starts per period, as in rounds 34/35
                se_old = halves[..., 1:].std(0, ddof=1) / math.sqrt(16)
                se_new = by_period(scores, STARTS)[..., 1:].std(0, ddof=1) / math.sqrt(16)
                out["{}|{}".format(b, kind)] = dict(single_fork_sd=single, se_96_forks=np.median(se_old, 1).tolist(),
                                                    se_192_forks=np.median(se_new, 1).tolist(),
                                                    spread_of_means=by_period(scores, STARTS).mean(0).std(1).tolist())
                print(b, kind, {k: [round(x) for x in v] for k, v in out["{}|{}".format(b, kind)].items()}, flush=True)
    (folder / "a0.json").write_text(json.dumps(out, indent=1))


# ---------------------------------------------------------------- the step on known answers
def path_of(value, theta, iterations, rule, noise=None):
    """value(price, share) -> the plan after the given iterations: "pooled" = final iterate, "single" = mean of last 3."""
    history, path = [], []
    for _ in range(iterations):
        cands = r29.candidates_of(theta, 2)
        scores = np.array([[value(p, s) for p, s in cands[k]] for k in range(4)])
        if noise is not None:
            scores = scores + noise[1].normal(0.0, noise[0], scores.shape)
        if rule == "pooled":
            history.append((cands, scores))
            steps = pooled_step(history, theta)[0]
        else:
            steps = r29.best_step(theta, 2, cands, scores)
        theta = r29.moved(theta, 2, steps)
        path.append(theta)
    return np.asarray(path[-1] if rule == "pooled" else np.mean(path[-3:], axis=0))


def reachable(distance, iterations, step, tolerance):
    """Exact target every time, half of at most the box per iteration: is the error within tolerance at the end?"""
    for _ in range(iterations):
        distance -= min(distance, 2 * step) / 2
    return distance <= tolerance


def functions():
    out = {"b{}".format(b): (lambda x, b=b: -1000 * x ** 2 + b * x, min(b / 2000, 1.0), "boundary" if b == 0 or b >= 2000 else "interior")
           for b in (0, 200, 500, 1000, 1500, 1800, 2000, 2500)}
    out["asymmetric"] = (lambda x: 3000 * x * np.exp(-x / 0.35), 0.35, "skewed")
    return out


def known_1d(noise_sd):
    """A2 of round 33 on the price axis (0.5-3.5) and the share axis (0.15-0.75); noise_sd: one value per single scoring."""
    out = []
    for axis, coordinate, (lo, hi), step, tolerance in (("price", 0, (0.5, 3.5), 0.15, 0.03),
                                                        ("share", 1, (0.15, 0.75), 0.05, 0.01)):
        for name, (f, best, shape) in functions().items():
            grid = f(np.linspace(0, 1, 2001))
            span = float(grid.max() - grid.min())
            value = lambda p, s: float(f(((s if coordinate else p) - lo) / (hi - lo)))
            for x0 in (0.1, 0.5, 0.9):
                v0 = lo + x0 * (hi - lo)
                theta = [[1.5] * 4, [v0] * 4] if coordinate else [[v0] * 4, [0.3] * 4]
                for n in (8, 12):
                    if not reachable(abs(x0 - best) * (hi - lo), n, step, tolerance):
                        continue
                    row = dict(axis=axis, function=name, shape=shape, start=x0, iterations=n)
                    for rule in ("pooled", "single"):
                        x = path_of(value, theta, n, rule)[coordinate]
                        row[rule + "_error"] = float(np.abs(x - (lo + best * (hi - lo))).max())
                    row["tolerance"] = tolerance
                    rng = np.random.default_rng([36, len(out)])
                    # same computing: "new" scores all 48 starts n times, "old" half of them 2n times (noise larger by sqrt 2)
                    for label, rule, count, sd in (("new", "pooled", n, noise_sd / math.sqrt(2)), ("old", "single", 2 * n, noise_sd)):
                        errors, losses = [], []
                        for _ in range(100):
                            x = path_of(value, theta, count, rule, (sd, rng))[coordinate]
                            errors.append(np.abs(x - (lo + best * (hi - lo))).max())
                            losses.append(float(f(best) - np.mean(f((x - lo) / (hi - lo)))))
                        row[label + "_noisy_error"] = float(np.median(errors))
                        row[label + "_noisy_loss"] = float(np.mean(losses))
                    out.append(row)
    return out


def known_two_period():
    """A4 of round 33: the two-period model, first period searched in simulator coordinates, against a fine grid of the same
    objective."""
    market, out = ts.DEFAULT, []
    lo, hi = r29.PRICE_BOUNDS[2]
    for beta in ((1.0, 0.25),):
        second = {}

        def later(n2, b):
            key = (round(n2, 9), b)
            if key not in second:
                second[key] = max(ts.period(market["lam"][1], n2, p, w, b[0], market)[0]
                                  for w in market["rewards"] for p in market["prices"])
            return second[key]

        def both(price, share, b):
            p = 4.0 + 10.0 * (price - lo) / (hi - lo)
            w = 3.0 + 7.0 * (share - 0.15) / 0.6
            profit, matched = ts.period(market["lam"][0], market["n1"], p, w, b[0], market)
            return profit, profit + later(ts.next_supply(market["n1"], matched, w, b[1], market), b)

        for label, b in (("fr", (0.0, 0.0)), ("br", beta)):
            for h, column in (("short", 0), ("forward", 1)):
                price = np.linspace(lo, hi, 301)
                share = np.linspace(r29.FLOOR, r29.CEILING, 121)
                grid = np.array([[both(x, y, b)[column] for y in share] for x in price])
                i, j = np.unravel_index(np.argmax(grid), grid.shape)
                for x0 in (0.1, 0.5, 0.9):
                    theta = [[lo + x0 * (hi - lo)] * 4, [0.15 + 0.6 * x0] * 4]
                    for n in (8, 12):
                        if not (reachable(abs(theta[0][0] - price[i]), n, 0.15, 0.03)
                                and reachable(abs(theta[1][0] - share[j]), n, 0.05, 0.01)):
                            continue
                        for rule in ("pooled", "single"):
                            final = path_of(lambda p, s: both(p, s, b)[column], theta, n, rule)
                            out.append(dict(behaviour=label, horizon=h, start=x0, iterations=n, rule=rule,
                                            price_error=float(np.abs(final[0] - price[i]).max()),
                                            share_error=float(np.abs(final[1] - share[j]).max()),
                                            loss=float(grid[i, j] - np.mean([both(p, s, b)[column] for p, s in zip(*final)])),
                                            optimum=[float(price[i]), float(share[j])], value=float(grid[i, j])))
    return out


GATE = dict(rational=((1.35, 0.306), 39150.0), both_mid=((1.6, 0.263), 49310.0))    # (p0, s0), all-day profit


def gate_score(p, s, p0, s0):
    x, y = (p - p0) / 0.25, (s - s0) / 0.08
    return -(850 * x ** 2 + 330 * y ** 2 + 250 * x * y) / 12


def known_2d(repeats=100):
    """The second gate: a smooth two-dimensional surface shaped like the real market, the three starts of A2, 12 rounds,
    candidate standard error 60."""
    out = []
    for n, (name, ((p0, s0), constant)) in enumerate(GATE.items()):
        value = lambda p, s: gate_score(p, s, p0, s0)
        day_loss = lambda theta: float(-12 * sum(value(p, s) for p, s in zip(*theta)))
        for rep in (1, 2, 3):
            theta = start_theta([[p0] * 4, [s0] * 4], rep)
            exact = day_loss(path_of(value, theta, ITERATIONS["forward"], "pooled"))
            rng = np.random.default_rng([36, 2, n, rep])
            row = dict(case=name, start=rep, noise_free_loss=exact, limit_noise_free=10.0, limit_noisy=0.005 * constant)
            for rule in ("pooled", "single"):
                losses = [day_loss(path_of(value, theta, ITERATIONS["forward"], rule, (60.0, rng))) for _ in range(repeats)]
                row[rule + "_noisy_loss"] = float(np.mean(losses))
            row["passed"] = row["noise_free_loss"] <= 10 and row["pooled_noisy_loss"] <= row["limit_noisy"]
            out.append(row)
    return out


def gate(a, folder):
    rows = known_2d()
    (folder / "gate2d.json").write_text(json.dumps(dict(rows=rows, passed=all(r["passed"] for r in rows)), indent=1))
    for r in rows:
        print(r["case"], "start", r["start"], "noise-free", round(r["noise_free_loss"], 2), "noisy new",
              round(r["pooled_noisy_loss"], 1), "old rule", round(r["single_noisy_loss"], 1), "limit", round(r["limit_noisy"]),
              "pass" if r["passed"] else "FAIL", flush=True)
    print("passed", all(r["passed"] for r in rows))


def known(a, folder):
    noise = json.loads((folder / "a0.json").read_text())
    sd = float(np.median([v["se_96_forks"] for k, v in noise.items() if k.endswith("forward")]))
    out = dict(noise_sd_old=sd, one_dimension=known_1d(sd), two_period=known_two_period())
    bad = [r for r in out["one_dimension"] if r["pooled_error"] > r["tolerance"] + 1e-9]
    bad2 = [r for r in out["two_period"] if r["rule"] == "pooled" and (r["price_error"] > 0.03 or r["share_error"] > 0.01)]
    out["passed"] = not bad and not bad2
    (folder / "known.json").write_text(json.dumps(out, indent=1))
    print("noise sd", round(sd), "1d cases", len(out["one_dimension"]), "failed", len(bad),
          "two-period cases", sum(r["rule"] == "pooled" for r in out["two_period"]), "failed", len(bad2), flush=True)
    for r in bad:
        print(" 1d", r["axis"], r["function"], r["start"], r["iterations"], round(r["pooled_error"], 4), "old rule",
              round(r["single_error"], 4))
    for r in bad2:
        print(" 2p", r["behaviour"], r["horizon"], r["start"], r["iterations"], "price", round(r["price_error"], 3), "share",
              round(r["share_error"], 3), "loss", round(r["loss"], 2), "of", round(r["value"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["a0", "known", "gate", "run"])
    ap.add_argument("--cond", choices=list(CONDS))
    ap.add_argument("--behaviour", choices=list(BEHAVIOURS))
    ap.add_argument("--dir", default=str(RUNS / "r36"))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--budget", type=float, default=1600, help="seconds after which no new iteration / batch starts")
    a = ap.parse_args()
    folder = Path(a.dir).resolve()
    (folder / "scratch").mkdir(parents=True, exist_ok=True)
    dict(a0=a0, known=known, gate=gate, run=run)[a.part](a, folder)


if __name__ == "__main__":
    main()
