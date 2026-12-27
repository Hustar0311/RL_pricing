#!/usr/bin/env python
"""Round 29: short-sighted (H = 30 min) against forward-looking (H = 240 min) pricing when ONLY the horizon differs.

A strategy is one (price, share) per 6-hour period, applied every 30 minutes (one-sided: price only, share = 0.75 / price).
One search iteration: simulate the current strategy (warm-up day + day), save the full state at half-hour starts, fork it,
replace that half-hour's action by a candidate, return to the strategy afterwards; score = profit of the H minutes from the
start.  Per period a quadratic in (dp, ds) is fitted to the scores (mean over starts and seeds) and the strategy moves half
way to its maximum inside the candidate box.  8 iterations, result = mean of the last 3.  No significance rule.

  python tools/r29.py --part a1|a2|a3|constant|search|joint|evaluate|report --dir artifacts/v2_runs/r29 [--tasks ...]
Every part writes its results to disk and skips what is already there."""
import argparse
import copy
import json
import math
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT))
import chen  # noqa: E402
import evaluation as ev  # noqa: E402
from sim import Environment  # noqa: E402

SEARCH_SEEDS = tuple(range(101, 117))
EVAL_SEEDS = tuple(range(1001, 1101))
EXTRA_SEEDS = tuple(range(1101, 1201))
BEHAVIOURS = dict(rational="rational", both_mid="both_mid", passenger_mid="passenger_mid_only", driver_mid="driver_mid_only",
                  both_low="both_low", both_high="both_high", pass_high="passenger_high_driver_low",       # round 30 C
                  driver_high="passenger_low_driver_high")
PRICE_BOUNDS = {1: (1.0, 3.5), 2: (0.5, 3.5)}
FLOOR, CEILING, DELTA = 0.15, 0.75, 0.75
ITERATIONS = 8
HORIZONS = (10, 30, 60, 120, 240)          # minutes a plan is scored over (10: round 31)
CANDIDATES = {
    2: [(0, 0), (-.15, 0), (.15, 0), (-.30, 0), (.30, 0), (0, -.05), (0, .05), (0, -.10), (0, .10),
        (-.15, -.05), (-.15, .05), (.15, -.05), (.15, .05)],
    1: [(0, 0), (-.15, 0), (.15, 0), (-.30, 0), (.30, 0)]}
CONSTANT_START = {(2, "rational"): (1.25, 0.30), (2, "both_mid"): (1.55, 0.25), (2, "passenger_mid"): (1.45, 0.30),
                  (2, "driver_mid"): (1.35, 0.25), (1, "rational"): (1.55, None), (1, "both_mid"): (1.725, None),
                  (1, "passenger_mid"): (1.65, None), (1, "driver_mid"): (1.6, None)}

MARKET = None
OVERRIDE = {}           # --override: argument values applied on top of the preset (sensitivity runs)
PRESET = json.loads((ROOT / "configs" / "behavior_chen_v2.json").read_text())


# symmetric low / high levels: the preset lists them only crosswise (round 30 C)
for _name, _c, _p in (("both_low", "passenger_low_driver_high", "passenger_high_driver_low"),
                      ("both_high", "passenger_high_driver_low", "passenger_low_driver_high")):
    PRESET["beta_points"][_name] = dict(chen_beta_c=PRESET["beta_points"][_c]["chen_beta_c"],
                                        chen_beta_p=PRESET["beta_points"][_p]["chen_beta_p"])


def load_market(folder, market=None):
    """market: scenario folder whose vp and demand replace those of the round-25 market (round 30); if it has its own
    distance / time matrices (round 32: larger grids) they replace those too."""
    global MARKET
    import s1_market
    MARKET = s1_market.load(folder)
    MARKET["config"] = s1_market.config
    if market:
        for key, name in (("vp", "vp"), ("train_rates", "dd_train"), ("test_rates", "dd_test"), ("td", "td"), ("tt", "tt")):
            if (Path(market) / (name + ".npy")).exists():
                MARKET[key] = np.load(Path(market) / (name + ".npy"))
        zones = MARKET["td"].shape[0]
        for key in ("td", "tt", "train_rates", "test_rates"):
            assert MARKET[key].shape[-2:] == (zones, zones), (key, MARKET[key].shape)
        MARKET["args"].num_zone = zones


def switch_cost():
    return PRESET["beta_points"]["both_mid"]["chen_beta_p"] * float(MARKET["args"].driver_kappa_delta) / 2.0


def changes(behaviour, inertia, **extra):
    """inertia: False, True (switching cost h) or "logit" (the old offset)."""
    out = dict(PRESET["args"], **PRESET["beta_points"][BEHAVIOURS[behaviour]])
    if inertia == "logit":
        out["chen_inertia"] = True
    elif inertia:
        out["chen_switch_cost"] = switch_cost()
    out.update(OVERRIDE)
    out.update(extra)
    return out


# ---------------------------------------------------------------- simulation, snapshot, fork
def make(seed, ch):
    np.random.seed(seed)
    env = ev.make_env(MARKET["td"], MARKET["tt"], MARKET["vp"], MARKET["config"](MARKET, seed, **ch))
    return env, np.random.RandomState(seed), ev.make_matcher(MARKET["tt"])


def rates():
    return np.asarray(MARKET["test_rates"][:1440]), np.asarray(MARKET["train_rates"][-1440:])


def clone(env, rs):
    """Independent copy of everything the simulation changes, including every random state."""
    new = object.__new__(Environment)
    for key, value in env.__dict__.items():
        if isinstance(value, np.ndarray):
            value = value.copy()
        elif isinstance(value, list):
            value = list(value)
        elif isinstance(value, deque):
            value = deque(value, maxlen=value.maxlen)
        elif isinstance(value, np.random.Generator):
            value = copy.deepcopy(value)
        elif isinstance(value, dict):
            value = dict(value)
        new.__dict__[key] = value
    new.veh_list = [copy.copy(v) for v in env.veh_list]
    new.veh_queue = [deque(new.veh_list[v.id] for v in q) for q in env.veh_queue]
    stream = np.random.RandomState()
    stream.set_state(rs.get_state())
    return new, stream, np.random.get_state()


def minute(env, rs, matcher, rate, price, share):
    """One minute exactly as evaluation.simulate runs it -> platform profit."""
    p = np.full(env.num_zone, price)
    comp = np.full(env.num_zone, share * (price / DELTA))
    _, sched = matcher(np.sum(env.pass_count, axis=(0, 2)), env.veh_count)
    potential = ev._round_fractional(rs, rate)
    result = env.step(ev._entry(env, rs, potential, p), sched, p, comp)
    return float(result[0] - result[1])


def action(theta, t):
    k = (t % 1440) // 360
    return theta[0][k], theta[1][k]


def warmed(seed, ch, theta):
    env, rs, matcher = make(seed, ch)
    warm = rates()[1]
    for t in range(1440):
        minute(env, rs, matcher, warm[t], *action(theta, t))
    return env, rs, matcher


def day_profit(job):
    """Profit of the measured day, after one warm-up day with the same plan."""
    env, rs, matcher = warmed(job["seed"], job["changes"], job["theta"])
    day = rates()[0]
    return sum(minute(env, rs, matcher, day[t], *action(job["theta"], t)) for t in range(1440))


def fork_scores(job):
    """-> array [starts, candidates, 2]: profit in the replaced half-hour and in the rest of the H minutes,
    both minus the unchanged strategy from the same state."""
    theta, H, starts, cands = job["theta"], job["H"], job["starts"], job["candidates"]
    env, rs, matcher = warmed(job["seed"], job["changes"], theta)
    day = rates()[0]
    wanted, saved, base = set(starts), {}, np.zeros(max(starts) + H)
    for t in range(len(base)):
        if t in wanted:
            saved[t] = clone(env, rs)
        base[t] = minute(env, rs, matcher, day[t % 1440], *action(theta, t))
    out = np.zeros((len(starts), len(cands[0]), 2))
    for i, t0 in enumerate(starts):
        env0, rs0, state0 = saved[t0]
        k = t0 // 360
        for c, (price, share) in enumerate(cands[k]):
            if (price, share) == (theta[0][k], theta[1][k]):
                continue                       # identical to the base trajectory
            env1, rs1, _ = clone(env0, rs0)
            np.random.set_state(state0)
            profit = np.array([minute(env1, rs1, matcher, day[t % 1440], *((price, share) if t < t0 + 30 else action(theta, t)))
                               for t in range(t0, t0 + H)])
            diff = profit - base[t0:t0 + H]
            out[i, c] = diff[:30].sum(), diff[30:].sum()
    return out


# ---------------------------------------------------------------- one search
def candidates_of(theta, sides):
    """Per period the list of (price, share) candidates, clipped to the bounds."""
    lo, hi = PRICE_BOUNDS[sides]
    out = []
    for p, s in zip(*theta):
        rows = []
        for dp, ds in CANDIDATES[sides]:
            price = float(np.clip(p + dp, lo, hi))
            share = DELTA / price if sides == 1 else float(np.clip(s + ds, FLOOR, CEILING))
            if dp == 0 and ds == 0:
                price, share = p, s
            rows.append((price, share))
        out.append(rows)
    return out


def best_step(theta, sides, cands, scores):
    """scores [periods, candidates] -> (dp, ds) per period: maximum of the fitted quadratic inside the box."""
    lo, hi = PRICE_BOUNDS[sides]
    steps = []
    for k in range(4):
        p, s = theta[0][k], theta[1][k]
        dp = np.array([c[0] - p for c in cands[k]])
        ds = np.array([c[1] - s for c in cands[k]])
        columns = [np.ones_like(dp), dp, dp ** 2] + ([ds, ds ** 2, dp * ds] if sides == 2 else [])
        coef = np.linalg.lstsq(np.stack(columns, 1), scores[k], rcond=None)[0]
        x = np.linspace(max(-0.30, lo - p), min(0.30, hi - p), 121)
        y = np.linspace(max(-0.10, FLOOR - s), min(0.10, CEILING - s), 81) if sides == 2 else np.zeros(1)
        X, Y = np.meshgrid(x, y, indexing="ij")
        value = coef[1] * X + coef[2] * X ** 2 + ((coef[3] * Y + coef[4] * Y ** 2 + coef[5] * X * Y) if sides == 2 else 0.0)
        i, j = np.unravel_index(np.argmax(value), value.shape)
        steps.append((float(X[i, j]), float(Y[i, j])))
    return steps


def moved(theta, sides, steps):
    price = [p + 0.5 * d[0] for p, d in zip(theta[0], steps)]
    share = [DELTA / p for p in price] if sides == 1 else [s + 0.5 * d[1] for s, d in zip(theta[1], steps)]
    return [price, share]


def parse(task):
    """behaviour:sides:inertia:H:start"""
    b, sides, inertia, H, start = task.split(":")
    return b, int(sides), bool(int(inertia)), int(H), start


def start_theta(folder, b, sides, inertia, start):
    constant = json.loads((folder / "constant" / "{}_{}_{}.json".format(b, sides, int(inertia))).read_text())
    p, s = constant["price"], constant["share"]
    if start == "low":
        p, s = (p + 0.3, DELTA / (p + 0.3)) if sides == 1 else (p, FLOOR)
    return [[p] * 4, [s] * 4]


def search(pool, folder, task, deadline):
    b, sides, inertia, H, start = parse(task)
    path = folder / "search" / (task.replace(":", "_") + ".json")
    data = json.loads(path.read_text()) if path.exists() else dict(task=task, iterations=[])
    theta = data["iterations"][-1]["after"] if data["iterations"] else start_theta(folder, b, sides, inertia, start)
    ch = changes(b, inertia)
    while len(data["iterations"]) < ITERATIONS:
        if time.time() > deadline:
            return False
        it, t0 = len(data["iterations"]), time.time()
        starts = [30 * j for j in range(48) if j % 2 == it % 2]           # half of the half-hours, odd / even in turn
        cands = candidates_of(theta, sides)
        results = pool.map(fork_scores, [dict(seed=seed, changes=ch, theta=theta, H=H, starts=starts, candidates=cands)
                                         for seed in SEARCH_SEEDS], chunksize=1)
        total = np.stack(results).sum(-1)                                  # [seeds, starts, candidates]
        period = np.array([t // 360 for t in starts])
        by_seed = np.stack([total[:, period == k].mean(1) for k in range(4)], 1)      # [seeds, periods, candidates]
        steps = best_step(theta, sides, cands, by_seed.mean(0))
        after = moved(theta, sides, steps)
        data["iterations"].append(dict(before=theta, candidates=cands, scores=by_seed.tolist(), steps=steps, after=after))
        theta = after
        path.write_text(json.dumps(data))
        print(task, it + 1, "price", [round(x, 3) for x in theta[0]], "share", [round(x, 3) for x in theta[1]],
              round(time.time() - t0), "s", flush=True)
    if "final" not in data:
        data["final"] = np.mean([r["after"] for r in data["iterations"][-3:]], axis=0).tolist()
        # bootstrap over seeds of the last three half-steps (the earlier path is held fixed)
        rng = np.random.default_rng(1)
        draws = []
        for _ in range(500):
            pick = rng.integers(0, len(SEARCH_SEEDS), len(SEARCH_SEEDS))
            draws.append(np.mean([moved(r["before"], sides, best_step(r["before"], sides, r["candidates"],
                                  np.asarray(r["scores"])[pick].mean(0))) for r in data["iterations"][-3:]], axis=0))
        data["interval"] = [np.percentile(draws, q, axis=0).tolist() for q in (2.5, 97.5)]
        data["search_profit"] = float(np.mean(pool.map(day_profit, [dict(seed=s, changes=ch, theta=data["final"])
                                                                    for s in SEARCH_SEEDS], chunksize=1)))
        path.write_text(json.dumps(data))
        print(task, "final", round(data["search_profit"]), flush=True)
    return True


# ---------------------------------------------------------------- best all-day constant and 4-period joint search
def mean_profits(pool, ch, thetas, known):
    todo = [t for t in thetas if json.dumps(t) not in known]
    values = pool.map(day_profit, [dict(seed=s, changes=ch, theta=t) for t in todo for s in SEARCH_SEEDS], chunksize=1)
    for i, t in enumerate(todo):
        known[json.dumps(t)] = float(np.mean(values[i * len(SEARCH_SEEDS):(i + 1) * len(SEARCH_SEEDS)]))
    return [known[json.dumps(t)] for t in thetas]


def constant(pool, folder, task):
    """task behaviour:sides:inertia -> pattern search for the best all-day (price, share) on the search seeds."""
    b, sides, inertia = task.split(":")
    sides, inertia = int(sides), bool(int(inertia))
    path = folder / "constant" / "{}_{}_{}.json".format(b, sides, int(inertia))
    if path.exists():
        return
    saved = folder / "scratch" / "known_{}_{}_{}.json".format(b, sides, int(inertia))   # resume (round 32: large grids)
    ch, known = changes(b, inertia), json.loads(saved.read_text()) if saved.exists() else {}
    lo, hi = PRICE_BOUNDS[sides]
    p, s = CONSTANT_START.get((sides, b), CONSTANT_START[(sides, "both_mid")])
    dp, ds = 0.2, 0.05

    def plan(p, s):
        s = DELTA / p if sides == 1 else s
        return [[p] * 4, [s] * 4]

    while dp >= 0.025 - 1e-9:
        points = sorted({(round(float(np.clip(p + i * dp, lo, hi)), 4),
                          None if sides == 1 else round(float(np.clip(s + j * ds, FLOOR, CEILING)), 5))
                         for i in (-1, 0, 1) for j in ((-1, 0, 1) if sides == 2 else (0,))},
                        key=lambda x: (x[0], x[1] or 0))
        values = mean_profits(pool, ch, [plan(*x) for x in points], known)
        saved.write_text(json.dumps(known))
        best = max(zip(values, range(len(points))))[1]
        here = mean_profits(pool, ch, [plan(p, s)], known)[0]
        if values[best] > here + 1e-9:
            p, s = points[best]
        else:
            dp, ds = dp / 2, ds / 2
    value = mean_profits(pool, ch, [plan(p, s)], known)[0]
    path.write_text(json.dumps(dict(price=p, share=plan(p, s)[1][0], search_profit=value, evaluations=len(known))))
    print(task, "constant", p, round(plan(p, s)[1][0], 4), round(value), len(known), flush=True)


def joint(pool, folder, deadline):
    """Four-period coordinate search on daily profit (rational, two-sided, inertia off); the forward results are candidates."""
    path = folder / "joint.json"
    ch = changes("rational", False)
    data = json.loads(path.read_text()) if path.exists() else dict(known={}, steps=[0.15, 0.05], theta=None)
    known = data["known"]
    seeds = [start_theta(folder, "rational", 2, False, "constant")]
    for start in ("constant", "low"):
        seeds.append(json.loads((folder / "search" / "rational_2_0_240_{}.json".format(start)).read_text())["final"])
    if data["theta"] is None:
        data["theta"] = seeds[int(np.argmax(mean_profits(pool, ch, seeds, known)))]
    theta, (dp, ds) = data["theta"], data["steps"]
    while dp >= 0.0375 - 1e-9:
        if time.time() > deadline:
            return
        options = []
        for k in range(4):
            for axis, step, lo, hi in ((0, dp, 0.5, 3.5), (1, ds, FLOOR, CEILING)):
                for sign in (-1, 1):
                    new = [list(theta[0]), list(theta[1])]
                    new[axis][k] = float(np.clip(new[axis][k] + sign * step, lo, hi))
                    options.append(new)
        values = mean_profits(pool, ch, options, known)
        here = mean_profits(pool, ch, [theta], known)[0]
        if max(values) > here + 1e-9:
            theta = options[int(np.argmax(values))]
        else:
            dp, ds = dp / 2, ds / 2
        data.update(theta=theta, steps=[dp, ds], search_profit=max(max(values), here))
        path.write_text(json.dumps(data))
        print("joint", round(data["search_profit"]), dp, ds, flush=True)
    data["done"] = True
    path.write_text(json.dumps(data))


# ---------------------------------------------------------------- evaluation
def evaluate_day(job):
    env, _, matcher = make(job["seed"], job["changes"])
    theta = job["theta"]
    policy = ev.StaticPolicy(env.num_zone, theta[0], theta[1])
    day, warm = rates()
    records = ev.simulate(env, policy, day, job["seed"], matcher, warmup_rates=warm)
    m = ev.summarize(records, len(MARKET["vp"]))
    return dict(profit=m["profit"], online=m["mean_active"] / len(MARKET["vp"]), orders=m["orders"],
                driver_income=m["driver_income"], consumer_surplus=m["consumer_surplus"])


def chosen(folder, b, sides, inertia, H):
    """Of the starts that were searched, the one with the higher profit of its final plan on the search seeds."""
    paths = {s: folder / "search" / "{}_{}_{}_{}_{}.json".format(b, sides, int(inertia), H, s) for s in ("constant", "low")}
    found = {s: json.loads(p.read_text()) for s, p in paths.items() if p.exists()}
    name = max(found, key=lambda s: found[s]["search_profit"])
    return name, found


def plans_of(folder, b, sides, inertia):
    """The plans to evaluate: the all-day constant and, for every horizon that was searched, the chosen result."""
    plans = dict(constant=start_theta(folder, b, sides, inertia, "constant"))
    for H in HORIZONS:
        if any((folder / "search").glob("{}_{}_{}_{}_*.json".format(b, sides, int(inertia), H))):
            name, found = chosen(folder, b, sides, inertia, H)
            plans["H{}".format(H)] = found[name]["final"]
    if (b, sides, inertia) == ("rational", 2, False) and (folder / "joint.json").exists():
        plans["joint"] = json.loads((folder / "joint.json").read_text())["theta"]
    return plans


def evaluate(pool, folder, task, extra=False):
    """task behaviour:sides:inertia -> constant and the plan of every searched horizon on 100 seeds."""
    b, sides, inertia = task.split(":")
    sides, inertia = int(sides), bool(int(inertia))
    path = folder / "eval" / "{}_{}_{}.json".format(b, sides, int(inertia))
    data = json.loads(path.read_text()) if path.exists() else {}
    plans = plans_of(folder, b, sides, inertia)
    seeds = EVAL_SEEDS + (EXTRA_SEEDS if extra else ())
    ch = changes(b, inertia)
    for name, theta in plans.items():
        row = data.get(name)
        if row is None or row["theta"] != theta:
            row = data[name] = dict(theta=theta, days={})
        todo = [s for s in seeds if str(s) not in row["days"]]
        for seed, value in zip(todo, pool.map(evaluate_day, [dict(seed=s, changes=ch, theta=theta) for s in todo], chunksize=1)):
            row["days"][str(seed)] = value
        path.write_text(json.dumps(data))
    print(task, {n: round(np.mean([d["profit"] for d in r["days"].values()])) for n, r in data.items()}, flush=True)


# ---------------------------------------------------------------- A1, A2, A3
def a1(pool, folder):
    out = {}
    for b in ("rational", "both_mid"):
        for inertia in (False, True):
            jobs = [dict(seed=s, changes=changes(b, inertia), theta=[[1.425] * 4, [0.30] * 4]) for s in ev.TEST_SEEDS[:5]]
            days = pool.map(evaluate_day, jobs)
            out["{}_{}".format(b, int(inertia))] = {k: float(np.mean([d[k] for d in days])) for k in days[0]}
    out["h"] = switch_cost()
    (folder / "a1.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


def a2(pool, folder):
    """Profit by share (best of three prices around the best known price), 100 seeds, rational and both_mid."""
    path = folder / "a2.json"
    if path.exists():
        return
    shares = [0.20, 0.225, 0.25, 0.275, 0.30, 0.325, 0.35]
    out = {}
    for b in ("rational", "both_mid"):
        rows = json.loads((ROOT.parent / "artifacts" / "v2_runs" / "r28c_27c" / "a" / "grid_{}.json".format(b)).read_text())["rows"]
        out[b] = {}
        for share in shares:
            known = [r for r in rows if abs(r["share"] - share) < 1e-3]
            centre = max(known, key=lambda r: r["profit"])["price"]
            tried = {}

            def run(prices):
                new = [round(p, 4) for p in prices if round(p, 4) not in tried]
                jobs = [dict(seed=s, changes=changes(b, False), theta=[[p] * 4, [share] * 4]) for p in new for s in EVAL_SEEDS]
                values = pool.map(day_profit, jobs, chunksize=1)
                for i, p in enumerate(new):
                    tried[p] = values[i * len(EVAL_SEEDS):(i + 1) * len(EVAL_SEEDS)]

            run([centre - 0.05, centre, centre + 0.05])
            for _ in range(3):
                top = max(tried, key=lambda p: np.mean(tried[p]))
                if top not in (min(tried), max(tried)):
                    break
                run([top - 0.05, top + 0.05])
            out[b][str(share)] = tried
            print("a2", b, share, {p: round(np.mean(v)) for p, v in sorted(tried.items())}, flush=True)
    path.write_text(json.dumps(out))


def a3(pool, folder):
    """30-minute share pulse 0.15 / 0.35 around the constant plan (1.55, 0.25), both_mid, 12 seeds, all 48 half-hours."""
    path = folder / "a3.json"
    out = {}
    theta = [[1.55] * 4, [0.25] * 4]
    for label, inertia in (("off", False), ("logit", "logit")):
        cands = [[(1.55, 0.15), (1.55, 0.35)]] * 4
        results = pool.map(fork_scores, [dict(seed=s, changes=changes("both_mid", inertia), theta=theta, H=180,
                                              starts=[30 * j for j in range(48)], candidates=cands) for s in SEARCH_SEEDS[:12]], chunksize=1)
        diff = np.stack([r[:, 1] - r[:, 0] for r in results])              # [seeds, starts, (now, later)]
        out[label] = {}
        for name, rows in [("all", diff.mean(1))] + [("period{}".format(k + 1), diff[:, 12 * k:12 * k + 12].mean(1)) for k in range(4)]:
            half = 2.201 * rows.std(0, ddof=1) / math.sqrt(len(rows))       # t, 11 df
            out[label][name] = dict(now=[float(rows.mean(0)[0]), float(half[0])], later=[float(rows.mean(0)[1]), float(half[1])])
        print("a3", label, json.dumps(out[label]["all"]), flush=True)
    path.write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["a1", "a2", "a3", "constant", "search", "joint", "evaluate"])
    ap.add_argument("--dir", required=True)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--budget", type=float, default=1400, help="seconds after which no new search iteration starts")
    ap.add_argument("--extra", action="store_true", help="evaluate: add seeds 1101-1200")
    ap.add_argument("--override", default="{}", help="JSON of argument values applied on top of the preset")
    ap.add_argument("--seeds", type=int, default=0, help="number of search seeds from 101 (0 = 16, round 32 uses 8 on large grids)")
    ap.add_argument("--market", default="", help="scenario folder replacing vp and demand (round 30)")
    a = ap.parse_args()
    if a.seeds:
        global SEARCH_SEEDS
        SEARCH_SEEDS = tuple(range(101, 101 + a.seeds))
    OVERRIDE.update(json.loads(a.override))
    folder = Path(a.dir).resolve()
    for sub in ("constant", "search", "eval", "scratch"):
        (folder / sub).mkdir(parents=True, exist_ok=True)
    load_market(folder / "scratch" / "{}_{}".format(a.part, abs(hash(a.tasks)) % 10 ** 8), a.market or None)
    deadline = time.time() + a.budget
    tasks = [t for t in a.tasks.split(",") if t]
    with Pool(a.workers) as pool:
        if a.part == "a1":
            a1(pool, folder)
        elif a.part == "a2":
            a2(pool, folder)
        elif a.part == "a3":
            a3(pool, folder)
        elif a.part == "joint":
            joint(pool, folder, deadline)
        elif a.part == "evaluate":
            for t in tasks:
                evaluate(pool, folder, t, a.extra)
        else:
            with ThreadPoolExecutor(a.threads) as threads:
                if a.part == "constant":
                    list(threads.map(lambda t: constant(pool, folder, t), tasks))
                else:
                    done = list(threads.map(lambda t: search(pool, folder, t, deadline), tasks))
                    print("unfinished", [t for t, ok in zip(tasks, done) if not ok])


if __name__ == "__main__":
    main()
