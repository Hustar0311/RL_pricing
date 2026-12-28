#!/usr/bin/env python
"""Round 34: one demand convention (random days, batched or single orders) for search and evaluation, and one last
state-dependent solver.  Criteria and seeds: artifacts/v2_runs/r34/R34_PLAN.md.  Every part is resumable.

  --part a1 | a2                      demand check; locked plans and round-33 rules on four demands
  --part constant | search            B: all-day and four-period plans under each random demand
  --part evalb                        B evaluation, seeds 6001-6100
  --part state                        C search of the state-dependent plan
  --part pilot | direct | evalc       C gates (seeds 7001-7032) and formal evaluation (8001-8100)"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r29  # noqa: E402
import r33  # noqa: E402

ev = r29.ev
RUNS = r29.ROOT.parent / "artifacts" / "v2_runs"
BEHAVIOURS = ("rational", "both_mid")
CONDITIONS = [(b, s) for s in (2, 1) for b in BEHAVIOURS]
KINDS = ("batched", "single")
KIND_ID = dict(batched=1, single=2)
A2_SEEDS = tuple(range(7101, 7149))
SEARCH_SEEDS = tuple(range(5001, 5017))
EVAL_SEEDS = tuple(range(6001, 6101))
STATE_SEEDS = tuple(range(5101, 5117))
PILOT_SEEDS = tuple(range(7001, 7033))
FORMAL_SEEDS = tuple(range(8001, 8101))
CONSTANT_DAYS, CHOICE_DAYS = 50, 60        # demand draw index of the all-day search and of the choice between starts
ITERATIONS = 12
EXTRA_START = {("rational", 2): (1.4, 0.30), ("both_mid", 2): (1.5, 0.25)}
PRICE_RANGE, SHARE_RANGE = (1.0, 2.6), (0.15, 0.75)          # state-dependent plan
TAIL = 240


# ---------------------------------------------------------------- demand
def demand(kind, seed, it=0):
    """-> (warm-up day, measured day followed by the 240 minutes after it)."""
    test, train = r29.rates()
    if kind in ("test", "smooth"):
        day = test if kind == "test" else train
        return train, np.concatenate([day, day[:TAIL]])
    drawn = []
    for segment, base in enumerate((train, train, train[:TAIL])):
        rng = np.random.default_rng([34, KIND_ID[kind], seed, it, segment])
        drawn.append(3 * rng.poisson(base / 3.0) if kind == "batched" else rng.poisson(base))
    return drawn[0], np.concatenate(drawn[1:])


# ---------------------------------------------------------------- plans
class Plan:
    """spec: {"theta": four periods} | {"ab": [a, b] on the state} | {"rule": round-33 regression}; "fixed": state per
    half-hour replacing the observed one.  State-dependent actions are taken every 30 minutes and held."""

    def __init__(self, spec, sides):
        self.spec, self.sides, self.held, self.seen = spec, sides, None, []
        self.rule = r33.Rule(spec["rule"], sides) if "rule" in spec else None

    def decide(self, f):
        if self.rule is not None:
            return self.rule.action(f)
        a, b = self.spec["ab"]
        return (float(np.clip(np.dot(a, f), *PRICE_RANGE)), float(np.clip(np.dot(b, f), *SHARE_RANGE)))

    def __call__(self, env, t):
        if "theta" in self.spec:
            return r29.action(self.spec["theta"], t)
        if t % 30 == 0:
            f = r33.features(env, t)
            used = np.asarray(self.spec["fixed"][(t % 1440) // 30]) if "fixed" in self.spec else f
            self.held = self.decide(used)
            self.seen.append(f)
        return self.held


def warmed(seed, ch, plan, warm):
    env, rs, matcher = r29.make(seed, ch)
    for t in range(1440):
        r29.minute(env, rs, matcher, warm[t], *plan(env, t))
    return env, rs, matcher


# ---------------------------------------------------------------- one evaluated day
def day_profit(job):
    """Search score: the measured day after a warm-up day with the same plan."""
    warm, day = demand(job["kind"], job["seed"], job["it"])
    plan = Plan(job["spec"], job["sides"])
    env, rs, matcher = warmed(job["seed"], r29.changes(job["b"], False), plan, warm)
    return sum(r29.minute(env, rs, matcher, day[t], *plan(env, t)) for t in range(1440))


def day_job(job):
    """Evaluation: warm-up with the condition's all-day plan job["warm"], then the plan of the job."""
    warm, day = demand(job["kind"], job["seed"], job.get("it", 0))
    env, _, matcher = r29.make(job["seed"], r29.changes(job["b"], False))
    spec = job["spec"]
    first = ev.StaticPolicy(env.num_zone, job["warm"][0], job["warm"][1])
    if "theta" in spec:
        policy, plan = ev.StaticPolicy(env.num_zone, spec["theta"][0], spec["theta"][1]), None
    else:
        plan = Plan(spec, job["sides"])

        def act(environment, t):
            price, share = plan(environment, t)
            return np.full(environment.num_zone, price), np.full(environment.num_zone, share)

        policy = ev.FunctionPolicy(act)
    records = ev.simulate(env, policy, day[:1440], job["seed"], matcher, warmup_rates=warm, warmup_policy=first)
    m = ev.summarize(records, len(r29.MARKET["vp"]))
    total = lambda k: float(sum(r[k] for r in records))
    out = dict(profit=m["profit"], price=m["mean_price"], share=m["mean_share"],
               online=m["mean_active"] / len(r29.MARKET["vp"]), utilisation=total("busy") / total("active"),
               completion=total("served") / total("entered"), orders=m["orders"], driver_income=m["driver_income"],
               consumer_surplus=m["consumer_surplus"])
    if job.get("states") and plan is not None:
        out["states"] = [f.tolist() for f in plan.seen[-48:]]
    return out


def evaluate_set(pool, path, jobs, deadline):
    """jobs: [dict(name=..., seed=..., ...)] -> json {name: {seed: metrics}}; saved every 320 days."""
    data = json.loads(path.read_text()) if path.exists() else {}
    todo = [j for j in jobs if str(j["seed"]) not in data.get(j["name"], {})]
    done = 0
    for i in range(0, len(todo), 320):
        if time.time() > deadline:
            break
        batch = todo[i:i + 320]
        for job, result in zip(batch, pool.map(day_job, batch, chunksize=1)):
            data.setdefault(job["name"], {})[str(job["seed"])] = result
        path.write_text(json.dumps(data))
        done += len(batch)
        print(path.name, "done", done, "of", len(todo), flush=True)
    print("left", len(todo) - done, flush=True)
    return data


# ---------------------------------------------------------------- A
def a1(folder):
    """Is test demand / 3 like a Poisson sample of the training rates / 3?  chi-square over df."""
    test, train = r29.rates()
    observed, expected = test / 3.0, train / 3.0
    assert np.allclose(observed, np.round(observed))
    hours = lambda x: x.reshape(24, 60, 16, 16)
    out = {}
    for name, f in (("od_pair", lambda x: x.sum(0)), ("origin_hour", lambda x: hours(x).sum((1, 3))),
                    ("hour", lambda x: hours(x).sum((1, 2, 3)))):
        o, e = f(observed), f(expected)
        chi = float(((o - e) ** 2 / e).sum())
        out[name] = dict(chi2=chi, cells=int(o.size), ratio=chi / o.size)
    out["values_of_test"] = np.unique(test).tolist()
    (folder / "a1.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out), flush=True)


def a2(pool, folder, deadline):
    model = json.loads((RUNS / "r33" / "model_4.json").read_text())
    jobs = []
    for b, sides in CONDITIONS:
        key = r33.key(b, sides)
        plans = r33.locked(b, sides)
        specs = {n: dict(theta=plans[n]) for n in ("constant", "H30", "H240")}
        specs.update({h: dict(rule=model[key][h]) for h in ("short", "forward")})
        for kind in ("test", "smooth") + KINDS:
            jobs += [dict(name="{}|{}|{}".format(kind, key, n), seed=s, kind=kind, b=b, sides=sides, spec=spec,
                          warm=plans["constant"]) for n, spec in specs.items() for s in A2_SEEDS]
    evaluate_set(pool, folder / "a2.json", jobs, deadline)


# ---------------------------------------------------------------- B: all-day plan
def flat(p, s, sides):
    s = r29.DELTA / p if sides == 1 else s
    return [[p] * 4, [s] * 4]


def constant_search(pool, folder, kind, b, sides, start, p, s):
    """Round-29 pattern search on the mean profit of 16 fixed random days."""
    path = folder / "constant" / "{}_{}_{}_{}.json".format(kind, b, sides, start)
    if path.exists():
        return
    saved = folder / "constant" / "known_{}_{}_{}_{}.json".format(kind, b, sides, start)
    known = json.loads(saved.read_text()) if saved.exists() else {}
    lo, hi = r29.PRICE_BOUNDS[sides]
    dp, ds = 0.2, 0.05

    def profits(points):
        plans = [flat(*x, sides) for x in points]
        todo = [t for t in plans if json.dumps(t) not in known]
        values = pool.map(day_profit, [dict(seed=seed, b=b, sides=sides, kind=kind, it=CONSTANT_DAYS, spec=dict(theta=t))
                                       for t in todo for seed in SEARCH_SEEDS], chunksize=1)
        n = len(SEARCH_SEEDS)
        for i, t in enumerate(todo):
            known[json.dumps(t)] = float(np.mean(values[i * n:(i + 1) * n]))
        saved.write_text(json.dumps(known))
        return [known[json.dumps(t)] for t in plans]

    while dp >= 0.025 - 1e-9:
        points = sorted({(round(float(np.clip(p + i * dp, lo, hi)), 4),
                          None if sides == 1 else round(float(np.clip(s + j * ds, r29.FLOOR, r29.CEILING)), 5))
                         for i in (-1, 0, 1) for j in ((-1, 0, 1) if sides == 2 else (0,))},
                        key=lambda x: (x[0], x[1] or 0))
        values = profits(points)
        best = int(np.argmax(values))
        if values[best] > profits([(p, s)])[0] + 1e-9:
            p, s = points[best]
        else:
            dp, ds = dp / 2, ds / 2
    value = profits([(p, s)])[0]
    path.write_text(json.dumps(dict(price=p, share=flat(p, s, sides)[1][0], search_profit=value)))
    print("constant", kind, b, sides, start, p, round(flat(p, s, sides)[1][0], 4), round(value), flush=True)


def constant_part(pool, folder):
    tasks = []
    for kind in KINDS:
        for b, sides in CONDITIONS:
            tasks.append((kind, b, sides, "r29") + r29.CONSTANT_START[(sides, b)])
            if (b, sides) in EXTRA_START:
                tasks.append((kind, b, sides, "extra") + EXTRA_START[(b, sides)])
    with ThreadPoolExecutor(6) as threads:
        list(threads.map(lambda t: constant_search(pool, folder, *t), tasks))
    print("remaining 0", flush=True)


def constant_of(folder, kind, b, sides):
    """The all-day plan of one condition: the start with the higher search profit."""
    found = [json.loads(p.read_text()) for p in (folder / "constant").glob("{}_{}_{}_*.json".format(kind, b, sides))]
    best = max(found, key=lambda c: c["search_profit"])
    return flat(best["price"], best["share"], sides)


# ---------------------------------------------------------------- the forked search step (B and C)
def clipped(p, s, dp, ds, sides, price_range, share_range):
    if dp == 0 and ds == 0:
        return p, s
    price = float(np.clip(p + dp, *price_range))
    return price, (r29.DELTA / price if sides == 1 else float(np.clip(s + ds, *share_range)))


def fork(job):
    """One seed: run the current plan; at each start replace 30 minutes by each candidate and then follow the plan again.
    -> (scores [starts, candidates, (first 30, rest)], states, current actions, candidates [starts, candidates, 2])."""
    H, starts, sides, spec = job["H"], job["starts"], job["sides"], job["spec"]
    warm, day = demand(job["kind"], job["seed"], job["it"])
    plan = Plan(spec, sides)
    env, rs, matcher = warmed(job["seed"], r29.changes(job["b"], False), plan, warm)
    wanted, saved, base = set(starts), {}, np.zeros(max(starts) + H)
    for t in range(len(base)):
        if t in wanted:
            saved[t] = r29.clone(env, rs)
        base[t] = r29.minute(env, rs, matcher, day[t], *plan(env, t))
    states, current, tried = [], [], []
    out = None
    for i, t0 in enumerate(starts):
        env0, rs0, state0 = saved[t0]
        f = r33.features(env0, t0)
        if "theta" in spec:
            now = r29.action(spec["theta"], t0)
            cands = job["candidates"][t0 // 360]
        else:
            now = plan.decide(f)
            cands = [clipped(*now, dp, ds, sides, PRICE_RANGE, SHARE_RANGE) for dp, ds in r29.CANDIDATES[sides]]
        if out is None:
            out = np.zeros((len(starts), len(cands), 2))
        states.append(f)
        current.append(now)
        tried.append(cands)
        for c, (price, share) in enumerate(cands):
            if (price, share) == tuple(now):
                continue
            env1, rs1, _ = r29.clone(env0, rs0)
            np.random.set_state(state0)
            profit = np.array([r29.minute(env1, rs1, matcher, day[t], *((price, share) if t < t0 + 30 else plan(env1, t)))
                               for t in range(t0, t0 + H)])
            diff = profit - base[t0:t0 + H]
            out[i, c] = diff[:30].sum(), diff[30:].sum()
    return out, np.array(states), np.array(current), np.array(tried)


def stable(last, previous):
    """last, previous: [(price, share), 4 periods] -> per period differences and the pre-written verdict."""
    d = np.abs(np.asarray(last) - np.asarray(previous))
    return dict(price=d[0].tolist(), share=d[1].tolist(), stable=bool(d[0].max() <= 0.03 and d[1].max() <= 0.01))


# ---------------------------------------------------------------- B: four-period plans
def period_search(pool, folder, kind, b, sides, H, start, deadline):
    path = folder / "search" / "{}_{}_{}_{}_{}.json".format(kind, b, sides, H, start)
    data = json.loads(path.read_text()) if path.exists() else dict(iterations=[])
    if "final" in data:
        return True
    if data["iterations"]:
        theta = data["iterations"][-1]["after"]
    else:
        theta = constant_of(folder, kind, b, sides)
        if start == "low":
            p, s = theta[0][0], theta[1][0]
            theta = flat(p + 0.3, None, 1) if sides == 1 else flat(p, r29.FLOOR, 2)
    while len(data["iterations"]) < ITERATIONS:
        if time.time() > deadline:
            return False
        it, t0 = len(data["iterations"]), time.time()
        starts = [30 * j for j in range(48) if j % 2 == it % 2]
        cands = r29.candidates_of(theta, sides)
        results = pool.map(fork, [dict(seed=seed, b=b, sides=sides, kind=kind, it=it + 1, H=H, starts=starts,
                                       spec=dict(theta=theta), candidates=cands) for seed in SEARCH_SEEDS], chunksize=1)
        total = np.stack([r[0] for r in results]).sum(-1)
        period = np.array([t // 360 for t in starts])
        by_seed = np.stack([total[:, period == k].mean(1) for k in range(4)], 1)
        after = r29.moved(theta, sides, r29.best_step(theta, sides, cands, by_seed.mean(0)))
        data["iterations"].append(dict(before=theta, after=after))
        theta = after
        path.write_text(json.dumps(data))
        print(kind, b, sides, H, start, it + 1, "price", [round(x, 3) for x in theta[0]], "share",
              [round(x, 3) for x in theta[1]], round(time.time() - t0), "s", flush=True)
    after = [r["after"] for r in data["iterations"]]
    data["final"] = np.mean(after[-3:], axis=0).tolist()
    data["stability"] = stable(data["final"], np.mean(after[-6:-3], axis=0))
    data["search_profit"] = float(np.mean(pool.map(day_profit, [dict(seed=s, b=b, sides=sides, kind=kind, it=CHOICE_DAYS,
                                                                     spec=dict(theta=data["final"]))
                                                                for s in SEARCH_SEEDS], chunksize=1)))
    path.write_text(json.dumps(data))
    print(kind, b, sides, H, start, "final", round(data["search_profit"]), data["stability"]["stable"], flush=True)
    return True


def search_part(pool, folder, deadline):
    tasks = [(kind, b, sides, H, start) for start in ("constant", "low") for kind in KINDS for b, sides in CONDITIONS
             for H in (240, 30)]
    with ThreadPoolExecutor(3) as threads:
        done = list(threads.map(lambda t: period_search(pool, folder, *t, deadline), tasks))
    print("remaining", done.count(False), flush=True)


def period_plan(folder, kind, b, sides, H):
    """(plan, record) of the start with the higher search profit."""
    found = []
    for start in ("constant", "low"):
        d = json.loads((folder / "search" / "{}_{}_{}_{}_{}.json".format(kind, b, sides, H, start)).read_text())
        found.append(dict(d, start=start))
    best = max(found, key=lambda d: d["search_profit"])
    return best["final"], best


def evalb_part(pool, folder, deadline):
    jobs = []
    for kind in KINDS:
        for b, sides in CONDITIONS:
            warm = constant_of(folder, kind, b, sides)
            specs = dict(constant=warm, H30=period_plan(folder, kind, b, sides, 30)[0],
                         H240=period_plan(folder, kind, b, sides, 240)[0])
            jobs += [dict(name="{}|{}|{}".format(kind, r33.key(b, sides), n), seed=s, kind=kind, b=b, sides=sides,
                          spec=dict(theta=theta), warm=warm) for n, theta in specs.items() for s in EVAL_SEEDS]
    evaluate_set(pool, folder / "eval_b.json", jobs, deadline)


# ---------------------------------------------------------------- C: state-dependent plan
def state_update(results, H):
    """Pooled quadratic (linear terms vary with the state, curvature with the period) -> new (a, b) and diagnostics."""
    Z = np.concatenate([r[1] for r in results])
    now = np.concatenate([r[2] for r in results])
    tried = np.concatenate([r[3] for r in results])
    scores = np.concatenate([r[0] for r in results])
    y = scores.sum(-1) if H > 30 else scores[..., 0]
    period = Z[:, 1] + 2 * Z[:, 2] + 3 * Z[:, 3]
    onehot = np.eye(4)[period.astype(int)]
    off = tried - now[:, None, :]
    dp, ds = off[..., 0], off[..., 1]
    X = np.concatenate([dp[..., None] * Z[:, None, :], ds[..., None] * Z[:, None, :], (dp ** 2)[..., None] * onehot[:, None, :],
                        (ds ** 2)[..., None] * onehot[:, None, :], (dp * ds)[..., None] * onehot[:, None, :]], -1)
    X = X - X.mean(1, keepdims=True)
    y = y - y.mean(1, keepdims=True)
    coef = np.linalg.lstsq(X.reshape(-1, X.shape[-1]), y.ravel(), rcond=None)[0]
    cp, cs, hpp, hss, hps = coef[:7], coef[7:14], coef[14:18], coef[18:22], coef[22:26]
    target = np.zeros_like(now)
    for i, (z, (p, s)) in enumerate(zip(Z, now)):
        k = int(period[i])
        x = np.linspace(max(-0.30, PRICE_RANGE[0] - p), min(0.30, PRICE_RANGE[1] - p), 121)
        w = np.linspace(max(-0.10, SHARE_RANGE[0] - s), min(0.10, SHARE_RANGE[1] - s), 81)
        X1, Y1 = np.meshgrid(x, w, indexing="ij")
        value = cp @ z * X1 + cs @ z * Y1 + hpp[k] * X1 ** 2 + hss[k] * Y1 ** 2 + hps[k] * X1 * Y1
        a, b = np.unravel_index(np.argmax(value), value.shape)
        target[i] = p + 0.5 * X1[a, b], s + 0.5 * Y1[a, b]
    new = [np.linalg.lstsq(Z, target[:, j], rcond=None)[0].tolist() for j in (0, 1)]
    return new, Z


def mean_actions(ab, Z):
    """Average action of a plan in each period over the states Z -> [(price, share), 4 periods]."""
    price = np.clip(Z @ np.asarray(ab[0]), *PRICE_RANGE)
    share = np.clip(Z @ np.asarray(ab[1]), *SHARE_RANGE)
    period = (Z[:, 1] + 2 * Z[:, 2] + 3 * Z[:, 3]).astype(int)
    return [[float(v[period == k].mean()) for k in range(4)] for v in (price, share)]


def state_search(pool, folder, kind, b, H, deadline):
    path = folder / "state" / "{}_{}_{}.json".format(kind, b, H)
    data = json.loads(path.read_text()) if path.exists() else dict(iterations=[])
    if "final" in data:
        return True
    if data["iterations"]:
        ab = data["iterations"][-1]["after"]
    else:
        c = constant_of(folder, kind, b, 2)
        ab = [[c[0][0]] + [0.0] * 6, [c[1][0]] + [0.0] * 6]
    while len(data["iterations"]) < ITERATIONS:
        if time.time() > deadline:
            return False
        it, t0 = len(data["iterations"]), time.time()
        starts = [30 * j for j in range(48) if j % 2 == it % 2]
        results = pool.map(fork, [dict(seed=seed, b=b, sides=2, kind=kind, it=it + 1, H=H, starts=starts, spec=dict(ab=ab))
                                  for seed in STATE_SEEDS], chunksize=1)
        after, Z = state_update(results, H)
        data["iterations"].append(dict(before=ab, after=after, mean_actions=mean_actions(after, Z)))
        data["states"] = Z.tolist()
        ab = after
        path.write_text(json.dumps(data))
        m = data["iterations"][-1]["mean_actions"]
        print(kind, b, H, it + 1, "price", [round(x, 3) for x in m[0]], "share", [round(x, 3) for x in m[1]],
              round(time.time() - t0), "s", flush=True)
    after = [np.asarray(r["after"]) for r in data["iterations"]]
    data["final"] = np.mean(after[-3:], axis=0).tolist()
    Z = np.asarray(data["states"])
    data["stability"] = stable(mean_actions(data["final"], Z), mean_actions(np.mean(after[-6:-3], axis=0), Z))
    path.write_text(json.dumps(data))
    print(kind, b, H, "final", data["stability"]["stable"], flush=True)
    return True


def state_part(pool, folder, deadline):
    done = [state_search(pool, folder, kind, b, H, deadline) for kind in KINDS for b in BEHAVIOURS for H in (240, 30)]
    print("remaining", done.count(False), flush=True)


def state_plan(folder, kind, b, H):
    return json.loads((folder / "state" / "{}_{}_{}.json".format(kind, b, H)).read_text())["final"]


def c_specs(folder, kind, b):
    constant = constant_of(folder, kind, b, 2)
    specs = dict(constant=dict(theta=constant), H30=dict(theta=period_plan(folder, kind, b, 2, 30)[0]),
                 H240=dict(theta=period_plan(folder, kind, b, 2, 240)[0]),
                 short=dict(ab=state_plan(folder, kind, b, 30)), forward=dict(ab=state_plan(folder, kind, b, 240)))
    return constant, specs


def c_jobs(kind, b, constant, specs, seeds, **extra):
    return [dict(name="{}|{}|{}".format(kind, b, n), seed=s, kind=kind, b=b, sides=2, spec=spec, warm=constant, **extra)
            for n, spec in specs.items() for s in seeds]


def with_fixed(specs, data, kind, b):
    """The two state plans with the observed state replaced by the pilot mean of the same half-hour."""
    out = {}
    for h in ("short", "forward"):
        states = [d["states"] for d in data["{}|{}|{}".format(kind, b, h)].values()]
        out[h + "_fixed"] = dict(specs[h], fixed=np.mean(states, 0).tolist())
    return out


def pilot_part(pool, folder, deadline):
    jobs = []
    for kind in KINDS:
        for b in BEHAVIOURS:
            constant, specs = c_specs(folder, kind, b)
            jobs += c_jobs(kind, b, constant, specs, PILOT_SEEDS, states=True)
    data = evaluate_set(pool, folder / "pilot.json", jobs, deadline)
    if any(str(j["seed"]) not in data.get(j["name"], {}) for j in jobs):
        return
    jobs = []
    for kind in KINDS:
        for b in BEHAVIOURS:
            constant, specs = c_specs(folder, kind, b)
            jobs += c_jobs(kind, b, constant, with_fixed(specs, data, kind, b), PILOT_SEEDS)
    evaluate_set(pool, folder / "pilot_fixed.json", jobs, deadline)


def direct_job(job):
    """Gate 2: the short-sighted platform that simulates every candidate at every half-hour; its forecasts draw their own
    random demand of the same kind and their own random streams."""
    kind, seed = job["kind"], job["seed"]
    warm, day = demand(kind, seed)
    plan = Plan(dict(theta=job["constant"]), 2)
    env, rs, matcher = warmed(seed, r29.changes(job["b"], False), plan, warm)
    train = r29.rates()[1]
    cands = [(p, s) for p in np.round(np.arange(1.0, 2.41, 0.2), 2) for s in r33.DIRECT_SHARES]
    profit, chosen = 0.0, []
    for t in range(1440):
        if t % 30 == 0:
            totals = np.zeros(len(cands))
            for rep in range(8):
                rng = np.random.default_rng([34, 9, KIND_ID[kind], seed, t, rep])
                base = train[t:t + 30]
                ahead = 3 * rng.poisson(base / 3.0) if kind == "batched" else rng.poisson(base)
                draws = r33.streams(env.num_zone, seed, t, 34, rep)
                for c, (price, share) in enumerate(cands):
                    keep = np.random.get_state()
                    env1, rs1 = r33.branch(env, rs, draws)
                    totals[c] += sum(r29.minute(env1, rs1, matcher, ahead[m], price, share) for m in range(30))
                    np.random.set_state(keep)
            act = cands[int(np.argmax(totals))]
            chosen.append(act)
        profit += r29.minute(env, rs, matcher, day[t], *act)
    return dict(profit=profit, price=float(np.mean([a[0] for a in chosen])), share=float(np.mean([a[1] for a in chosen])))


def direct_part(pool, folder, deadline):
    path = folder / "direct.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    jobs = [dict(kind=kind, b=b, seed=s, constant=constant_of(folder, kind, b, 2)) for kind in KINDS for b in BEHAVIOURS
            for s in PILOT_SEEDS[:10] if str(s) not in data.get("{}|{}".format(kind, b), {})]
    done = 0
    for i in range(0, len(jobs), 16):
        if time.time() > deadline:
            break
        for job, result in zip(jobs[i:i + 16], pool.map(direct_job, jobs[i:i + 16], chunksize=1)):
            data.setdefault("{}|{}".format(job["kind"], job["b"]), {})[str(job["seed"])] = result
        path.write_text(json.dumps(data))
        done = min(i + 16, len(jobs))
        print("direct done", done, "of", len(jobs), flush=True)
    print("remaining", len(jobs) - done, flush=True)


def evalc_part(pool, folder, deadline):
    """Only for the demands whose four condition x gate checks all passed (gates.json, written by analyze.py)."""
    passed = json.loads((folder / "gates.json").read_text())["passed"]
    pilot = json.loads((folder / "pilot.json").read_text())
    jobs = []
    for kind in passed:
        for b in BEHAVIOURS:
            constant, specs = c_specs(folder, kind, b)
            specs.update(with_fixed(specs, pilot, kind, b))
            jobs += c_jobs(kind, b, constant, specs, FORMAL_SEEDS)
    evaluate_set(pool, folder / "eval_c.json", jobs, deadline)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True,
                    choices=["a1", "a2", "constant", "search", "evalb", "state", "pilot", "direct", "evalc"])
    ap.add_argument("--dir", default=str(RUNS / "r34"))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--budget", type=float, default=1400, help="seconds after which no new batch / iteration starts")
    a = ap.parse_args()
    folder = Path(a.dir).resolve()
    for sub in ("scratch", "constant", "search", "state"):
        (folder / sub).mkdir(parents=True, exist_ok=True)
    r29.load_market(folder / "scratch" / a.part)
    deadline = time.time() + a.budget
    if a.part == "a1":
        return a1(folder)
    with Pool(a.workers) as pool:
        if a.part == "constant":
            constant_part(pool, folder)
        else:
            dict(a2=a2, search=search_part, evalb=evalb_part, state=state_part, pilot=pilot_part,
                 direct=direct_part, evalc=evalc_part)[a.part](pool, folder, deadline)


if __name__ == "__main__":
    main()
