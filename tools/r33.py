#!/usr/bin/env python
"""Round 33: does the value of looking ahead survive when the platform may look at the market state?
Criteria and seeds: artifacts/v2_runs/r33/R33_PLAN.md.  Every part is resumable and writes into --dir.

  --part a                       solver checks A1-A5 (no new market simulation)
  --part b1 | b2                 controls: intertemporal effect switched off / later profit replaced by noise
  --part sample --pass 1|2|3     C1 samples; forecasts use training demand and their own random streams
  --part fit --pass 1|2|3        C3 pooled regression per horizon, held-out check
  --part pilot | direct          C4 gates on seeds 2001-2032
  --part eval --set main|own|random   C5 on seeds 3001-3100"""
import argparse
import json
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r29  # noqa: E402
import r30  # noqa: E402
import r31  # noqa: E402
import two_stage as ts  # noqa: E402

ev = r29.ev
ROOT = r29.ROOT
RUNS = ROOT.parent / "artifacts" / "v2_runs"
BASE_C = RUNS / "r30" / "base_c"
BEHAVIOURS = ("rational", "both_mid")
CONDITIONS = [(b, s) for s in (2, 1) for b in BEHAVIOURS]
HORIZON = dict(short=30, forward=240)
RANGE = {2: ((1.0, 2.4), (0.10, 0.75)), 1: ((1.0, 2.6), None)}     # share widened from 0.15-0.40 after passes 1 and 3 (edge > 10%)
PASS1_SHARE = (0.15, 0.40)
CENTRE = (1.7, 0.275)                      # centring of the regression terms
RIDGE = 1e-3
SAMPLE_SEEDS = tuple(range(4001, 4033))
HELD_SEEDS = tuple(range(4101, 4109))
PILOT_SEEDS = tuple(range(2001, 2033))
EVAL_SEEDS = tuple(range(3001, 3101))
SOURCES = {1: ("constant", "H30", "H240"), 2: ("constant", "H30", "H240", "short", "forward")}
DIRECT_SHARES = (0.15, 0.2125, 0.275, 0.3375, 0.40)
PLANS = ("constant", "H30", "H240", "short", "forward", "short_fixed", "forward_fixed")


def key(b, sides):
    return "{}_{}".format(b, sides)


def locked(b, sides):
    """theta of the three locked plans of round 30 (base_c)."""
    name = "{}_{}_0".format(b, sides)
    c = json.loads((BASE_C / "constant" / (name + ".json")).read_text())
    out = dict(constant=[[c["price"]] * 4, [c["share"]] * 4])
    for H in (30, 240):
        out["H{}".format(H)] = json.loads((BASE_C / "search" / "{}_{}_constant.json".format(name, H)).read_text())["final"]
    return out


# ---------------------------------------------------------------- state, regression, rule
def features(env, t):
    """What both horizons may look at: period (dummies 2-4), online share, idle share, queued passengers per zone."""
    k = (t % 1440) // 360
    n = len(env.veh_profiles)
    return np.array([1.0, k == 1, k == 2, k == 3, env.active_veh / n, env.veh_count.sum() / n,
                     env.pass_count.sum() / env.num_zone], dtype=float)


def terms(price, share, sides):
    p, s = np.asarray(price, dtype=float) - CENTRE[0], np.asarray(share, dtype=float) - CENTRE[1]
    columns = [p, p ** 2, p ** 3] + ([s, s ** 2, p * s] if sides == 2 else [])
    return np.stack(columns, -1)


def grid(sides, rng=None):
    (lo, hi), shares = (rng or RANGE)[sides]
    price = np.round(np.arange(lo, hi + 1e-9, 0.01), 4)
    if sides == 1:
        return price, r29.DELTA / price
    share = np.round(np.arange(shares[0], shares[1] + 1e-9, 0.005), 4)
    P, S = np.meshgrid(price, share, indexing="ij")
    return P.ravel(), S.ravel()


class Rule:
    """value(action, state) = terms(action) . (Theta @ features(state)); the action is the grid maximum."""

    def __init__(self, theta, sides):
        self.theta, self.sides = np.asarray(theta), sides
        self.price, self.share = grid(sides)
        self.table = terms(self.price, self.share, sides)

    def action(self, f):
        i = int(np.argmax(self.table @ (self.theta @ f)))
        return float(self.price[i]), float(self.share[i])

    def value(self, price, share, f):
        return float(terms(price, share, self.sides) @ (self.theta @ f))

    def on_edge(self, price, share):
        (lo, hi), shares = RANGE[self.sides]
        edge = price <= lo + 1e-9 or price >= hi - 1e-9
        return edge or (self.sides == 2 and (share <= shares[0] + 1e-9 or share >= shares[1] - 1e-9))


def load_rules(folder, k, cond):
    path = folder / "model_{}.json".format(k)
    model = json.loads(path.read_text())[key(*cond)]
    return {h: Rule(model[h], cond[1]) for h in HORIZON}


# ---------------------------------------------------------------- forecasting without the future
def streams(num_zone, *entropy):
    """Every random source of a forecast branch, from its own seed."""
    seeds = np.random.SeedSequence(list(entropy)).spawn(7)
    word = lambda i: int(seeds[i].generate_state(1)[0])
    return dict(passenger=seeds[0], driver=seeds[1], dropoff=seeds[2], rounding=word(3), glob=word(4),
                rand_int=list(np.random.RandomState(word(5)).randint(0, num_zone, 20000)),
                rand_double=list(np.random.RandomState(word(6)).random_sample(20000)))


def branch(env0, rs0, draws):
    """A copy of the state whose every random source is replaced; the global NumPy state is set to the branch's own."""
    env, rs, _ = r29.clone(env0, rs0)
    env.passenger_rng = np.random.default_rng(draws["passenger"])
    env.driver_rng = np.random.default_rng(draws["driver"])
    env.dropoff_rng = np.random.default_rng(draws["dropoff"])
    env.rand_int, env.rand_double = list(draws["rand_int"]), list(draws["rand_double"])
    rs.seed(draws["rounding"])
    np.random.seed(draws["glob"])
    return env, rs


def forecast(env0, rs0, matcher, draws, t0, price, share, later, H):
    """Predicted profit of (first 30 minutes, H minutes): the action for 30 minutes, then the plan ``later``, with the
    smoothed demand of the training day.  The real market's random state is left untouched."""
    keep = np.random.get_state()
    env, rs = branch(env0, rs0, draws)
    demand = r29.rates()[1]
    first = total = 0.0
    for t in range(t0, t0 + H):
        profit = r29.minute(env, rs, matcher, demand[t % 1440], *((price, share) if t < t0 + 30 else r29.action(later, t)))
        total += profit
        if t < t0 + 30:
            first += profit
    np.random.set_state(keep)
    return first, total


# ---------------------------------------------------------------- C1 sampling
def stratified(rng, n, lo, hi):
    return lo + (hi - lo) * (rng.permutation(n) + rng.random(n)) / n


def candidates_full(rng, sides, n=20):
    (lo, hi), _ = RANGE[sides]
    price = stratified(rng, n, lo, hi)
    return list(zip(price, stratified(rng, n, *PASS1_SHARE) if sides == 2 else r29.DELTA / price))


def candidates_near(rng, rules, f, sides, n=20):
    (lo, hi), shares = RANGE[sides]
    out = []
    for h in ("short", "forward"):
        p, s = rules[h].action(f)
        price = np.clip(p + rng.uniform(-0.3, 0.3, n // 2), lo, hi)
        share = np.clip(s + rng.uniform(-0.1, 0.1, n // 2), *shares) if sides == 2 else r29.DELTA / price
        out += list(zip(price, share))
    return out


def trajectory_states(job, env, rs, matcher, rules):
    """Real market (test demand) from the constant-warmed state: one day per source, the state is taken at the
    half-hours that belong to that source (rotation).  -> [(j, source, state, rs, features)]"""
    plans, sources = locked(*job["cond"]), job["sources"]
    day = r29.rates()[0]
    glob = np.random.get_state()
    out = []
    for i, source in enumerate(sources):
        e, r, _ = r29.clone(env, rs)
        np.random.set_state(glob)
        for t in range(1440):
            if t % 30 == 0:
                j, f = t // 30, features(e, t)
                if (job["index"] + j) % len(sources) == i:
                    out.append((j, source) + r29.clone(e, r)[:2] + (f,))
                act = rules[source].action(f) if source in rules else r29.action(plans[source], t)
            r29.minute(e, r, matcher, day[t], *act)
    return sorted(out, key=lambda x: x[0])


def sample_job(job):
    b, sides = job["cond"]
    plans = locked(b, sides)
    env, rs, matcher = r29.warmed(job["seed"], r29.changes(b, False), plans["constant"])
    rules = job["rules"] or {}
    rules = {h: Rule(v, sides) for h, v in rules.items()}
    rows = []
    for j, source, e, r, f in trajectory_states(job, env, rs, matcher, rules):
        t0 = 30 * j
        rng = np.random.default_rng([33, job["seed"], t0, job["pass"], sides])
        cands = candidates_full(rng, sides) if job["pass"] == 1 else candidates_near(rng, rules, f, sides)
        draws = streams(e.num_zone, job["seed"], t0, job["pass"])
        for price, share in cands:
            p30, p240 = forecast(e, r, matcher, draws, t0, price, share, plans["constant"], 240)
            rows.append([job["seed"], j, *f, price, share, p30, p240])
    np.savez(job["path"], rows=np.array(rows))


def sample(folder, k, budget):
    out = folder / "samples" / "pass{}".format(k)
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for cond in CONDITIONS:
        rules = None
        if k > 1:
            model = json.loads((folder / "model_{}.json".format(k - 1)).read_text())[key(*cond)]
            rules = {h: model[h] for h in HORIZON}
        for i, seed in enumerate(SAMPLE_SEEDS):
            path = out / "{}_{}.npz".format(key(*cond), seed)
            if not path.exists():
                jobs.append(dict(cond=cond, seed=seed, index=i, rules=rules, sources=SOURCES[1 if k == 1 else 2],
                                 path=str(path), **{"pass": k}))
    run_batches(sample_job, jobs, budget)


def run_batches(function, jobs, budget, done=lambda job, result: None, size=16):
    deadline, finished = time.time() + budget, 0
    if jobs:
        with Pool(16) as pool:
            for i in range(0, len(jobs), size):
                if time.time() > deadline:
                    break
                batch = jobs[i:i + size]
                for job, result in zip(batch, pool.map(function, batch, chunksize=1)):
                    done(job, result)
                finished += len(batch)
                print("done", finished, "of", len(jobs), flush=True)
    print("remaining", len(jobs) - finished, flush=True)


# ---------------------------------------------------------------- C3 fit
def fit_rows(rows, sides, column):
    """rows [seed, j, f(7), price, share, p30, p240]; ridge regression of the within-state centred score."""
    f, price, share, y = rows[:, 2:9], rows[:, 9], rows[:, 10], rows[:, column].copy()
    X = (terms(price, share, sides)[:, :, None] * f[:, None, :]).reshape(len(rows), -1)
    _, state = np.unique(rows[:, 0] * 100 + rows[:, 1], return_inverse=True)   # one state per (seed + pass, half-hour)
    counts = np.bincount(state)
    X -= (np.stack([np.bincount(state, X[:, i]) for i in range(X.shape[1])], 1) / counts[:, None])[state]
    y -= (np.bincount(state, y) / counts)[state]
    scale = X.std(0)
    scale[scale == 0] = 1.0
    Z = X / scale
    coef = np.linalg.solve(Z.T @ Z + RIDGE * len(rows) * np.eye(Z.shape[1]), Z.T @ y) / scale
    return coef.reshape(terms(1.0, 0.2, sides).shape[-1], f.shape[1])


def load_samples(folder, k, cond):
    """All passes up to k; a state (seed, half-hour, pass) keeps its own id through column 0."""
    parts = []
    for q in range(1, k + 1):
        for seed in SAMPLE_SEEDS:
            rows = np.load(folder / "samples" / "pass{}".format(q) / "{}_{}.npz".format(key(*cond), seed))["rows"]
            rows = rows.copy()
            rows[:, 0] = rows[:, 0] + 10000 * q
            parts.append(rows)
    return np.concatenate(parts)


def held_job(job):
    """One held-out seed: at each state the rule action against the constant action, 4 forecast streams each."""
    b, sides = job["cond"]
    plans = locked(b, sides)
    rules = {h: Rule(job["model"][h], sides) for h in HORIZON}
    env, rs, matcher = r29.warmed(job["seed"], r29.changes(b, False), plans["constant"])
    out = []
    for j, source, e, r, f in trajectory_states(job, env, rs, matcher, rules):
        t0 = 30 * j
        actions = dict(constant=r29.action(plans["constant"], t0), short=rules["short"].action(f),
                       forward=rules["forward"].action(f))
        total = {name: np.zeros(2) for name in actions}
        for rep in range(4):
            draws = streams(e.num_zone, job["seed"], t0, 100 + rep)
            for name, (price, share) in actions.items():
                total[name] += forecast(e, r, matcher, draws, t0, price, share, plans["constant"], 240)
        out.append([(total["short"] - total["constant"])[0] / 4, (total["forward"] - total["constant"])[1] / 4,
                    float(rules["short"].on_edge(*actions["short"])), float(rules["forward"].on_edge(*actions["forward"]))])
    return np.mean(out, 0).tolist()


def fit(folder, k):
    model, report = {}, {}
    for cond in CONDITIONS:
        rows = load_samples(folder, k, cond)
        model[key(*cond)] = {h: fit_rows(rows, cond[1], 11 if h == "short" else 12).tolist() for h in HORIZON}
    with Pool(16) as pool:
        for cond in CONDITIONS:
            jobs = [dict(cond=cond, seed=s, index=i, model=model[key(*cond)], sources=SOURCES[1 if k == 1 else 2])
                    for i, s in enumerate(HELD_SEEDS)]
            values = np.array(pool.map(held_job, jobs, chunksize=1))
            mean, se = values.mean(0), values.std(0, ddof=1) / np.sqrt(len(values))
            report[key(*cond)] = dict(short_gain=[mean[0], se[0]], forward_gain=[mean[1], se[1]],
                                      short_edge=mean[2], forward_edge=mean[3],
                                      samples=len(load_samples(folder, k, cond)))
            print(k, key(*cond), {n: np.round(v, 3).tolist() if isinstance(v, list) else round(float(v), 3)
                                  for n, v in report[key(*cond)].items()}, flush=True)
    (folder / "model_{}.json".format(k)).write_text(json.dumps(model))
    (folder / "heldout_{}.json".format(k)).write_text(json.dumps(report, indent=1))


# ---------------------------------------------------------------- evaluating a plan or a rule for one day
def surprised(seed):
    """Test demand times a lognormal factor per origin and 2-hour block (log-sd 0.3), same daily total (round 30 rule)."""
    return r30.scaled_demand(r29.rates()[0], np.random.default_rng([33, seed]))


def day_job(job):
    """One measured day after one warm-up day.  job: seed, cond, plan, theta (locked plans) or model (rules),
    fixed (per half-hour state vectors replacing the observed one), own (warm with the plan itself), random."""
    b, sides = job["cond"]
    env, _, matcher = r29.make(job["seed"], r29.changes(b, False))
    day, warm = r29.rates()
    if job.get("random"):
        day = surprised(job["seed"])
    seen = []
    if job.get("model") is None:
        policy = ev.StaticPolicy(env.num_zone, job["theta"][0], job["theta"][1])
    else:
        rule, state = Rule(job["model"], sides), {}

        def act(environment, t):
            if t % 30 == 0:
                f = features(environment, t)
                if job.get("fixed") is not None:
                    f = np.asarray(job["fixed"][(t % 1440) // 30])
                state["action"] = rule.action(f)
                seen.append((f, state["action"], rule.on_edge(*state["action"])))
            price, share = state["action"]
            return np.full(environment.num_zone, price), np.full(environment.num_zone, share)

        policy = ev.FunctionPolicy(act)
    constant = locked(b, sides)["constant"]
    first = policy if job.get("own") else ev.StaticPolicy(env.num_zone, constant[0], constant[1])
    records = ev.simulate(env, policy, day, job["seed"], matcher, warmup_rates=warm, warmup_policy=first)
    m = ev.summarize(records, len(r29.MARKET["vp"]))
    total = lambda k: float(sum(r[k] for r in records))
    out = dict(profit=m["profit"], price=m["mean_price"], share=m["mean_share"], online=m["mean_active"] / len(r29.MARKET["vp"]),
               utilisation=total("busy") / total("active"), completion=total("served") / total("entered"),
               orders=m["orders"], driver_income=m["driver_income"], consumer_surplus=m["consumer_surplus"])
    if seen:
        measured = seen[-48:]
        out.update(states=[f.tolist() for f, _, _ in measured], edge=float(np.mean([x[2] for x in measured])))
    return out


def plan_job(folder, k, cond, plan, seed, fixed=None, **extra):
    """plan: constant | H30 | H240 | short | forward | short_fixed | forward_fixed."""
    job = dict(cond=cond, plan=plan, seed=seed, **extra)
    if plan in ("constant", "H30", "H240"):
        job["theta"] = locked(*cond)[plan]
    else:
        h = plan.split("_")[0]
        job["model"] = json.loads((folder / "model_{}.json".format(k)).read_text())[key(*cond)][h]
        if plan.endswith("_fixed"):
            job["fixed"] = fixed["{}|{}".format(key(*cond), h)]
    return job


def evaluate_set(path, folder, k, spec, seeds, budget, fixed=None):
    """spec: [(cond, plan, extra)] -> json {"cond|plan": {seed: metrics}}; resumable."""
    data = json.loads(path.read_text()) if path.exists() else {}
    jobs = [plan_job(folder, k, cond, plan, seed, fixed, **extra) for cond, plan, extra in spec for seed in seeds
            if str(seed) not in data.get("{}|{}".format(key(*cond), plan), {})]

    def keep(job, result):
        data.setdefault("{}|{}".format(key(*job["cond"]), job["plan"]), {})[str(job["seed"])] = result

    deadline = time.time() + budget
    for i in range(0, len(jobs), 320):                       # save every 320 days
        if time.time() > deadline:
            break
        batch = jobs[i:i + 320]
        run_batches(day_job, batch, budget, keep, size=len(batch))
        path.write_text(json.dumps(data))
    print("left", sum(str(s) not in data.get("{}|{}".format(key(*c), p), {}) for c, p, _ in spec for s in seeds), flush=True)
    return data


def final_pass(folder):
    return max(int(p.stem.split("_")[1]) for p in folder.glob("model_*.json"))


def pilot(folder, k, budget):
    spec = [(cond, plan, {}) for cond in CONDITIONS for plan in ("constant", "H30", "H240", "short", "forward")]
    data = evaluate_set(folder / "pilot_{}.json".format(k), folder, k, spec, PILOT_SEEDS, budget)
    if len(data) < len(spec) or any(len(v) < len(PILOT_SEEDS) for v in data.values()):
        return
    fixed, report = {}, {}
    for cond in CONDITIONS:
        profit = {plan: np.mean([d["profit"] for d in data["{}|{}".format(key(*cond), plan)].values()])
                  for plan in ("constant", "H30", "H240", "short", "forward")}
        report[key(*cond)] = dict(profit, gate1=profit["forward"] / profit["constant"],
                                  edge={h: np.mean([d["edge"] for d in data["{}|{}".format(key(*cond), h)].values()])
                                        for h in HORIZON})
        for h in HORIZON:
            fixed["{}|{}".format(key(*cond), h)] = np.mean(
                [d["states"] for d in data["{}|{}".format(key(*cond), h)].values()], 0).tolist()
        print(key(*cond), {n: round(float(v), 4) for n, v in report[key(*cond)].items() if n != "edge"},
              {n: round(float(v), 3) for n, v in report[key(*cond)]["edge"].items()}, flush=True)
    (folder / "fixed_{}.json".format(k)).write_text(json.dumps(fixed))
    (folder / "gate1_{}.json".format(k)).write_text(json.dumps(report, indent=1))


def direct_job(job):
    """C4 gate 2: the short-sighted platform that simulates every candidate at every half-hour (8 forecasts each)."""
    b = job["behaviour"]
    constant = locked(b, 2)["constant"]
    env, rs, matcher = r29.warmed(job["seed"], r29.changes(b, False), constant)
    day = r29.rates()[0]
    cands = [(p, s) for p in np.round(np.arange(1.0, 2.41, 0.2), 2) for s in DIRECT_SHARES]
    profit, chosen = 0.0, []
    for t in range(1440):
        if t % 30 == 0:
            draws = [streams(env.num_zone, job["seed"], t, 9, rep) for rep in range(8)]
            values = [sum(forecast(env, rs, matcher, d, t, p, s, constant, 30)[0] for d in draws) for p, s in cands]
            act = cands[int(np.argmax(values))]
            chosen.append(act)
        profit += r29.minute(env, rs, matcher, day[t], *act)
    return dict(profit=profit, price=float(np.mean([a[0] for a in chosen])), share=float(np.mean([a[1] for a in chosen])))


def direct(folder, budget):
    path = folder / "direct.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    jobs = [dict(behaviour=b, seed=s) for b in BEHAVIOURS for s in PILOT_SEEDS[:10]
            if str(s) not in data.get(b, {})]

    def keep(job, result):
        data.setdefault(job["behaviour"], {})[str(job["seed"])] = result
        path.write_text(json.dumps(data))

    run_batches(direct_job, jobs, budget, keep)


def evaluation(folder, k, name, budget):
    fixed = json.loads((folder / "fixed_{}.json".format(k)).read_text())
    if name == "main":
        spec = [(cond, plan, {}) for cond in CONDITIONS for plan in PLANS]
    elif name == "own":
        spec = [((b, 2), plan, dict(own=True)) for b in BEHAVIOURS for plan in PLANS]
    else:
        spec = [((b, 2), plan, dict(random=True)) for b in BEHAVIOURS for plan in PLANS]
    evaluate_set(folder / "eval_{}.json".format(name), folder, k, spec, EVAL_SEEDS, budget, fixed)


# ---------------------------------------------------------------- B controls
def fork_closed(job):
    """B1: fork_scores, but 30 minutes after the replaced half-hour the reference state (with its random numbers) returns."""
    theta, H, starts, cands = job["theta"], job["H"], job["starts"], job["candidates"]
    env, rs, matcher = r29.warmed(job["seed"], job["changes"], theta)
    day = r29.rates()[0]
    wanted = set(starts) | {t + 30 for t in starts if H > 30}
    saved, base = {}, np.zeros(max(starts) + H)
    for t in range(len(base)):
        if t in wanted:
            saved[t] = r29.clone(env, rs)
        base[t] = r29.minute(env, rs, matcher, day[t % 1440], *r29.action(theta, t))
    out = np.zeros((len(starts), len(cands[0]), 2))
    for i, t0 in enumerate(starts):
        k = t0 // 360
        for c, (price, share) in enumerate(cands[k]):
            if (price, share) == (theta[0][k], theta[1][k]):
                continue
            env1, rs1, _ = r29.clone(*saved[t0][:2])
            np.random.set_state(saved[t0][2])
            profit = []
            for t in range(t0, t0 + H):
                if t == t0 + 30:
                    env1, rs1, _ = r29.clone(*saved[t][:2])
                    np.random.set_state(saved[t][2])
                profit.append(r29.minute(env1, rs1, matcher, day[t % 1440],
                                         *((price, share) if t < t0 + 30 else r29.action(theta, t))))
            diff = np.array(profit) - base[t0:t0 + H]
            out[i, c] = diff[:30].sum(), diff[30:].sum()
    return out


def fork_noise(job):
    """B2: the first 30 minutes are the candidate's real difference; the later minutes are the profit difference of two
    independent random trajectories from the reference state at t0 + 30, unrelated to the candidate."""
    theta, H, starts, cands = job["theta"], job["H"], job["starts"], job["candidates"]
    env, rs, matcher = r29.warmed(job["seed"], job["changes"], theta)
    day = r29.rates()[0]
    wanted = set(starts) | {t + 30 for t in starts}
    saved, base = {}, np.zeros(max(starts) + 30)
    for t in range(len(base) + 1):
        if t in wanted:
            saved[t] = r29.clone(env, rs)
        if t < len(base):
            base[t] = r29.minute(env, rs, matcher, day[t % 1440], *r29.action(theta, t))
    mark = zlib.crc32(json.dumps(theta).encode())
    out = np.zeros((len(starts), len(cands[0]), 2))
    for i, t0 in enumerate(starts):
        k = t0 // 360
        for c, (price, share) in enumerate(cands[k]):
            if (price, share) != (theta[0][k], theta[1][k]):
                env1, rs1, _ = r29.clone(*saved[t0][:2])
                np.random.set_state(saved[t0][2])
                out[i, c, 0] = sum(r29.minute(env1, rs1, matcher, day[t % 1440], price, share)
                                   for t in range(t0, t0 + 30)) - base[t0:t0 + 30].sum()
            later = []
            for arm in (0, 1):
                env2, rs2 = branch(*saved[t0 + 30][:2], streams(env.num_zone, job["seed"], t0, c, arm, mark))
                later.append(sum(r29.minute(env2, rs2, matcher, day[t % 1440], *r29.action(theta, t))
                                 for t in range(t0 + 30, t0 + H)))
            out[i, c, 1] = later[0] - later[1]
    return out


def copy_constants(folder, names):
    for sub in ("constant", "search", "eval"):
        (folder / sub).mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / "constant" / (name + ".json")).write_text((BASE_C / "constant" / (name + ".json")).read_text())


def control_1(folder, budget):
    folder = folder / "b1"
    copy_constants(folder, ["{}_2_0".format(b) for b in BEHAVIOURS])
    deadline = time.time() + budget
    r29.fork_scores = fork_closed
    with Pool(16) as pool:
        check = folder / "check.json"
        if not check.exists():
            out = {}
            starts = [360 * k + 60 + 120 * j for k in range(4) for j in range(3)]
            for b, sides in CONDITIONS:
                theta = locked(b, sides)["constant"]
                cands = r29.candidates_of(theta, sides)
                job = dict(seed=101, changes=r29.changes(b, False), theta=theta, starts=starts, candidates=cands)
                short, far = pool.map(fork_closed, [dict(job, H=30), dict(job, H=240)])
                out[key(b, sides)] = dict(max_difference=float(np.abs(far.sum(-1) - short.sum(-1)).max()),
                                          largest_score=float(np.abs(short).max()))
                print("check", b, sides, out[key(b, sides)], flush=True)
            check.write_text(json.dumps(out, indent=1))
        assert all(v["max_difference"] < 1e-6 for v in json.loads(check.read_text()).values())
        for b in BEHAVIOURS:
            for H in (30, 240):
                if not r29.search(pool, folder, "{}:2:0:{}:constant".format(b, H), deadline):
                    print("remaining search", flush=True)


def control_2(folder, budget):
    folder = folder / "b2"
    copy_constants(folder, ["{}_2_0".format(b) for b in BEHAVIOURS])
    deadline = time.time() + budget
    r29.fork_scores = fork_noise
    with Pool(16) as pool:
        done = [r29.search(pool, folder, "{}:2:0:240:constant".format(b), deadline) for b in BEHAVIOURS]
        if not all(done):
            print("remaining search", done.count(False), flush=True)      # run.sh calls again
            return
        out = {}
        for b in BEHAVIOURS:
            plans = dict(constant=locked(b, 2)["constant"], H30=locked(b, 2)["H30"],
                         noise=json.loads((folder / "search" / "{}_2_0_240_constant.json".format(b)).read_text())["final"])
            out[b] = {}
            for name, theta in plans.items():
                days = pool.map(r29.evaluate_day, [dict(seed=s, changes=r29.changes(b, False), theta=theta)
                                                   for s in r29.EVAL_SEEDS], chunksize=1)
                out[b][name] = dict(theta=theta, profit=[d["profit"] for d in days])
            print(b, {n: round(float(np.mean(v["profit"]))) for n, v in out[b].items()}, flush=True)
        (folder / "eval.json").write_text(json.dumps(out))


# ---------------------------------------------------------------- A: the solver on known answers
def a1():
    """Two-stage toy environment through the official fork_scores: paying 200 more now brings n more orders worth 10."""
    class Toy:
        def __init__(self, n, arrives):
            self.t, self.high, self.n, self.arrives = 0, False, n, arrives

    def minute(env, rs, matcher, rate, price, share):
        profit = 0.0
        if env.t == 0 and share > 0.25:
            env.high, profit = True, -200.0
        if env.t == env.arrives and env.high:
            profit += 10.0 * env.n
        env.t += 1
        return profit

    keep = r29.minute, r29.clone, r29.warmed
    r29.minute = minute
    r29.clone = lambda env, rs: (copy_of(env), rs, np.random.get_state())

    def copy_of(env):
        new = Toy(env.n, env.arrives)
        new.t, new.high = env.t, env.high
        return new

    out = []
    theta = [[1.0] * 4, [0.2] * 4]
    for arrives in (90, 270):
        for n in (0, 5, 10, 15, 19, 20, 21, 25, 30, 40):
            r29.warmed = lambda seed, ch, th, n=n, arrives=arrives: (Toy(n, arrives), None, None)
            row = dict(orders=n, arrives=arrives)
            for H in (30, 240):
                score = r29.fork_scores(dict(seed=1, changes={}, theta=theta, H=H, starts=[0],
                                             candidates=[[(1.0, 0.2), (1.0, 0.3)]] * 4))[0, 1].sum()
                row["H{}".format(H)] = dict(score_of_high=float(score),
                                            choice="high" if score > 0 else "low" if score < 0 else "tie")
            expected = "low" if arrives == 270 or n < 20 else "high" if n > 20 else "tie"
            row["pass"] = row["H30"]["choice"] == "low" and row["H240"]["choice"] in (expected,) + (("low", "high") if expected == "tie" else ())
            out.append(row)
    r29.minute, r29.clone, r29.warmed = keep
    return out


def steps(value, theta, sides, iterations, noise=None):
    """The official search step (candidates_of, best_step, moved) on a function value(price, share); mean of the last 3."""
    path = []
    for _ in range(iterations):
        cands = r29.candidates_of(theta, sides)
        scores = np.array([[value(p, s) for p, s in cands[k]] for k in range(4)])
        if noise is not None:
            scores = scores + noise[1].normal(0.0, noise[0], scores.shape)
        theta = r29.moved(theta, sides, r29.best_step(theta, sides, cands, scores))
        path.append(theta)
    return np.mean(path[-3:], axis=0)


def a2():
    ranges = {"price": (1, (1.0, 3.5)), "share": (2, (0.15, 0.75)), "price_two_sided": (2, (0.5, 3.5))}
    functions = {"b{}".format(b): (lambda x, b=b: -1000 * x ** 2 + b * x, min(b / 2000, 1.0))
                 for b in (0, 200, 500, 1000, 1500, 1800, 2000, 2500)}
    functions["asymmetric"] = (lambda x: 3000 * x * np.exp(-x / 0.35), 0.35)
    noise_sd = {1: 25.0, 2: 50.0}
    out = []
    for axis, (sides, (lo, hi)) in ranges.items():
        for name, (f, best) in functions.items():
            grid_x = f(np.linspace(0, 1, 2001))
            span = float(grid_x.max() - grid_x.min())
            coordinate = 1 if axis == "share" else 0
            value = lambda p, s: float(f(((s if coordinate else p) - lo) / (hi - lo)))
            for x0 in (0.1, 0.5, 0.9):
                v0 = lo + x0 * (hi - lo)
                theta = [[1.5] * 4, [v0] * 4] if coordinate else [[v0] * 4, [r29.DELTA / v0 if sides == 1 else 0.3] * 4]
                for iterations in (8, 16):
                    row = dict(axis=axis, function=name, start=x0, iterations=iterations, optimum=best)
                    x = (steps(value, theta, sides, iterations)[coordinate] - lo) / (hi - lo)
                    row.update(error=float(np.abs(x - best).max()), loss_share=float((f(best) - np.mean(f(x))) / span))
                    rng = np.random.default_rng([33, len(out)])
                    errors, losses = [], []
                    for _ in range(200):
                        x = (steps(value, theta, sides, iterations, (noise_sd[sides], rng))[coordinate] - lo) / (hi - lo)
                        errors.append(np.abs(x - best).max())
                        losses.append((f(best) - np.mean(f(x))) / span)
                    row.update(noisy_error_median=float(np.median(errors)), noisy_error_q95=float(np.percentile(errors, 95)),
                               noisy_loss_mean=float(np.mean(losses)))
                    out.append(row)
    return out


def a3():
    out = []
    for b, sides in CONDITIONS:
        for H in (30, 240):
            d = json.loads((BASE_C / "search" / "{}_{}_0_{}_constant.json".format(b, sides, H)).read_text())
            after = np.array([r["after"] for r in d["iterations"]])            # [iterations, (price, share), periods]
            change = np.diff(after[-4:], axis=0)
            net = after[-1] - after[-4]
            out.append(dict(behaviour=b, sides=sides, H=H, max_step_price=np.abs(change[:, 0]).max(1).tolist(),
                            max_step_share=np.abs(change[:, 1]).max(1).tolist(), net_price=net[0].tolist(),
                            net_share=net[1].tolist()))
    return out


def a4():
    """The official search step on the two-period model (first period searched, second period solved exactly)."""
    market = ts.DEFAULT
    out = []
    for beta, sides in (((1.0, 0.0), 1), ((1.0, 0.25), 2)):
        exact = ts.four_cells(beta)[sides]
        lo, hi = r29.PRICE_BOUNDS[sides]
        second = {}

        def later(n2, b):
            if (round(n2, 9), b) not in second:
                second[(round(n2, 9), b)] = max(
                    ts.period(market["lam"][1], n2, p, w, b[0], market)[0]
                    for w in ((ts.W_STD,) if sides == 1 else market["rewards"]) for p in market["prices"])
            return second[(round(n2, 9), b)]

        def both(price, share, b):
            """(period-1 profit, two-period profit) of a first-period action in simulator coordinates."""
            p = 4.0 + 10.0 * (price - lo) / (hi - lo)
            w = ts.W_STD if sides == 1 else 3.0 + 7.0 * (share - 0.15) / 0.6
            profit, matched = ts.period(market["lam"][0], market["n1"], p, w, b[0], market)
            return profit, profit + later(ts.next_supply(market["n1"], matched, w, b[1], market), b)

        for x0 in (0.5, 0.1, 0.9):
            found = {}
            for label, b in (("fr", (0.0, 0.0)), ("beta", beta)):
                for h, column in (("S", 0), ("D", 1)):
                    price = lo + x0 * (hi - lo)
                    theta = [[price] * 4, [r29.DELTA / price if sides == 1 else 0.15 + 0.6 * x0] * 4]
                    final = steps(lambda p, s: both(p, s, b)[column], theta, sides, 16)
                    found["{}_{}".format(h, label)] = float(np.mean([both(final[0][k], final[1][k], b)[1] for k in range(4)]))
            B = {h: found[h + "_beta"] - found[h + "_fr"] for h in ("S", "D")}
            out.append(dict(beta=beta, sides=sides, start=x0, profits=found, exact_profits=exact["profits"], I=B["D"] - B["S"],
                            exact_I=exact["I"], same_sign=bool((B["D"] - B["S"]) * exact["I"] > 0),
                            error=B["D"] - B["S"] - exact["I"]))
    return out


def a5():
    """Exhaustive grid on the round-31 same-state scores: points chosen on one half of the seeds, judged on the other."""
    halves = (range(101, 117), range(117, 133))
    out = []
    for source in BEHAVIOURS:
        data = {s: np.load(RUNS / "r31" / "b" / "{}_{}.npz".format(source, s)) for h in halves for s in h}
        for b, sides in CONDITIONS:
            cands = r31.candidates(sides)
            price, share = np.array([c[0] for c in cands]), np.array([c[1] for c in cands])
            forms = {"quadratic": [np.ones_like(price), price, price ** 2] + ([share, share ** 2, price * share] if sides == 2 else []),
                     "cubic": [np.ones_like(price), price, price ** 2, price ** 3] + ([share, share ** 2, price * share] if sides == 2 else [])}
            mean = [np.mean([data[s][key(b, sides)] for s in h], 0) for h in halves]      # [states, candidates, 2]
            for column, horizon in enumerate(("short", "forward")):
                for name, columns in forms.items():
                    X = np.stack(columns, 1)
                    rows = []
                    for k in range(4):
                        for a, z in ((0, 1), (1, 0)):
                            ya, yz = mean[a][6 * k:6 * k + 6, :, column].mean(0), mean[z][6 * k:6 * k + 6, :, column].mean(0)
                            fitted = int(np.argmax(X @ np.linalg.lstsq(X, ya, rcond=None)[0]))
                            chosen = int(np.argmax(ya))
                            rows.append([yz[chosen] - yz[fitted], yz.max() - yz[fitted], yz.max() - yz[chosen], yz.max()])
                    r = np.mean(rows, 0)
                    out.append(dict(source=source, behaviour=b, sides=sides, horizon=horizon, form=name,
                                    loss_of_fit_against_grid_choice=float(r[0]), fit_below_half_best=float(r[1]),
                                    grid_choice_below_half_best=float(r[2]), best_score=float(r[3])))
    return out


def part_a(folder):
    out = {}
    for name, function in (("a1", a1), ("a3", a3), ("a4", a4), ("a5", a5), ("a2", a2)):
        out[name] = function()
        (folder / "a.json").write_text(json.dumps(out, indent=1))
        print(name, "done", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["a", "b1", "b2", "sample", "fit", "pilot", "direct", "eval"])
    ap.add_argument("--dir", default=str(RUNS / "r33"))
    ap.add_argument("--pass", dest="k", type=int, default=0, help="sampling / fitting pass (pilot, eval: the last fitted)")
    ap.add_argument("--set", default="main", choices=["main", "own", "random"])
    ap.add_argument("--budget", type=float, default=1400, help="seconds after which no new batch starts")
    a = ap.parse_args()
    folder = Path(a.dir).resolve()
    (folder / "scratch").mkdir(parents=True, exist_ok=True)
    r29.load_market(folder / "scratch" / "{}_{}_{}".format(a.part, a.k, a.set))
    k = a.k or (final_pass(folder) if a.part in ("pilot", "eval") else 1)
    if a.part == "a":
        part_a(folder)
    elif a.part == "b1":
        control_1(folder, a.budget)
    elif a.part == "b2":
        control_2(folder, a.budget)
    elif a.part == "sample":
        sample(folder, k, a.budget)
    elif a.part == "fit":
        fit(folder, k)
    elif a.part == "pilot":
        pilot(folder, k, a.budget)
    elif a.part == "direct":
        direct(folder, a.budget)
    else:
        evaluation(folder, k, a.set, a.budget)


if __name__ == "__main__":
    main()
