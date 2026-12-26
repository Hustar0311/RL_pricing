#!/usr/bin/env python
"""Round 31: same-state comparison over a wide price range (B), demand scaled by 0.7 / 1.3 (C), timing at larger scale (D).

  python tools/r31.py --part demand                    -> ../scenarios/r31_d07, r31_d13
  python tools/r31.py --part states --dir <out>        -> B: scores of every candidate from the same frozen states (resumable)
  python tools/r31.py --part usage  --dir <out>        -> C: utilisation, online rate, completion under the constant solutions
  python tools/r31.py --part timing --dir <out> --setting N30   -> D: one simulated day, one process
The searches themselves are tools/r29.py (horizon 10 added in round 31)."""
import argparse
import json
import resource
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r29  # noqa: E402

BASE = r29.ROOT.parent / "scenarios" / "supply_binding"
LEVELS = dict(d07=0.7, d13=1.3)

SEEDS = tuple(range(101, 133))
STATE_PLAN = (1.5, 0.25)                       # unified plan that generates the states (as round 30)
STATE_TIMES = tuple(60 * j for j in range(24))
PRICES = (0.7, 0.9, 1.1, 1.3, 1.5, 1.7, 2.0, 2.4)
SHARES = (0.15, 0.20, 0.30, 0.40)              # two-sided; one-sided: share = 0.75 / price
BEHAVIOURS = ("rational", "both_mid")


def build_demand():
    for name, factor in LEVELS.items():
        target = r29.ROOT.parent / "scenarios" / "r31_{}".format(name)
        target.mkdir(exist_ok=True)
        for part in ("vp", "td", "tt", "permutation", "permutation2", "dd_train", "dd_test"):
            array = np.load(BASE / (part + ".npy"))
            np.save(target / (part + ".npy"), array * factor if part.startswith("dd_") else array)
        meta = dict(name=target.name, demand_of="supply_binding", demand_factor=factor,
                    dd_test_total=float(np.load(target / "dd_test.npy").sum()))
        (target / "scenario.json").write_text(json.dumps(meta, indent=2))
        print(meta)


def candidates(sides):
    return [(p, s) for p in PRICES for s in SHARES] if sides == 2 else [(p, r29.DELTA / p) for p in PRICES]


def state_scores(job):
    """One seed, one source behaviour: every condition and candidate from the same frozen states.
    -> {condition: [states, candidates, 2]}: profit of the first 30 and of all 240 minutes."""
    theta = [[STATE_PLAN[0]] * 4, [STATE_PLAN[1]] * 4]
    env, rs, matcher = r29.warmed(job["seed"], r29.changes(job["source"], False), theta)
    day = r29.rates()[0]
    saved = []
    for t in range(max(STATE_TIMES) + 1):
        if t in STATE_TIMES:
            saved.append(r29.clone(env, rs))
        r29.minute(env, rs, matcher, day[t], *STATE_PLAN)
    out = {}
    for b in BEHAVIOURS:
        for sides in (1, 2):
            later, cands = job["plans"]["{}:{}".format(b, sides)], candidates(sides)
            rows = np.zeros((len(STATE_TIMES), len(cands), 2))
            for i, t0 in enumerate(STATE_TIMES):
                env0, rs0, state0 = saved[i]
                for c, (price, share) in enumerate(cands):
                    env1, rs1, _ = r29.clone(env0, rs0)
                    env1.chen.update(job["betas"][b])     # drivers keep their status; from here on they decide by the new rule
                    np.random.set_state(state0)
                    profit = [r29.minute(env1, rs1, matcher, day[t % 1440],
                                         *((price, share) if t < t0 + 30 else r29.action(later, t)))
                              for t in range(t0, t0 + 240)]
                    rows[i, c] = sum(profit[:30]), sum(profit)
            out["{}_{}".format(b, sides)] = rows
    return job["source"], job["seed"], out


def states(folder, budget):
    r29.load_market(folder / "scratch" / "states")
    plans = {}
    for b in BEHAVIOURS:
        for sides in (1, 2):
            _, found = r29.chosen(r29.ROOT.parent / "artifacts" / "v2_runs" / "r29", b, sides, False, 240)
            name = max(found, key=lambda s: found[s]["search_profit"])
            plans["{}:{}".format(b, sides)] = found[name]["final"]
    betas = {b: r29.PRESET["beta_points"][b] for b in BEHAVIOURS}
    out = folder / "b"
    out.mkdir(parents=True, exist_ok=True)
    (out / "plans.json").write_text(json.dumps(plans, indent=1))
    todo = [dict(seed=s, source=source, plans=plans, betas=betas) for source in BEHAVIOURS for s in SEEDS
            if not (out / "{}_{}.npz".format(source, s)).exists()]
    deadline = time.time() + budget
    with Pool(16) as pool:
        for k in range(0, len(todo), 16):                     # batches of 16, so that a run can stop and resume
            if time.time() > deadline:
                break
            for source, seed, rows in pool.map(state_scores, todo[k:k + 16], chunksize=1):
                np.savez(out / "{}_{}.npz".format(source, seed), **rows)
            print("done", k + len(todo[k:k + 16]), "of", len(todo), flush=True)
    print("remaining", sum(not (out / "{}_{}.npz".format(s, k)).exists() for s in BEHAVIOURS for k in SEEDS), flush=True)


# ---------------------------------------------------------------- C: what the constant solutions look like
def usage_day(job):
    env, _, matcher = r29.make(job["seed"], job["changes"])
    day, warm = r29.rates()
    policy = r29.ev.StaticPolicy(env.num_zone, job["theta"][0], job["theta"][1])
    records = r29.ev.simulate(env, policy, day, job["seed"], matcher, warmup_rates=warm)
    total = lambda key: float(sum(r[key] for r in records))
    return dict(profit=total("profit"), online=total("active") / len(records) / len(r29.MARKET["vp"]),
                utilisation=total("busy") / total("active"), completion=total("served") / total("entered"),
                entry=total("entered") / total("potential"), orders=total("served"))


def usage(folder):
    """Constant solutions of each demand level (1.0: base_c of round 30), seeds 1001-1100."""
    root = r29.ROOT.parent
    out = {}
    for level, market, source in (("d07", "r31_d07", folder / "d07"), ("d10", None, root / "artifacts" / "v2_runs" / "r30" / "base_c"),
                                  ("d13", "r31_d13", folder / "d13")):
        r29.load_market(folder / "scratch" / "usage_" / level, str(root / "scenarios" / market) if market else None)
        with Pool(16) as inner:          # the pool must be created after the market is loaded
            for b in BEHAVIOURS:
                for sides in (1, 2):
                    c = json.loads((source / "constant" / "{}_{}_0.json".format(b, sides)).read_text())
                    theta = [[c["price"]] * 4, [c["share"]] * 4]
                    days = inner.map(usage_day, [dict(seed=s, changes=r29.changes(b, False), theta=theta)
                                                 for s in r29.EVAL_SEEDS], chunksize=1)
                    row = {k: float(np.mean([d[k] for d in days])) for k in days[0]}
                    out["{}|{}|{}".format(level, b, sides)] = dict(row, price=c["price"], share=c["share"])
                    print(level, b, sides, {k: round(v, 3) for k, v in out["{}|{}|{}".format(level, b, sides)].items()}, flush=True)
    (folder / "usage.json").write_text(json.dumps(out, indent=1))


# ---------------------------------------------------------------- D: timing only
def timing(folder, setting):
    """One measured day (no warm-up) of the existing training setting with the Chen behaviour of the search, one process."""
    import os
    import s1_market
    os.environ.update(T2_R10="1", T2_R10_START="r10/proto2_nyc", T2_PFX="market", T2_VAL_DAYS="8")   # read when t2_run is imported
    import t2_run
    build = t2_run.build

    def of_setting(a):
        a.setting = setting
        if setting in t2_run.NYC:
            os.environ["T2_R10_START"] = "r10/proto2_nyc"
        return build(a)

    t2_run.build = of_setting
    t0 = time.time()
    r29.MARKET = s1_market.load(folder / "scratch" / "timing_{}".format(setting))
    r29.MARKET["config"] = s1_market.config
    load_seconds = time.time() - t0
    n = len(r29.MARKET["vp"])
    t0 = time.time()
    env, rs, matcher = r29.make(101, r29.changes("both_mid", False))
    day = np.asarray(r29.MARKET["test_rates"][:1440])
    make_seconds = time.time() - t0
    t0 = time.time()
    online = 0.0
    for t in range(1440):
        r29.minute(env, rs, matcher, day[t], 1.425, 0.30)
        online += env.active_veh / n
    seconds = time.time() - t0
    t0 = time.time()
    r29.clone(env, rs)
    clone_seconds = time.time() - t0
    out = dict(setting=setting, zones=int(env.num_zone), vehicles=int(n), seconds_per_day=seconds, load_seconds=load_seconds,
               make_seconds=make_seconds, clone_seconds=clone_seconds, online=online / 1440,
               peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2)
    (folder / "timing_{}.json".format(setting)).write_text(json.dumps(out, indent=1))
    print(out, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["demand", "states", "usage", "timing"])
    ap.add_argument("--dir", default=str(r29.ROOT.parent / "artifacts" / "v2_runs" / "r31"))
    ap.add_argument("--setting", default="S1")
    ap.add_argument("--budget", type=float, default=1200, help="states: no new batch of seeds after this many seconds")
    a = ap.parse_args()
    folder = Path(a.dir).resolve()
    if a.part == "demand":
        build_demand()
    elif a.part == "states":
        states(folder, a.budget)
    elif a.part == "usage":
        usage(folder)
    else:
        timing(folder, a.setting)
