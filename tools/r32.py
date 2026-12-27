#!/usr/bin/env python
"""Round 32: 8x8 and 12x12 grids built from the 4x4 market by fixed rules, their checks, and evaluation with usage measures.

  python tools/r32.py --part build                       -> ../scenarios/r32_g16, r32_g64, r32_g144
  python tools/r32.py --part check    --size g64         -> online rate by share, utilisation, completion, profit
  python tools/r32.py --part time     --size g64         -> one simulated day in one process, peak memory
  python tools/r32.py --part transfer --size g64         -> the 16-zone plans of round 30 put on the large grid unchanged
  python tools/r32.py --part evaluate --size g64 --sides 2 --dir <out>   -> plans of the search on the evaluation seeds
The searches are tools/r29.py with --market ../scenarios/r32_<size> --seeds <n>."""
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

SCENARIOS = r29.ROOT.parent / "scenarios"
RUNS = r29.ROOT.parent / "artifacts" / "v2_runs"
BASE = SCENARIOS / "supply_binding"
SIDE_OF = dict(g16=4, g64=8, g144=12)
FOLD = (0, 1, 2, 3, 3, 2, 1, 0, 0, 1, 2, 3)          # row / column of a large grid -> row / column of the 4x4 market
EVAL_COUNT = dict(g16=100, g64=50, g144=30)
BEHAVIOURS = ("rational", "both_mid")


def manhattan(n):
    r, c = np.divmod(np.arange(n * n), n)
    return (np.abs(r[:, None] - r[None, :]) + np.abs(c[:, None] - c[None, :])).astype(float)


def distance_shares():
    """Distribution of the trip distance 0..6 over all orders of the 4x4 market (its realised test day)."""
    td, demand = np.load(BASE / "td.npy"), np.load(BASE / "dd_test.npy").sum(0)
    return np.array([demand[td == d].sum() for d in range(7)]) / demand.sum()


def destination_matrix(td, shares):
    """[origin, destination]: distance drawn from ``shares`` (renormalised over the distances the origin has), then uniform."""
    out = np.zeros_like(td)
    for o in range(len(td)):
        rings = [np.flatnonzero(td[o] == d) for d in range(7)]
        total = sum(shares[d] for d in range(7) if len(rings[d]))
        for d, ring in enumerate(rings):
            if len(ring):
                out[o, ring] = shares[d] / total / len(ring)
    return out


def build():
    shares = distance_shares()
    for name, n in SIDE_OF.items():
        td = manhattan(n)
        if n == 4:
            assert np.array_equal(td, np.load(BASE / "td.npy")) and np.array_equal(td, np.load(BASE / "tt.npy"))
        source = np.array([4 * FOLD[r] + FOLD[c] for r in range(n) for c in range(n)])
        to = destination_matrix(td, shares)
        target = SCENARIOS / "r32_{}".format(name)
        target.mkdir(exist_ok=True)
        np.save(target / "td.npy", td)
        np.save(target / "tt.npy", td)
        for part in ("dd_train", "dd_test"):
            by_origin = np.load(BASE / (part + ".npy")).sum(2)[:, source]          # [minute, zone]
            np.save(target / (part + ".npy"), by_origin[:, :, None] * to[None])
        vp = np.tile(np.load(BASE / "vp.npy"), n * n // 16)
        np.save(target / "vp.npy", vp)
        demand = np.load(target / "dd_test.npy")
        meta = dict(name=target.name, built_from="supply_binding", zones=n * n, vehicles=len(vp),
                    dd_test_total=float(demand.sum()), dd_test_per_zone=float(demand.sum() / (n * n)),
                    vehicles_per_zone=len(vp) / (n * n), mean_trip=float((demand.sum(0) * td).sum() / demand.sum()),
                    distance_shares=shares.tolist())
        (target / "scenario.json").write_text(json.dumps(meta, indent=2))
        print(json.dumps(meta))


def load(size, scratch):
    r29.load_market(scratch, str(SCENARIOS / "r32_{}".format(size)))
    return r29.MARKET["td"].shape[0]


def full_day(job):
    """One evaluation day (warm-up with the same plan) -> profit, online rate, utilisation, completion, mean price / share."""
    env, _, matcher = r29.make(job["seed"], job["changes"])
    theta = job["theta"]
    policy = r29.ev.StaticPolicy(env.num_zone, theta[0], theta[1])
    day, warm = r29.rates()
    records = r29.ev.simulate(env, policy, day, job["seed"], matcher, warmup_rates=warm)
    n = len(r29.MARKET["vp"])
    m = r29.ev.summarize(records, n)
    total = lambda key: float(sum(r[key] for r in records))
    return dict(profit=m["profit"], online=m["mean_active"] / n, orders=m["orders"], driver_income=m["driver_income"],
                consumer_surplus=m["consumer_surplus"], utilisation=total("busy") / total("active"),
                completion=total("served") / total("entered"))


def check(size, folder):
    zones = load(size, folder / "scratch" / "check_{}".format(size))
    out = {}
    with Pool(16) as pool:
        for b in BEHAVIOURS:
            for share in (0.15, 0.30, 0.55):
                theta = [[1.425] * 4, [share] * 4]
                days = pool.map(full_day, [dict(seed=s, changes=r29.changes(b, False), theta=theta) for s in r29.EVAL_SEEDS[:4]])
                row = {k: float(np.mean([d[k] for d in days])) for k in days[0]}
                row["profit_per16"] = row["profit"] / (zones / 16)
                out["{}|{:.2f}".format(b, share)] = row
                print(size, b, share, {k: round(v, 3) for k, v in row.items()}, flush=True)
    (folder / "check_{}.json".format(size)).write_text(json.dumps(out, indent=1))


def timing(size, folder):
    zones = load(size, folder / "scratch" / "time_{}".format(size))
    env, rs, matcher = r29.make(101, r29.changes("both_mid", False))
    day = r29.rates()[0]
    t0 = time.time()
    for t in range(1440):
        r29.minute(env, rs, matcher, day[t], 1.425, 0.30)
    seconds = time.time() - t0
    t0 = time.time()
    for _ in range(20):
        r29.clone(env, rs)
    out = dict(zones=zones, vehicles=len(r29.MARKET["vp"]), seconds_per_day=seconds, clone_seconds=(time.time() - t0) / 20,
               peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2)
    (folder / "time_{}.json".format(size)).write_text(json.dumps(out, indent=1))
    print(out, flush=True)


def transfer(size, folder):
    zones = load(size, folder / "scratch" / "transfer_{}".format(size))
    out = {}
    with Pool(8) as pool:
        for b in BEHAVIOURS:
            plans = json.loads((RUNS / "r30" / "base_c" / "eval" / "{}_2_0.json".format(b)).read_text())
            out[b] = {}
            for name in ("constant", "H30", "H240"):
                days = pool.map(full_day, [dict(seed=s, changes=r29.changes(b, False), theta=plans[name]["theta"])
                                           for s in r29.EVAL_SEEDS[:4]])
                out[b][name] = [d["profit"] / (zones / 16) for d in days]
            gain = np.subtract(out[b]["H240"], out[b]["H30"])
            print(size, b, "G per 16 zones", round(float(gain.mean())), [round(float(x)) for x in gain], flush=True)
    (folder / "transfer_{}.json".format(size)).write_text(json.dumps(out, indent=1))


def evaluate(size, folder, sides, budget):
    """constant, H30 and H240 of every behaviour on the evaluation seeds of this size; resumable."""
    load(size, folder / "scratch" / "eval_{}_{}".format(size, sides))
    deadline = time.time() + budget
    seeds = r29.EVAL_SEEDS[:EVAL_COUNT[size]]
    left = 0
    with Pool(16) as pool:
        for b in BEHAVIOURS:
            path = folder / "eval" / "{}_{}_0.json".format(b, sides)
            path.parent.mkdir(exist_ok=True)
            data = json.loads(path.read_text()) if path.exists() else {}
            for name, theta in r29.plans_of(folder, b, sides, False).items():
                if name == "joint":
                    continue
                row = data.get(name)
                if row is None or row["theta"] != theta:
                    row = data[name] = dict(theta=theta, days={})
                todo = [s for s in seeds if str(s) not in row["days"]]
                for k in range(0, len(todo), 16):
                    if time.time() > deadline:
                        break
                    part = todo[k:k + 16]
                    for seed, value in zip(part, pool.map(full_day, [dict(seed=s, changes=r29.changes(b, False), theta=theta)
                                                                     for s in part], chunksize=1)):
                        row["days"][str(seed)] = value
                    path.write_text(json.dumps(data))
                left += sum(str(s) not in row["days"] for s in seeds)
                if row["days"]:
                    print(b, sides, name, len(row["days"]), round(np.mean([d["profit"] for d in row["days"].values()])), flush=True)
    print("remaining", left, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["build", "check", "time", "transfer", "evaluate"])
    ap.add_argument("--size", default="g16", choices=list(SIDE_OF))
    ap.add_argument("--sides", type=int, default=2)
    ap.add_argument("--dir", default=str(RUNS / "r32"))
    ap.add_argument("--budget", type=float, default=1400)
    a = ap.parse_args()
    folder = Path(a.dir).resolve()
    if a.part == "build":
        build()
    elif a.part == "check":
        check(a.size, folder)
    elif a.part == "time":
        timing(a.size, folder)
    elif a.part == "transfer":
        transfer(a.size, folder)
    else:
        evaluate(a.size, folder, a.sides, a.budget)
