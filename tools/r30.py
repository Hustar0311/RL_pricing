#!/usr/bin/env python
"""Round 30: does the round-29 result hold in other markets and at other driver response speeds?

  python tools/r30.py --part markets              -> ../scenarios/r30_m1..m3 (+ demand.json in --dir)
  python tools/r30.py --part reference --dir <out> -> online rate and profit at price 1.425, share 0.30
  python tools/r30.py --part states --dir <out>    -> D: optimal price from the same frozen states under each condition
  python tools/r30.py --part split|review5         -> check of the round-29 review, sections 4 and 5
The searches themselves are tools/r29.py with --market / --override.

New markets: driver reservation profiles by the rule of supply_binding_r1..r3 (benchmark generator, full lognormal redraw with
seed 1..3; r1 and r2 reproduce the existing files, r3 did not exist before), demand = benchmark demand times a lognormal factor
(log-sd 0.3) per origin zone and 2-hour block, seeds 11, 12, 13 (training day drawn first, then test day), each day rescaled
to the benchmark total."""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_scenario as ms  # noqa: E402
import r29  # noqa: E402

BASE = r29.ROOT.parent / "scenarios" / "supply_binding"
MARKETS = {1: 11, 2: 12, 3: 13}
LOG_SD = 0.3


def scaled_demand(base, rng):
    """base [T, origin, destination] -> factor per origin and 120-minute block, same daily total."""
    factor = rng.lognormal(0.0, LOG_SD, (base.shape[1], base.shape[0] // 120))
    out = base * factor.T[np.arange(base.shape[0]) // 120][:, :, None]
    return out * (base.sum() / out.sum())


def build_markets(folder):
    source = r29.ROOT / "grid_small_dynamic" / "4" / "4"
    generated = ms.build(source, 2, 5.0, 3.0, 0.05, 0)
    assert np.allclose(generated["vp"], np.load(BASE / "vp.npy"))
    report = {}
    base = {n: np.load(BASE / (n + ".npy")) for n in ("td", "tt", "dd_train", "dd_test", "permutation", "permutation2")}
    report["base"] = dict(hourly_test=base["dd_test"].sum((1, 2)).reshape(24, 60).sum(1).tolist(),
                          hourly_train=base["dd_train"].sum((1, 2)).reshape(24, 60).sum(1).tolist(),
                          vp_mean=float(np.load(BASE / "vp.npy").mean()), vp_sd=float(np.load(BASE / "vp.npy").std()))
    for k, seed in MARKETS.items():
        vp = ms.resample_profiles(ms.build(source, 2, 5.0, 3.0, 0.05, k)["vp"], np.random.default_rng(k + 1000))
        existing = r29.ROOT.parent / "scenarios" / "supply_binding_r{}".format(k) / "vp.npy"
        if existing.exists():
            assert np.allclose(vp, np.load(existing))
        rng = np.random.default_rng(seed)
        arrays = dict(base, vp=vp, dd_train=scaled_demand(base["dd_train"], rng), dd_test=scaled_demand(base["dd_test"], rng))
        target = r29.ROOT.parent / "scenarios" / "r30_m{}".format(k)
        target.mkdir(exist_ok=True)
        for name, value in arrays.items():
            np.save(target / (name + ".npy"), value)
        meta = dict(name=target.name, demand_of="supply_binding", demand_seed=seed, log_sd=LOG_SD, block_minutes=120,
                    profile_seed=k, vehicles=len(vp), dd_test_total=float(arrays["dd_test"].sum()))
        (target / "scenario.json").write_text(json.dumps(meta, indent=2))
        report["m{}".format(k)] = dict(hourly_test=arrays["dd_test"].sum((1, 2)).reshape(24, 60).sum(1).tolist(),
                                       hourly_train=arrays["dd_train"].sum((1, 2)).reshape(24, 60).sum(1).tolist(),
                                       vp_mean=float(vp.mean()), vp_sd=float(vp.std()))
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "demand.json").write_text(json.dumps(report, indent=1))
    for name, row in report.items():
        print(name, "vp {:.3f}/{:.3f}".format(row["vp_mean"], row["vp_sd"]), "hourly test", [round(x) for x in row["hourly_test"]])


def reference(folder, market, windows):
    """Rational and both_mid, inertia off and on, seeds 201-205 at price 1.425 share 0.30."""
    r29.load_market(folder / "scratch" / "ref", market or None)
    out = {}
    with Pool(16) as pool:
        for window in windows:
            extra = dict(chen_ratio_window=window, driver_decision_period=window) if window else {}
            for b in ("rational", "both_mid"):
                jobs = [dict(seed=s, changes=r29.changes(b, False, **extra), theta=[[1.425] * 4, [0.30] * 4])
                        for s in r29.ev.TEST_SEEDS[:5]]
                days = pool.map(r29.evaluate_day, jobs)
                out["{}|{}".format(b, window or 30)] = {k: float(np.mean([d[k] for d in days])) for k in days[0]}
    name = Path(market).name if market else "base"
    (folder / "reference_{}{}.json".format(name, "_windows" if windows != [None] else "")).write_text(json.dumps(out, indent=1))
    print(name, {k: (round(v["online"], 3), round(v["profit"])) for k, v in out.items()}, flush=True)


# ---------------------------------------------------------------- D: same frozen states, different conditions
STATE_PLAN = (1.5, 0.25)                       # unified plan that generates the states
STATE_TIMES = tuple(60 * j for j in range(24))
STATE_CONDITIONS = [(b, sides, H) for b in ("rational", "both_mid") for sides in (1, 2) for H in (30, 240)]


def state_scores(job):
    """One seed: states from the unified plan run under job["source"], then every condition from the same states.
    -> {condition: [states, candidates]} profit of the H minutes."""
    theta = [[STATE_PLAN[0]] * 4, [STATE_PLAN[1]] * 4]
    env, rs, matcher = r29.warmed(job["seed"], r29.changes(job["source"], False), theta)
    day = r29.rates()[0]
    saved = []
    for t in range(max(STATE_TIMES) + 1):
        if t in STATE_TIMES:
            saved.append(r29.clone(env, rs))
        r29.minute(env, rs, matcher, day[t], *STATE_PLAN)
    out = {}
    for b, sides, H in STATE_CONDITIONS:
        later, betas = job["plans"]["{}:{}:{}".format(b, sides, H)], job["betas"][b]
        centre = [[STATE_PLAN[0]] * 4, [STATE_PLAN[1] if sides == 2 else r29.DELTA / STATE_PLAN[0]] * 4]
        cands = r29.candidates_of(centre, sides)[0]
        rows = np.zeros((len(STATE_TIMES), len(cands)))
        for i, t0 in enumerate(STATE_TIMES):
            env0, rs0, state0 = saved[i]
            for c, (price, share) in enumerate(cands):
                env1, rs1, _ = r29.clone(env0, rs0)
                env1.chen.update(betas)            # drivers keep their status; from here on they decide by the new rule
                np.random.set_state(state0)
                rows[i, c] = sum(r29.minute(env1, rs1, matcher, day[t % 1440],
                                            *((price, share) if t < t0 + 30 else r29.action(later, t)))
                                 for t in range(t0, t0 + H))
        out["{}:{}:{}".format(b, sides, H)] = rows.tolist()
    return out


def optimum(scores, sides):
    """scores [states, candidates] -> [states, 2] (price, share) at the maximum of the fitted quadratic, and on-edge flags."""
    share = STATE_PLAN[1] if sides == 2 else r29.DELTA / STATE_PLAN[0]
    theta = [[STATE_PLAN[0]] * 4, [share] * 4]
    cands = r29.candidates_of(theta, sides)
    steps = []
    for k in range(0, len(scores), 4):
        steps += r29.best_step(theta, sides, cands, scores[k:k + 4])
    steps = np.array(steps)
    price = STATE_PLAN[0] + steps[:, 0]
    shares = share + steps[:, 1] if sides == 2 else r29.DELTA / price
    edge = (np.abs(steps[:, 0]) > 0.2999) | ((np.abs(steps[:, 1]) > 0.0999) if sides == 2 else False)
    return np.stack([price, shares], 1), edge


def states(folder):
    r29.load_market(folder / "scratch" / "states")
    plans = {}
    for b, sides, H in STATE_CONDITIONS:
        _, found = r29.chosen(r29.ROOT.parent / "artifacts" / "v2_runs" / "r29", b, sides, False, H)
        name = max(found, key=lambda s: found[s]["search_profit"])
        plans["{}:{}:{}".format(b, sides, H)] = found[name]["final"]
    betas = {b: r29.PRESET["beta_points"][b] for b in ("rational", "both_mid")}
    out = folder / "d"
    out.mkdir(parents=True, exist_ok=True)
    result = {}
    with Pool(16) as pool:
        for source in ("rational", "both_mid"):
            path = out / "scores_{}.json".format(source)
            if not path.exists():
                rows = pool.map(state_scores, [dict(seed=s, source=source, plans=plans, betas=betas)
                                               for s in r29.SEARCH_SEEDS], chunksize=1)
                path.write_text(json.dumps({k: [r[k] for r in rows] for k in rows[0]}))
            data = {k: np.array(v) for k, v in json.loads(path.read_text()).items()}     # [seeds, states, candidates]
            picks = np.random.default_rng(1).integers(0, len(r29.SEARCH_SEEDS), (500, len(r29.SEARCH_SEEDS)))
            point, draws, edges = {}, {}, {}
            for key, scores in data.items():
                sides = int(key.split(":")[1])
                best, edge = optimum(scores.mean(0), sides)
                point[key], edges[key] = best.mean(0), float(edge.mean())
                draws[key] = np.array([optimum(scores[p].mean(0), sides)[0].mean(0) for p in picks])

            def row(value):
                v, d = value(point), value(draws)
                return [float(v), *map(float, np.percentile(d, [2.5, 97.5]))]

            res = dict(optimum={k: [row(lambda x: x[k][..., i]) for i in (0, 1)] for k in data}, edge_fraction=edges,
                       shift={}, two_minus_one={})
            for H in (30, 240):
                for sides in (1, 2):
                    res["shift"]["{}:{}".format(sides, H)] = [
                        row(lambda x: x["both_mid:{}:{}".format(sides, H)][..., i] - x["rational:{}:{}".format(sides, H)][..., i])
                        for i in (0, 1)]
                res["two_minus_one"][str(H)] = row(
                    lambda x: (x["both_mid:2:{}".format(H)][..., 0] - x["rational:2:{}".format(H)][..., 0])
                    - (x["both_mid:1:{}".format(H)][..., 0] - x["rational:1:{}".format(H)][..., 0]))
            result[source] = res
            print(source, json.dumps(res["shift"]), json.dumps(res["two_minus_one"]), json.dumps(edges), flush=True)
    (out / "result.json").write_text(json.dumps(result, indent=1))


# ---------------------------------------------------------------- check of the round-29 review, sections 4 and 5
def split(folder):
    """Section 4: forward plan with price and / or share replaced by the short-sighted one, 100 seeds, two-sided."""
    r29.load_market(folder / "scratch" / "split")
    r = r29.ROOT.parent / "artifacts" / "v2_runs" / "r29" / "eval"
    out = {}
    with Pool(16) as pool:
        for b in ("rational", "both_mid"):
            for inertia in (0, 1):
                data = json.loads((r / "{}_2_{}.json".format(b, inertia)).read_text())
                short, far = data["H30"]["theta"], data["H240"]["theta"]
                plans = dict(forward=far, all=short, price=[short[0], far[1]], share=[far[0], short[1]])
                out["{}|{}".format(b, inertia)] = {
                    name: [d["profit"] for d in pool.map(r29.evaluate_day, [
                        dict(seed=s, changes=r29.changes(b, bool(inertia)), theta=theta) for s in r29.EVAL_SEEDS], chunksize=1)]
                    for name, theta in plans.items()}
                print(b, inertia, {n: round(float(np.mean(v))) for n, v in out["{}|{}".format(b, inertia)].items()}, flush=True)
    (folder / "review4.json").write_text(json.dumps(out))


def pulse(job):
    """Section 5: every half-hour of the constant plan (1.5, 0.25), price 1.65 against 1.35 for 30 minutes
    -> [now, following 2 hours], mean over the 48 half-hours."""
    theta = [[1.5] * 4, [0.25] * 4]
    env, rs, matcher = r29.warmed(job["seed"], job["changes"], theta)
    day = r29.rates()[0]
    out = []
    for t in range(1440):
        if t % 30 == 0:
            env0, rs0, state0 = *r29.clone(env, rs)[:2], np.random.get_state()
            runs = []
            for price in (1.65, 1.35):
                env1, rs1, _ = r29.clone(env0, rs0)
                np.random.set_state(state0)
                runs.append(np.array([r29.minute(env1, rs1, matcher, day[u % 1440], price if u < t + 30 else 1.5, 0.25)
                                      for u in range(t, t + 150)]))
            d = runs[0] - runs[1]
            out.append([d[:30].sum(), d[30:].sum()])
            np.random.set_state(state0)
        r29.minute(env, rs, matcher, day[t], 1.5, 0.25)
    return np.mean(out, 0).tolist()


def review5(folder):
    r29.load_market(folder / "scratch" / "review5")
    out = {}
    with Pool(8) as pool:
        for window, period in ((30, 30), (60, 30), (10, 30), (10, 10)):
            ch = r29.changes("both_mid", False, chen_ratio_window=window, driver_decision_period=period)
            rows = np.array(pool.map(pulse, [dict(seed=s, changes=ch) for s in r29.SEARCH_SEEDS[:8]], chunksize=1))
            half = 2.365 * rows.std(0, ddof=1) / np.sqrt(len(rows))                  # t, 7 df
            out["{}/{}".format(window, period)] = dict(mean=rows.mean(0).tolist(), half=half.tolist())
            print(window, period, out["{}/{}".format(window, period)], flush=True)
    (folder / "review5.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["markets", "reference", "states", "split", "review5"])
    ap.add_argument("--dir", default=str(r29.ROOT.parent / "artifacts" / "v2_runs" / "r30"))
    ap.add_argument("--market", default="")
    ap.add_argument("--windows", default="", help="comma list of driver windows (ratio window = decision period)")
    a = ap.parse_args()
    folder = Path(a.dir).resolve()
    if a.part == "markets":
        build_markets(folder)
    elif a.part in ("states", "split", "review5"):
        dict(states=states, split=split, review5=review5)[a.part](folder)
    else:
        reference(folder, a.market, [int(x) for x in a.windows.split(",")] if a.windows else [None])
