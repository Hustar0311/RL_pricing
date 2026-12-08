#!/usr/bin/env python
"""Static references: constant p (s = 0.75), constant (p, s) grid, 4-period static optimum.

Search days and evaluation days use disjoint seeds; every candidate sees the same seeds (CRN).
  python tools/static_reference.py --scenario grid_small_dynamic/4/4 --kind const_p --workers 8 --out OUT.json
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
import evaluation as ev  # noqa: E402

SEARCH_SEEDS = (101, 102)
EVAL_SEEDS = tuple(range(201, 221))     # 20 CRN test days, disjoint from search / validation seeds
VALIDATION_SEEDS = (301, 302, 303)

MINUTES = None   # None = whole dd_test (default, unchanged); NYC-242 T1 uses 2880-minute evaluations
_STATE = {}


def _init(folder, config_kw):
    _STATE["scenario"] = ev.load_scenario(folder)
    _STATE["config"] = config_kw


def evaluate(price, share, seeds, periods=1):
    """Mean profit over seeds for a (possibly period-wise) static policy; also returns the summaries."""
    scenario, config_kw = _STATE["scenario"], _STATE["config"]
    n = scenario[0].shape[0]
    out = []
    for seed in seeds:
        rec, nveh, _ = ev.run_policy(scenario, ev.StaticPolicy(n, price, share, periods), seed, config_kw, minutes=MINUTES)
        out.append(ev.summarize(rec, nveh))
    return float(np.mean([m["profit"] for m in out])), out


def _job(args):
    price, share, seeds = args
    return evaluate(price, share, seeds)[0]


def price_grid():
    coarse = np.round(np.arange(0.4, 3.0 + 1e-9, 0.1), 4)
    return np.concatenate([[1 / 3], coarse])


def share_grid():
    return np.round(np.arange(0.05, 1.2 + 1e-9, 0.05), 4)


def const_p(pool, share=0.75):
    coarse = price_grid()
    profits = pool.map(_job, [(float(p), share, SEARCH_SEEDS) for p in coarse])
    best = float(coarse[int(np.argmax(profits))])
    fine = np.unique(np.round(np.clip(np.arange(best - 0.1, best + 0.1 + 1e-9, 0.025), 1 / 3, 3.0), 5))
    profits_f = pool.map(_job, [(float(p), share, SEARCH_SEEDS) for p in fine])
    p_star = float(fine[int(np.argmax(profits_f))])
    return dict(p_star=p_star, s=share, coarse=dict(zip(map(float, coarse), map(float, profits))),
                fine=dict(zip(map(float, fine), map(float, profits_f))))


def const_ps(pool):
    pg, sg = price_grid(), share_grid()
    jobs = [(float(p), float(s), SEARCH_SEEDS) for p in pg for s in sg]
    profits = np.array(pool.map(_job, jobs)).reshape(len(pg), len(sg))
    i, j = np.unravel_index(int(np.argmax(profits)), profits.shape)
    # fine pass on p around the coarse optimum for the best share
    s_star = float(sg[j])
    fine = np.unique(np.round(np.clip(np.arange(pg[i] - 0.1, pg[i] + 0.1 + 1e-9, 0.025), 1 / 3, 3.0), 5))
    pf = pool.map(_job, [(float(p), s_star, SEARCH_SEEDS) for p in fine])
    return dict(p_star=float(fine[int(np.argmax(pf))]), s_star=s_star, coarse_p=pg.tolist(), grid_s=sg.tolist(),
                profit_grid=profits.tolist(), boundary_p=bool(i in (0, len(pg) - 1)), boundary_s=bool(j in (0, len(sg) - 1)))


def four_period(pool, p0, s0, generations=6, population=12, seed=0):
    """Evolution strategy followed by coordinate search over (p_k, s_k), k = 1..4 (equal 6-hour periods)."""
    rs = np.random.RandomState(seed)
    mean = np.r_[np.full(4, p0), np.full(4, s0)]
    lo, hi = np.r_[np.full(4, 1 / 3), np.full(4, 0.05)], np.r_[np.full(4, 3.0), np.full(4, 1.2)]
    sigma = np.r_[np.full(4, 0.25), np.full(4, 0.1)]
    f = lambda x: pool.map(_job4, [(x[:4], x[4:], SEARCH_SEEDS) for x in x])
    best, best_val = mean.copy(), f([mean])[0]
    for _ in range(generations):
        cand = np.clip(mean + sigma * rs.randn(population, 8), lo, hi)
        vals = np.array(f(list(cand)))
        order = np.argsort(vals)[::-1][: population // 3]
        mean = cand[order].mean(0)
        if vals[order[0]] > best_val:
            best, best_val = cand[order[0]].copy(), float(vals[order[0]])
        sigma *= 0.8
    steps = np.r_[np.full(4, 0.05), np.full(4, 0.025)]
    for _ in range(2):
        for d in range(8):
            for sign in (+1, -1):
                trial = best.copy()
                trial[d] = np.clip(trial[d] + sign * steps[d], lo[d], hi[d])
                v = f([trial])[0]
                if v > best_val:
                    best, best_val = trial, v
    return dict(price=best[:4].tolist(), share=best[4:].tolist(), search_profit=float(best_val))


def _job4(args):
    price, share, seeds = args
    return evaluate(np.asarray(price), np.asarray(share), seeds, periods=4)[0]


def evaluate_on_test_days(price, share, periods=1):
    mean, summaries = evaluate(price, share, EVAL_SEEDS, periods)
    return dict(mean_profit=mean, std_profit=float(np.std([m["profit"] for m in summaries])), n_days=len(summaries))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--kind", choices=["const_p", "const_ps", "four_period"], required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="{}", help="JSON of simulator switches (use_driver_online_br, passenger_model, ...)")
    a = ap.parse_args()
    config_kw = json.loads(a.config)
    _init(a.scenario, config_kw)
    with Pool(a.workers, initializer=_init, initargs=(a.scenario, config_kw)) as pool:
        result = const_p(pool)
        if a.kind in ("const_ps", "four_period"):
            result = const_ps(pool)
        if a.kind == "four_period":
            result["four_period"] = four_period(pool, result["p_star"], result["s_star"])
    key = result["four_period"] if "four_period" in result else dict(price=result["p_star"], share=result.get("s_star", 0.75))
    result["test_days"] = evaluate_on_test_days(key["price"], key["share"], 4 if a.kind == "four_period" else 1)
    Path(a.out).write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k not in ("coarse", "fine", "profit_grid")}, indent=1))


if __name__ == "__main__":
    main()
