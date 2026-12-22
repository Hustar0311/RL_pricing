#!/usr/bin/env python
"""Round 10: STATIC SEARCH PROTOCOL v2 (user decision 2026-12-15).  One cell = (setting, market, kappa, q).
  python tools/r10_proto.py --setting S1 --market M2 [--kmean K] [--kdelta D] [--q Q] --out DIR [--tag _x] [--workers 14]

Protocol (fixed; see vault note 静态搜索协议 and platform/README.md):
  search days  : 3 disjoint sets of 8 days, D0 = 101-108, D1 = 111-118, D2 = 121-128 (search seed j uses D_j); validation 301-303 and test 201-220 never used for search.
  search seeds : 3 (j = 0, 1, 2), for BOTH the constant (p*, s*) and the 4-period (b) solution.
  constant     : coarse grid p 0.9..3.0 step 0.1 x s 0.05..0.80 step 0.05 on D0; then fine grid step 0.025 (p +-0.1, s +-0.05 around the coarse optimum, clipped to the caps) on all 24
                 search days; seed-j solution = argmax of the mean over D_j.
  (b)          : evolution strategy (8 generations x 14, sigma decay 0.8, elite 4) + batch coordinate search (3 rounds x 16 neighbours), start at the selected constant, rng seed j, days D_j.
  selection    : of the 3 candidates the one with the best mean profit over the pooled 24 search days; all 3 are evaluated on the 20 test days and the range is reported.
  P0 references: constant price at s = 0.75 (grid 0.4..3.0 step 0.1 then 0.025) and a 4-period price (batch coordinate search), on D0.
Every fine-grid constant point is also evaluated on the 20 test days (profit, orders, driver income / hourly pay, online vehicles, passenger surplus) -> <cell>_constgrid.json."""
import argparse, json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import signal_lib as L, static_reference as SR, r10_static as R  # noqa

D = [tuple(range(101, 109)), tuple(range(111, 119)), tuple(range(121, 129))]
TINY = bool(__import__("os").environ.get("R10_PROTO_TINY"))   # plumbing test only: 1 search day per set, tiny grids, 1 ES generation (never for results)
if TINY:
    D = [(101,), (111,), (121,)]
POOLED = D[0] + D[1] + D[2]
TEST = SR.EVAL_SEEDS
P_LO, P_HI, S_LO, S_HI = 1 / 3, 3.0, 0.05, 1.2


CACHE = {"path": None, "d": {}}


def rmap(pool, tasks):
    """pool.map(R.day, tasks) with an optional on-disk cache (NYC cells: a restart of a 6-hour job continues; key = policy + day seed)."""
    if CACHE["path"] is None:
        return pool.map(R.day, tasks, chunksize=1)
    key = lambda t: "%s|%s|%d|%d" % (",".join("%.5f" % x for x in np.atleast_1d(t[0])), ",".join("%.5f" % x for x in np.atleast_1d(t[1])), t[2], t[3])
    miss = [t for t in tasks if key(t) not in CACHE["d"]]
    if miss:
        for t, r in zip(miss, pool.map(R.day, miss, chunksize=1)):
            CACHE["d"][key(t)] = r
        if time.time() - CACHE.get("t", 0) > 120:
            flush_cache()
    return [CACHE["d"][key(t)] for t in tasks]


def flush_cache():
    if CACHE["path"] is not None:
        CACHE["path"].write_text(json.dumps(CACHE["d"])); CACHE["t"] = time.time()


def profits(pool, cands, days, periods):
    """cands: list of (price, share) -> (n_cand, n_days) profit array (every task = one simulated day)."""
    tasks = [((np.asarray(p, float) if periods > 1 else float(np.ravel(p)[0])), (np.asarray(s, float) if periods > 1 else float(np.ravel(s)[0])), periods, d) for p, s in cands for d in days]
    out = rmap(pool, tasks)
    return np.array([o["profit"] for o in out]).reshape(len(cands), len(days)), out


def const_search(pool, t0, tag, extra=None):
    pg = np.round(np.arange(0.9, P_HI + 1e-9, 0.1), 4); sg = np.round(np.arange(0.05, 0.80 + 1e-9, 0.05), 4)
    if TINY:
        pg, sg = np.array([1.1, 1.2]), np.array([0.05, 0.1])
    cands = [(p, s) for p in pg for s in sg]
    pr, _ = profits(pool, cands, D[0], 1)
    m = pr.mean(1).reshape(len(pg), len(sg)); i, j = np.unravel_index(int(np.argmax(m)), m.shape)
    p0, s0 = float(pg[i]), float(sg[j])
    boundary = dict(p_lo=bool(i == 0), p_hi=bool(i == len(pg) - 1), s_lo=bool(j == 0), s_hi=bool(j == len(sg) - 1))
    print(tag, "coarse", p0, s0, boundary, round((time.time() - t0) / 60), "min", flush=True)
    w_p, w_s = (0.025, 0.025) if TINY else (0.1, 0.05)
    pf = np.unique(np.round(np.clip(np.arange(p0 - w_p, p0 + w_p + 1e-9, 0.025), P_LO, P_HI), 5))
    sf = np.unique(np.round(np.clip(np.arange(s0 - w_s, s0 + w_s + 1e-9, 0.025), S_LO, S_HI), 5))
    grid = [(float(p), float(s)) for p in pf for s in sf]
    if extra is not None and not any(abs(g[0] - extra[0]) < 1e-9 and abs(g[1] - extra[1]) < 1e-9 for g in grid):
        grid.append((float(extra[0]), float(extra[1])))   # round 11: the baseline solution is always a candidate
    prf, _ = profits(pool, grid, POOLED, 1)                       # (n_grid, 24)
    tasks = [(p, s, 1, d) for p, s in grid for d in TEST]
    test = rmap(pool, tasks)
    return dict(coarse=(p0, s0), boundary=boundary, grid=grid, search=prf, test=test, coarse_profit=m.tolist(), pg=pg.tolist(), sg=sg.tolist())


def coord(pool, x, days, periods, steps, rounds, f_val):
    """batch coordinate search: evaluate all +-step neighbours, move to the best improving one."""
    best, best_val = x.copy(), f_val
    for _ in range(rounds):
        nb = []
        for k in range(len(best)):
            for sg in (1, -1):
                t = best.copy(); t[k] = np.clip(t[k] + sg * steps[k], LO[k], HI[k]); nb.append(t)
        v = profits(pool, [(t[:4], t[4:]) if periods == 4 else (t[:4], [0.75]) for t in nb], days, periods)[0].mean(1)
        if v.max() > best_val:
            best, best_val = nb[int(np.argmax(v))].copy(), float(v.max())
        else:
            break
    return best, best_val


LO, HI = np.r_[np.full(4, P_LO), np.full(4, S_LO)], np.r_[np.full(4, P_HI), np.full(4, S_HI)]


def search_b(pool, p0, s0, days, seed, generations=8, pop=14, x0=None):
    """x0 (round 21): start from this 8-vector (4 prices, 4 shares) instead of the constant (p0, s0)."""
    rs = np.random.RandomState(seed)
    mean = np.r_[np.full(4, p0), np.full(4, s0)] if x0 is None else np.asarray(x0, float).copy(); sigma = np.r_[np.full(4, 0.25), np.full(4, 0.1)]
    best = mean.copy(); best_val = float(profits(pool, [(best[:4], best[4:])], days, 4)[0].mean())
    for _ in range(generations):
        cand = np.clip(mean + sigma * rs.randn(pop, 8), LO, HI)
        v = profits(pool, [(c[:4], c[4:]) for c in cand], days, 4)[0].mean(1)
        order = np.argsort(v)[::-1][: pop // 3]; mean = cand[order].mean(0)
        if v[order[0]] > best_val:
            best, best_val = cand[order[0]].copy(), float(v[order[0]])
        sigma *= 0.8
    best, best_val = coord(pool, best, days, 4, np.r_[np.full(4, 0.05), np.full(4, 0.025)], 3, best_val)
    return best, best_val


def search_price4(pool, p_const, days):
    """P0 reference: 4-period price at s = 0.75 (batch coordinate search from the constant price)."""
    best = np.r_[np.full(4, p_const), np.zeros(4)]; val = float(profits(pool, [(best[:4], [0.75] * 4)], days, 4)[0].mean())
    for step in (0.1, 0.05, 0.025):
        for _ in range(3):
            nb = []
            for k in range(4):
                for sg in (1, -1):
                    t = best.copy(); t[k] = np.clip(t[k] + sg * step, P_LO, P_HI); nb.append(t)
            v = profits(pool, [(t[:4], [0.75] * 4) for t in nb], days, 4)[0].mean(1)
            if v.max() > val:
                best, val = nb[int(np.argmax(v))].copy(), float(v.max())
            else:
                break
    return best[:4], val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting"); ap.add_argument("--market", choices=["M0", "M1", "M2", "M3", "T3c"])
    ap.add_argument("--override", action="append", default=[], metavar="KEY=VALUE", help="round 11 (T7 disclosure): change one simulator configuration key of the cell, e.g. driver_earnings_signal=online; use with --tag")
    ap.add_argument("--kmean", type=float); ap.add_argument("--kdelta", type=float); ap.add_argument("--q", type=float, default=1.0)
    ap.add_argument("--nyc", choices=["sb30", "sb", "orig30", "orig"], help="NYC scenario (2880-minute days, 10 test days 201-210, before_dispatch preset); orig*: only the P0 references (price at s = 0.75)")
    ap.add_argument("--pmax", type=float, default=3.0, help="round 11: price upper bound (default 3.0 = protocol v2; grids extend to it); use with --tag")
    ap.add_argument("--scenario_dir", help="round 20: use this scenario folder instead of the registered one; needs --tag")
    ap.add_argument("--baseline_start", help="round 11: cell name whose _start_P1 / _start_b files in --out are added to the candidate sets (the re-solve cannot be worse than that solution on the search days)")
    ap.add_argument("--cache", help="json cache of day results (restart continues)")
    ap.add_argument("--preset_file", default=R.PRESET_B); ap.add_argument("--out", required=True); ap.add_argument("--tag", default=""); ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args(); t0 = time.time()
    if not a.nyc and not (a.setting and a.market):
        ap.error("--setting and --market are required unless --nyc is given")
    global TEST, P_HI, LO, HI
    if a.pmax != 3.0:
        if not a.tag: ap.error("--pmax needs --tag")
        P_HI = a.pmax; HI = np.r_[np.full(4, P_HI), np.full(4, S_HI)]
    if a.nyc:
        import t3_nyc_static as N
        N.SUFFIX = "_bd"; SR.MINUTES = 2880; TEST = tuple(range(201, 211)); kw = N.build_kw(a.nyc); folder = str(N.CFG[a.nyc]["folder"]); a.setting, a.market = a.nyc, ("M0" if a.nyc.startswith("orig") else "M2")
        a.tag = a.tag or ""
        if TINY:
            TEST = TEST[:2]
    else:
        kw = R.kw_of(a.setting, a.market, a.kmean, a.kdelta, a.q, a.preset_file); folder = str(L.SETTINGS[a.setting]["folder"])
    if a.scenario_dir:   # round 20: NYC-30 reservation-dispersion cell (same data except vp.npy)
        folder = str(Path(a.scenario_dir).resolve())
    for item in a.override:   # round 20: also for --nyc cells (theta_d x 0.5, re-calibrated kappa)
        k, v = item.split("=", 1)
        try: kw[k] = int(v)
        except ValueError:
            try: kw[k] = float(v)
            except ValueError: kw[k] = v
    if (a.override or a.scenario_dir) and not a.tag: ap.error("--override / --scenario_dir need --tag so that the cell does not overwrite the base cell")
    if a.cache:
        CACHE["path"] = Path(a.cache)
        CACHE["d"] = json.loads(CACHE["path"].read_text()) if CACHE["path"].exists() else {}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); cell = "{}_{}{}".format(a.setting, a.market, a.tag)
    dev = []   # round 14: which factors differ from the benchmark (S1 / M2 / q = 1 / price cap 3.0 / no override)
    stf = L.SETTINGS.get(a.setting, {}).get("factor")
    if stf: dev.append("setting: " + stf["changed"])
    elif a.setting not in ("S1",): dev.append("setting " + a.setting + " (earlier grid setting, not the benchmark)")
    if a.market != "M2": dev.append("market " + a.market)
    if a.q != 1.0: dev.append("q = %s" % a.q)
    if a.kdelta is not None: dev.append("kdelta = %s" % a.kdelta)
    if a.kmean is not None: dev.append("kmean = %s" % a.kmean)
    if a.pmax != 3.0: dev.append("price cap %s" % a.pmax)
    if a.override: dev.append("override " + ",".join(a.override))
    if a.scenario_dir: dev.append("scenario " + Path(a.scenario_dir).name)
    res = dict(factor=dict(deviations=dev, n_deviations=len(dev), single_factor=len(dev) <= 1, benchmark="S1 (supply_binding seed 0, theta_d 1.0, kappa 1.6032, M2, before_dispatch, q = 1, cap 3.0, protocol v2)"), cell=cell, config=kw, q=a.q, timing="before_dispatch", protocol="v2", search_days=[list(x) for x in D], test_days=[TEST[0], TEST[-1]])
    with Pool(a.workers, initializer=SR._init, initargs=(folder, kw)) as pool:
        if a.nyc in ("orig30", "orig"):   # original NYC scenarios: P0 references only
            pc = np.round(np.arange(0.4, P_HI + 1e-9, 0.1), 4) if not TINY else np.array([0.5, 0.6]); v0 = profits(pool, [(p, 0.75) for p in pc], D[0], 1)[0].mean(1); pb = float(pc[int(np.argmax(v0))])
            pf = np.unique(np.round(np.clip(np.arange(pb - 0.1, pb + 0.1 + 1e-9, 0.025), P_LO, P_HI), 5)); v1 = profits(pool, [(p, 0.75) for p in pf], D[0], 1)[0].mean(1); p_const = float(pf[int(np.argmax(v1))])
            p4, v4 = search_price4(pool, p_const, D[0])
            dsc = lambda price, share, per: dict(price=np.atleast_1d(price).tolist(), share=np.atleast_1d(share).tolist(), days=(lambda rr: {k: [x[k] for x in rr] for k in rr[0]})(rmap(pool, [(np.asarray(price, float) if per > 1 else float(np.ravel(price)[0]), np.asarray(share, float) if per > 1 else float(np.ravel(share)[0]), per, d) for d in TEST])))
            res["P0_const"] = dsc(p_const, 0.75, 1); res["P0_price4"] = dsc(p4, [0.75] * 4, 4); res["P0_choice"] = "price4" if v4 > float(v1.max()) else "const"
            flush_cache(); res["elapsed_min"] = (time.time() - t0) / 60
            (out / (cell + ".json")).write_text(json.dumps(res, indent=1))
            (out / (cell + "_start_P0.json")).write_text(json.dumps(dict(periods=4, p_star=[float(x) for x in p4], s_star=[0.75] * 4) if res["P0_choice"] == "price4" else dict(p_star=p_const, s_star=0.75)))
            print("done", cell, "P0", res["P0_choice"], p_const, np.round(p4, 3), round(res["elapsed_min"]), "min", flush=True); return
        base_c = base_b = None
        if a.baseline_start:
            bp = json.loads((Path(a.out) / (a.baseline_start + "_start_P1.json")).read_text()); bb = json.loads((Path(a.out) / (a.baseline_start + "_start_b.json")).read_text())
            base_c = (float(bp["p_star"]), float(bp["s_star"])); base_b = np.r_[np.asarray(bb["p_star"], float), np.asarray(bb["s_star"], float)]
            res["baseline_start"] = dict(cell=a.baseline_start, const=list(base_c), b=base_b.tolist())
        cs = const_search(pool, t0, cell, base_c)
        n = len(cs["grid"]); sp = cs["search"]                              # (n, 24)
        cand_c = []
        for j in range(3):
            own = sp[:, 8 * j:8 * (j + 1)].mean(1); g = int(np.argmax(own))
            cand_c.append(dict(seed=j, price=cs["grid"][g][0], share=cs["grid"][g][1], search_profit_own=float(own[g]), search_profit_pooled=float(sp[g].mean()), grid_index=g))
        sel_c = max(cand_c, key=lambda c: c["search_profit_pooled"]); p1, s1 = sel_c["price"], sel_c["share"]; gsel = sel_c["grid_index"]
        tdays = lambda g: {k: [cs["test"][g * len(TEST) + i][k] for i in range(len(TEST))] for k in cs["test"][0]}
        for c in cand_c:
            c["test_profit"] = float(np.mean(tdays(c["grid_index"])["profit"]))
        res["const_search"] = cand_c; res["const_selected_seed"] = sel_c["seed"]; res["boundary"] = cs["boundary"]
        res["const"] = dict(price=[p1], share=[s1], days=tdays(gsel))
        res["const_grid_best_pooled"] = int(np.argmax(sp.mean(1)))
        grid_out = dict(cell=cell, grid=cs["grid"], search_pooled_mean=sp.mean(1).tolist(), search_by_day=sp.tolist(), points=[dict(price=g[0], share=g[1], days=tdays(i)) for i, g in enumerate(cs["grid"])])
        (out / (cell + "_constgrid.json")).write_text(json.dumps(grid_out))
        print(cell, "const selected", p1, s1, "cands", [(c["price"], c["share"]) for c in cand_c], round((time.time() - t0) / 60), "min", flush=True)
        # (b): 3 search seeds
        cand_b = []
        for j in range(3):
            x, v = search_b(pool, p1, s1, D[j], seed=j, **(dict(generations=1, pop=4) if TINY else {}))
            pooled = float(profits(pool, [(x[:4], x[4:])], POOLED, 4)[0].mean())
            cand_b.append(dict(seed=j, price=x[:4].tolist(), share=x[4:].tolist(), search_profit_own=v, search_profit_pooled=pooled))
            print(cell, "b seed", j, x.round(3), "own", round(v), "pooled", round(pooled), round((time.time() - t0) / 60), "min", flush=True)
        if base_b is not None:   # baseline (b) as is, and refined by the coordinate search on D[0]
            v0b = float(profits(pool, [(base_b[:4], base_b[4:])], D[0], 4)[0].mean()); xr, vr = coord(pool, base_b, D[0], 4, np.r_[np.full(4, 0.05), np.full(4, 0.025)], 3, v0b)
            for j, (x, v) in ((3, (base_b, v0b)), (4, (xr, vr))):
                cand_b.append(dict(seed=j, price=x[:4].tolist(), share=x[4:].tolist(), search_profit_own=v, search_profit_pooled=float(profits(pool, [(x[:4], x[4:])], POOLED, 4)[0].mean())))
                print(cell, "b baseline candidate", j, np.round(x, 3), "pooled", round(cand_b[-1]["search_profit_pooled"]), flush=True)
        sel_b = max(cand_b, key=lambda c: c["search_profit_pooled"]); res["b_search"] = cand_b; res["b_search_selected_seed"] = sel_b["seed"]
        tb = {}
        for c in cand_b:
            r = rmap(pool, [(np.array(c["price"]), np.array(c["share"]), 4, d) for d in TEST]); tb[c["seed"]] = r
            c["test_profit"] = float(np.mean([x["profit"] for x in r])); c["days"] = {k: [x[k] for x in r] for k in r[0]}
        res["b"] = dict(price=sel_b["price"], share=sel_b["share"], days={k: [x[k] for x in tb[sel_b["seed"]]] for k in tb[sel_b["seed"]][0]})
        # P0 references and the (p = 1, s = 0.75) reference
        pc = np.round(np.arange(0.4, P_HI + 1e-9, 0.1), 4) if not TINY else np.array([0.5, 0.6]); v0 = profits(pool, [(p, 0.75) for p in pc], D[0], 1)[0].mean(1); pb = float(pc[int(np.argmax(v0))])
        pf = np.unique(np.round(np.clip(np.arange(pb - 0.1, pb + 0.1 + 1e-9, 0.025), P_LO, P_HI), 5)); v1 = profits(pool, [(p, 0.75) for p in pf], D[0], 1)[0].mean(1); p_const = float(pf[int(np.argmax(v1))]); v_const = float(v1.max())
        p4, v4 = search_price4(pool, p_const, D[0]); p0_choice = "price4" if v4 > v_const else "const"
        desc = lambda price, share, per: dict(price=np.atleast_1d(price).tolist(), share=np.atleast_1d(share).tolist(), days=(lambda rr: {k: [x[k] for x in rr] for k in rr[0]})(rmap(pool, [(np.asarray(price, float) if per > 1 else float(np.ravel(price)[0]), np.asarray(share, float) if per > 1 else float(np.ravel(share)[0]), per, d) for d in TEST])))
        res["P0_const"] = desc(p_const, 0.75, 1); res["P0_price4"] = desc(p4, [0.75] * 4, 4); res["P0_choice"] = p0_choice
        res["ref_p1_s075"] = desc(1.0, 0.75, 1)
    for k in ("profit", "orders", "driver_income", "driver_hourly", "mean_active", "consumer_surplus"):
        res["b_minus_const_" + k] = R.paired(res["const"]["days"][k], res["b"]["days"][k])
    pc_ = np.mean(res["const"]["days"]["profit"]); pb_ = np.mean(res["b"]["days"]["profit"])
    rel = np.array(res["b"]["days"]["profit"]) / pc_ - np.array(res["const"]["days"]["profit"]) / pc_
    res["b_gain_pct"] = [float(100 * rel.mean()), float(100 * 1.96 * rel.std(ddof=1) / np.sqrt(len(rel)))]
    res["b_gain_range_pct"] = [float(100 * (min(c["test_profit"] for c in cand_b) / pc_ - 1)), float(100 * (max(c["test_profit"] for c in cand_b) / pc_ - 1))]
    res["const_range_test_profit"] = [min(c["test_profit"] for c in cand_c), max(c["test_profit"] for c in cand_c)]
    flush_cache(); res["elapsed_min"] = (time.time() - t0) / 60
    (out / (cell + ".json")).write_text(json.dumps(res, indent=1))
    (out / (cell + "_start_P0.json")).write_text(json.dumps(dict(periods=4, p_star=[float(x) for x in p4], s_star=[0.75] * 4) if p0_choice == "price4" else dict(p_star=p_const, s_star=0.75)))
    (out / (cell + "_start_P1.json")).write_text(json.dumps(dict(p_star=p1, s_star=s1)))
    (out / (cell + "_start_b.json")).write_text(json.dumps(dict(periods=4, p_star=sel_b["price"], s_star=sel_b["share"])))
    print("done", cell, "const", round(pc_), (p1, s1), "b", round(pb_), "gain%", np.round(res["b_gain_pct"], 2), "range", np.round(res["b_gain_range_pct"], 2), round(res["elapsed_min"]), "min", flush=True)


if __name__ == "__main__":
    main()
