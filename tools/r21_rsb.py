#!/usr/bin/env python
"""Round 21: re-search of the (b) solution (4-period price and share) of a protocol-v2 static cell, seeded with the solutions it contains.
  python tools/r21_rsb.py --cell S1r1_M2_q0.0 --setting S1r1 --src SRC --decomp SRC_DECOMP/S1r1_M2_q0.0_decomp.json --out ../artifacts/v2_runs/r21/proto2 --workers 10
Rule (platform/plans/R21_PLAN.md section 2): 4 start solutions = constant, the old (b), the B solution and the C solution of the same cell (tools/r20_decomp.py); all 4 are candidates as they are.
5 searches (tools/r10_proto.search_b, rng seed j, day set D_(j mod 3)) started at constant, old (b), B, C and the best of these 4.  Selection by the mean over the pooled 24 search days; 20 test days.
Output <out>/<cell>_rs.json: the source cell with `b` replaced (old one kept as `b_prev`), `b_search` = the 5 searches, `b_starts` = the 4 start solutions, `check` = D against B and C on the search days."""
import argparse, json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import r10_proto as P  # noqa
import signal_lib as L, static_reference as SR, r10_static as R  # noqa

STARTS = ("constant", "b_old", "B", "C")
METRICS = ("profit", "orders", "driver_income", "driver_hourly", "mean_active", "consumer_surplus")


def start_vectors(const, b, B, C):
    """const = (p, s); b, B, C = dicts with 4-vectors price / share."""
    out = [np.r_[np.full(4, const[0]), np.full(4, const[1])]]
    out += [np.r_[np.asarray(x["price"], float), np.asarray(x["share"], float)] for x in (b, B, C)]
    return out


def research(search, pooled, starts):
    """search(x0, j) -> (x, own-day profit); pooled(list of x) -> array of pooled search-day means.  -> (searches, start candidates, selected)."""
    sp = [float(v) for v in pooled(starts)]
    st = [dict(kind=k, x=x, search_profit_pooled=v) for k, x, v in zip(STARTS, starts, sp)]
    origin = list(st) + [st[int(np.argmax(sp))]]          # search j = 4 starts at the best of the four
    se = []
    for j in range(5):
        x, v = search(origin[j]["x"], j)
        se.append(dict(seed=j, kind="search", start=origin[j]["kind"], x=x, search_profit_own=float(v), search_profit_pooled=float(pooled([x])[0])))
    return se, st, max(se + st, key=lambda c: c["search_profit_pooled"])   # ties go to a search result


def main():
    ap = argparse.ArgumentParser()
    for k in ("--cell", "--setting", "--src", "--decomp", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args(); t0 = time.time()
    src = json.loads((Path(a.src) / (a.cell + ".json")).read_text()); dec = json.loads(Path(a.decomp).read_text())
    if dec["cell"] != a.cell or dec["config"] != src["config"]:
        sys.exit("decomposition file does not belong to this cell / configuration")
    kw, folder = src["config"], str(L.SETTINGS[a.setting]["folder"])
    test, size = tuple(P.TEST), {}
    if P.TINY:
        test, size = test[:2], dict(generations=1, pop=4)
    const = (float(np.ravel(src["const"]["price"])[0]), float(np.ravel(src["const"]["share"])[0]))
    starts = start_vectors(const, src["b"], dec["modes"]["B"], dec["modes"]["C"])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with Pool(a.workers, initializer=SR._init, initargs=(folder, kw)) as pool:
        def days_of(x):
            rr = pool.map(R.day, [(x[:4], x[4:], 4, d) for d in test], chunksize=1)
            return {k: [r[k] for r in rr] for k in rr[0]}

        def pooled(xs):
            return P.profits(pool, [(x[:4], x[4:]) for x in xs], P.POOLED, 4)[0].mean(1)

        def search(x0, j):
            x, v = P.search_b(pool, const[0], const[1], P.D[j % 3], seed=j, x0=x0, **size)
            print(a.cell, "rs search", j, x.round(3), "own", round(v), round((time.time() - t0) / 60), "min", flush=True)
            return x, v
        old_days = days_of(starts[1])
        reproduced = bool(np.allclose(old_days["profit"], src["b"]["days"]["profit"][: len(test)], rtol=1e-6))
        const_days = {k: v[: len(test)] for k, v in src["const"]["days"].items()}
        if not reproduced:   # paired differences must come from one machine
            print("WARNING: source (b) does not reproduce here; the constant is re-evaluated on this machine", flush=True)
            r = pool.map(R.day, [(const[0], const[1], 1, d) for d in test], chunksize=1); const_days = {k: [y[k] for y in r] for k in r[0]}
        se, st, sel = research(search, pooled, starts)
        for c in se + st:
            d = days_of(c["x"]); c["price"], c["share"] = c["x"][:4].tolist(), c["x"][4:].tolist(); del c["x"]
            c["days"] = d; c["test_profit"] = float(np.mean(d["profit"]))
    res = dict(src)
    res["cell"] = a.cell + "_rs"; res["source_cell"] = a.cell; res["b_prev"] = src["b"]; res["b_search_prev"] = src["b_search"]
    res["const"] = dict(src["const"], days=const_days)
    res["b_search"], res["b_starts"] = se, st
    res["b"] = dict(price=sel["price"], share=sel["share"], days=sel["days"])
    res["b_search_selected_seed"] = sel.get("seed"); res["b_selected_kind"] = sel["kind"] if sel["kind"] != "search" else "search from " + sel["start"]
    for k in METRICS:
        res["b_minus_const_" + k] = R.paired(const_days[k], sel["days"][k])
    pc_ = np.mean(const_days["profit"]); rel = (np.array(sel["days"]["profit"]) - np.array(const_days["profit"])) / pc_
    res["b_gain_pct"] = [float(100 * rel.mean()), float(100 * 1.96 * rel.std(ddof=1) / np.sqrt(len(rel)))]
    res["b_gain_range_pct"] = [float(100 * (min(c["test_profit"] for c in se) / pc_ - 1)), float(100 * (max(c["test_profit"] for c in se) / pc_ - 1))]
    by = {c["kind"]: c["search_profit_pooled"] for c in st}
    res["check"] = dict(D=sel["search_profit_pooled"], B=by["B"], C=by["C"], constant=by["constant"], b_old=by["b_old"], best_search=max(c["search_profit_pooled"] for c in se), tolerance=0.0,
                        ok=bool(sel["search_profit_pooled"] >= max(by["B"], by["C"])), source_reproduced=reproduced,
                        B_matches_decomp=bool(np.isclose(by["B"], dec["modes"]["B"]["search_profit_pooled"], rtol=1e-6)), C_matches_decomp=bool(np.isclose(by["C"], dec["modes"]["C"]["search_profit_pooled"], rtol=1e-6)))
    res["elapsed_min"] = (time.time() - t0) / 60
    (out / (a.cell + "_rs.json")).write_text(json.dumps(res, indent=1))
    (out / (a.cell + "_rs_start_b.json")).write_text(json.dumps(dict(periods=4, p_star=sel["price"], s_star=sel["share"])))
    print("done", a.cell, "selected", res["b_selected_kind"], "pooled", round(sel["search_profit_pooled"]), "old", round(by["b_old"]), "B", round(by["B"]), "C", round(by["C"]),
          "gain%", np.round(res["b_gain_pct"], 2), round(res["elapsed_min"]), "min", flush=True)


if __name__ == "__main__":
    main()
