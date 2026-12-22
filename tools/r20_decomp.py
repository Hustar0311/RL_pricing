#!/usr/bin/env python
"""Round 20 P1-d: price / share decomposition of a protocol-v2 static cell.  Two more static policy classes on the same cell:
  B : 4-period price + ONE constant share (5 dimensions)        C : ONE constant price + 4-period share (5 dimensions)
A (constant price and share) and D (4-period price and share) are NOT searched again: they are read from the source cell (const / b).
  python tools/r20_decomp.py --cell S1r1_M2 --setting S1r1 --src ../artifacts/v2_runs/r10/proto2 --out ../artifacts/v2_runs/r20/decomp --workers 10
Search budget and rules as (b) in tools/r10_proto.py: 3 search seeds (j -> day set D_j), evolution strategy 8 x 14 (sigma x 0.8, elite 4) + 3 rounds of coordinate search, start at the selected
constant.  Candidate set of each class = the 3 search results + the constant solution (j = 3) + the projection of the source (b) on the class (j = 4; B: its 4 prices, mean share; C: mean price, its
4 shares) + that projection refined by the coordinate search on D0 (j = 5).  Selection by the mean over the pooled 24 search days, so B and C are never worse than A on the search days.
The kw of the simulator is the `config` of the source cell; the source (b) is re-evaluated first; if it does not reproduce its stored test days, A and D are re-evaluated on this machine (--no_check skips that)."""
import argparse, json, os, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import r10_proto as P  # noqa  (day sets, ES constants, day-simulation task)
import signal_lib as L, static_reference as SR, r10_static as R  # noqa

PLO, PHI, SLO, SHI = P.P_LO, P.P_HI, P.S_LO, P.S_HI


def expand(mode, x):
    """5-vector of the class -> (price[4], share[4])."""
    x = np.asarray(x, float)
    return (x[:4], np.repeat(x[4], 4)) if mode == "B" else (np.repeat(x[0], 4), x[1:5])


def project(mode, price4, share4):
    price4, share4 = np.asarray(price4, float), np.asarray(share4, float)
    return np.r_[price4, share4.mean()] if mode == "B" else np.r_[price4.mean(), share4]


def bounds(mode):
    n_p, n_s = (4, 1) if mode == "B" else (1, 4)
    return (np.r_[np.full(n_p, PLO), np.full(n_s, SLO)], np.r_[np.full(n_p, PHI), np.full(n_s, SHI)], np.r_[np.full(n_p, 0.25), np.full(n_s, 0.1)], np.r_[np.full(n_p, 0.05), np.full(n_s, 0.025)])


def coord(score, x, lo, hi, steps, rounds, val):
    best, bv = x.copy(), val
    for _ in range(rounds):
        nb = []
        for k in range(len(best)):
            for sg in (1, -1):
                t = best.copy(); t[k] = np.clip(t[k] + sg * steps[k], lo[k], hi[k]); nb.append(t)
        v = score(nb)
        if v.max() > bv:
            best, bv = nb[int(np.argmax(v))].copy(), float(v.max())
        else:
            break
    return best, bv


def es(score, mode, x0, seed, generations=8, pop=14):
    lo, hi, sigma, steps = bounds(mode); sigma = sigma.copy()
    rs = np.random.RandomState(seed)
    mean = x0.copy(); best = x0.copy(); bv = float(score([x0])[0])
    for _ in range(generations):
        cand = np.clip(mean + sigma * rs.randn(pop, len(x0)), lo, hi)
        v = score(list(cand))
        order = np.argsort(v)[::-1][: pop // 3]; mean = cand[order].mean(0)
        if v[order[0]] > bv:
            best, bv = cand[order[0]].copy(), float(v[order[0]])
        sigma *= 0.8
    return coord(score, best, lo, hi, steps, 3, bv)


def search_mode(score_of, mode, const, b, days_sets, pooled, generations=8, pop=14):
    """score_of(mode, days) -> function(list of x) -> array of mean profit.  const = (p, s), b = (price4, share4).  -> (candidates, selected)."""
    x_const = np.r_[np.full(4, const[0]), const[1]] if mode == "B" else np.r_[const[0], np.full(4, const[1])]
    lo, hi, _, steps = bounds(mode)
    cands = []
    for j in range(3):
        x, v = es(score_of(mode, days_sets[j]), mode, x_const, j, generations, pop)
        cands.append(dict(seed=j, kind="search", x=x, search_profit_own=v))
    proj = project(mode, b[0], b[1])
    s0 = score_of(mode, days_sets[0])
    cands.append(dict(seed=3, kind="constant", x=x_const, search_profit_own=float(s0([x_const])[0])))
    v4 = float(s0([proj])[0])
    cands.append(dict(seed=4, kind="b_projection", x=proj, search_profit_own=v4))
    xr, vr = coord(s0, proj, lo, hi, steps, 3, v4)
    cands.append(dict(seed=5, kind="b_projection_refined", x=xr, search_profit_own=vr))
    sp = score_of(mode, pooled)([c["x"] for c in cands])
    for c, v in zip(cands, sp):
        c["search_profit_pooled"] = float(v)
    return cands, max(cands, key=lambda c: c["search_profit_pooled"])


def paired(x, y):
    d = np.asarray(y, float) - np.asarray(x, float)
    return [float(d.mean()), float(1.96 * d.std(ddof=1) / np.sqrt(len(d)))] if len(d) > 1 else [float(d.mean()), None]


def shapley(pr):
    """Full 2 x 2 decomposition of D - A from per-test-day profits {A, B, C, D}: interaction and the two Shapley values (V_price + V_share = D - A)."""
    A, B, C, D_ = (np.asarray(pr[k], float) for k in "ABCD")
    vp, vs = ((B - A) + (D_ - C)) / 2, ((C - A) + (D_ - B)) / 2
    assert np.allclose(vp + vs, D_ - A)
    zero = np.zeros_like(A)
    return {"interaction": paired(zero, D_ - B - C + A), "V_price": paired(zero, vp), "V_share": paired(zero, vs), "V_share_minus_V_price": paired(vp, vs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True); ap.add_argument("--setting", required=True); ap.add_argument("--src", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=14); ap.add_argument("--no_check", action="store_true")
    a = ap.parse_args(); t0 = time.time()
    src = json.loads((Path(a.src) / (a.cell + ".json")).read_text())
    kw, folder = src["config"], str(L.SETTINGS[a.setting]["folder"])
    test, gens, pop = tuple(P.TEST), 8, 14
    if P.TINY:
        test, gens, pop = test[:2], 1, 4
    const = (float(np.ravel(src["const"]["price"])[0]), float(np.ravel(src["const"]["share"])[0]))
    b = (np.array(src["b"]["price"], float), np.array(src["b"]["share"], float))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with Pool(a.workers, initializer=SR._init, initargs=(folder, kw)) as pool:
        def days_of(price4, share4, days):
            return pool.map(R.day, [(np.asarray(price4, float), np.asarray(share4, float), 4, d) for d in days], chunksize=1)

        def score_of(mode, days):
            def score(xs):
                pr, _ = P.profits(pool, [expand(mode, x) for x in xs], days, 4)
                return pr.mean(1)
            return score
        reproduced = None
        if not a.no_check:   # does the simulator here give the stored test days of the source (b)?
            again = [r["profit"] for r in days_of(b[0], b[1], test)]
            reproduced = bool(np.allclose(again, src["b"]["days"]["profit"][: len(test)], rtol=1e-6))
            if not reproduced:
                print("WARNING: source (b) does not reproduce here; A and D are re-evaluated on this machine", flush=True)
        pick = lambda rr: {k: [r[k] for r in rr] for k in rr[0]}
        res = dict(cell=a.cell, setting=a.setting, config=kw, source=str(a.src), test_days=[test[0], test[-1]], modes={})
        A_days = dict(price=[const[0]], share=[const[1]], days={k: v[: len(test)] for k, v in src["const"]["days"].items()})
        D_days = dict(price=b[0].tolist(), share=b[1].tolist(), days={k: v[: len(test)] for k, v in src["b"]["days"].items()})
        if reproduced is False:   # paired differences must come from one machine
            A_days["days"] = pick(days_of(np.repeat(const[0], 4), np.repeat(const[1], 4), test)); D_days["days"] = pick(days_of(b[0], b[1], test))
        res["A"], res["D"], res["source_reproduced"] = A_days, D_days, reproduced
        res["A_search_profit_pooled"] = float(P.profits(pool, [(np.repeat(const[0], 4), np.repeat(const[1], 4))], P.POOLED, 4)[0].mean())
        res["D_search_profit_pooled"] = float(P.profits(pool, [(b[0], b[1])], P.POOLED, 4)[0].mean())
        for mode in ("B", "C"):
            cands, sel = search_mode(score_of, mode, const, b, P.D, P.POOLED, gens, pop)
            for c in cands:
                p4, s4 = expand(mode, c["x"])
                c["price"], c["share"] = p4.tolist(), s4.tolist()
                rr = days_of(p4, s4, test); c["test_profit"] = float(np.mean([r["profit"] for r in rr])); c["days"] = pick(rr); c.pop("x")
            res["modes"][mode] = dict(candidates=cands, selected_seed=sel["seed"], price=sel["price"], share=sel["share"], days=sel["days"], search_profit_pooled=sel["search_profit_pooled"])
            print(a.cell, mode, "selected", sel["seed"], sel["kind"], np.round(sel["price"], 3), np.round(sel["share"], 3), "pooled", round(sel["search_profit_pooled"]), round((time.time() - t0) / 60), "min", flush=True)
    pr = {"A": res["A"]["days"]["profit"], "D": res["D"]["days"]["profit"], "B": res["modes"]["B"]["days"]["profit"], "C": res["modes"]["C"]["days"]["profit"]}
    res["paired"] = {"D_minus_B": paired(pr["B"], pr["D"]), "D_minus_C": paired(pr["C"], pr["D"]), "B_minus_A": paired(pr["A"], pr["B"]), "C_minus_A": paired(pr["A"], pr["C"]), "D_minus_A": paired(pr["A"], pr["D"])}
    res["paired"].update(shapley(pr))
    res["elapsed_min"] = (time.time() - t0) / 60
    (out / (a.cell + "_decomp.json")).write_text(json.dumps(res, indent=1))
    print("done", a.cell, {k: np.round(v[0]) for k, v in res["paired"].items()}, round(res["elapsed_min"]), "min", flush=True)


if __name__ == "__main__":
    main()
