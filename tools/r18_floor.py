#!/usr/bin/env python
"""Round 18, task B: static sensitivity to a floor on the platform share (nyc30_sb, protocol v2, before_dispatch, q = 1, M2).

For every fixed share s of --shares the platform only searches the price: a constant price and a 4-period price (P0 style, share fixed at s).
Protocol v2: 3 sets x 8 search days, 3 search seeds (own set), fine 0.025 grid, selection by the pooled 24-day mean, 10 CRN test days (201-210).
With the share fixed at the floor s_min the constrained optimum for s >= s_min is checked on s_min, s_min + 0.025, s_min + 0.05.
  python tools/r18_floor.py --out artifacts/v2_runs/r18 --workers 60 --cache <file>   [R10_PROTO_TINY=1: plumbing test only]
Output <out>/sb30_floor.json (per share: const / price4 solution, test-day metrics, search profits)."""
import argparse, json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import r10_proto as P  # noqa
import static_reference as SR  # noqa

METRICS = ("profit", "orders", "driver_income", "driver_hourly", "mean_active", "consumer_surplus")


def days_of(rr):
    return {k: [x[k] for x in rr] for k in rr[0]}


def price4_fixed(pool, p_const, days, s):
    """coordinate search of the 4-period price at the fixed share s (steps 0.1, 0.05, 0.025; at most 3 rounds per step), as P.search_price4."""
    best = np.full(4, p_const); val = float(P.profits(pool, [(best, [s] * 4)], days, 4)[0].mean())
    for step in (0.1, 0.05, 0.025):
        for _ in range(3):
            nb = []
            for k in range(4):
                for sg in (1, -1):
                    t = best.copy(); t[k] = np.clip(t[k] + sg * step, P.P_LO, P.P_HI); nb.append(t)
            v = P.profits(pool, [(t, [s] * 4) for t in nb], days, 4)[0].mean(1)
            if v.max() > val:
                best, val = nb[int(np.argmax(v))].copy(), float(v.max())
            else:
                break
    return best, val


def search_share(pool, s, t0, do_price4=True):
    D, POOLED, TEST = P.D, P.POOLED, P.TEST
    pc = np.round(np.arange(0.4, P.P_HI + 1e-9, 0.1), 4) if not P.TINY else np.array([0.9, 1.1])
    v0 = P.profits(pool, [(p, s) for p in pc], D[0], 1)[0].mean(1); i = int(np.argmax(v0)); pb = float(pc[i])
    boundary = dict(p_lo=bool(i == 0), p_hi=bool(i == len(pc) - 1))
    w = 0.025 if P.TINY else 0.1
    pf = np.unique(np.round(np.clip(np.arange(pb - w, pb + w + 1e-9, 0.025), P.P_LO, P.P_HI), 5))
    sp = P.profits(pool, [(float(p), s) for p in pf], POOLED, 1)[0]                      # (n, 24)
    cand = []
    for j in range(3):
        own = sp[:, len(D[0]) * j:len(D[0]) * (j + 1)].mean(1); g = int(np.argmax(own))
        cand.append(dict(seed=j, price=float(pf[g]), search_profit_own=float(own[g]), search_profit_pooled=float(sp[g].mean()), index=g))
    sel = max(cand, key=lambda c: c["search_profit_pooled"]); p1 = sel["price"]
    const_days = days_of(P.rmap(pool, [(p1, s, 1, d) for d in TEST]))
    for c in cand:
        c["test_profit"] = float(np.mean(days_of(P.rmap(pool, [(c["price"], s, 1, d) for d in TEST]))["profit"]))
    c4 = []
    for j in (range(3) if do_price4 else ()):
        x, v = price4_fixed(pool, p1, D[j], s)
        c4.append(dict(seed=j, price=x.tolist(), search_profit_own=v, search_profit_pooled=float(P.profits(pool, [(x, [s] * 4)], POOLED, 4)[0].mean())))
    sel4 = max(c4, key=lambda c: c["search_profit_pooled"]) if c4 else None
    for c in c4:
        r = P.rmap(pool, [(np.array(c["price"]), np.full(4, s), 4, d) for d in TEST]); c["test_profit"] = float(np.mean([x["profit"] for x in r])); c["days"] = days_of(r)
    choice = "price4" if sel4 is not None and sel4["search_profit_pooled"] > sel["search_profit_pooled"] else "const"
    print("share", s, "const", p1, "price4", None if sel4 is None else np.round(sel4["price"], 3), choice, round((time.time() - t0) / 60), "min", flush=True)
    return dict(share=s, boundary=boundary, const=dict(price=p1, days=const_days, search=cand, selected_seed=sel["seed"]),
                price4=None if sel4 is None else dict(price=sel4["price"], days=next(c["days"] for c in c4 if c["seed"] == sel4["seed"]), search=[{k: v for k, v in c.items() if k != "days"} for c in c4], selected_seed=sel4["seed"]),
                choice=choice)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nyc", default="sb30", choices=["sb30", "sb"]); ap.add_argument("--floors", default="0.30,0.50")
    ap.add_argument("--offsets", default="0,0.025,0.05"); ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=14); ap.add_argument("--cache"); ap.add_argument("--price4_all", action="store_true", help="also the four-period price at the offset shares (default: only at the floors themselves)")
    a = ap.parse_args(); t0 = time.time()
    import t3_nyc_static as N
    N.SUFFIX = "_bd"; SR.MINUTES = 2880; P.TEST = tuple(range(201, 211)); kw = N.build_kw(a.nyc); folder = str(N.CFG[a.nyc]["folder"])
    if P.TINY: P.TEST = P.TEST[:2]
    if a.cache:
        P.CACHE["path"] = Path(a.cache); P.CACHE["d"] = json.loads(P.CACHE["path"].read_text()) if P.CACHE["path"].exists() else {}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    floors_f = {round(float(f), 4) for f in a.floors.split(",")}
    shares = sorted({round(float(f) + float(o), 4) for f in a.floors.split(",") for o in a.offsets.split(",")})
    res = dict(cell=a.nyc + "_floor", config=kw, protocol="v2", timing="before_dispatch", floors=[float(f) for f in a.floors.split(",")], shares=shares, test_days=[P.TEST[0], P.TEST[-1]], by_share={})
    with Pool(a.workers, initializer=SR._init, initargs=(folder, kw)) as pool:
        for s in shares:
            res["by_share"]["%.4f" % s] = search_share(pool, s, t0, do_price4=(s in floors_f or a.price4_all))
            P.flush_cache(); res["elapsed_min"] = (time.time() - t0) / 60
            (out / (a.nyc + "_floor.json")).write_text(json.dumps(res, indent=1))
    print("done", a.nyc, "floor", round(res["elapsed_min"]), "min", flush=True)


if __name__ == "__main__":
    main()
