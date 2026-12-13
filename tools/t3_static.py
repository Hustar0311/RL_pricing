#!/usr/bin/env python
"""Round 8: static references of one T3 cell (scenario x market) under sd_v2e_w025.
  python tools/t3_static.py --setting S1 --market M1 [--workers 4]
Produces (all on the 20 CRN test days 201-220, 95 % CI; search days 101/102):
  P0 : best constant price at s = 0.75, and price by 4 periods at s = 0.75; the one with the higher profit on the SEARCH days is the P0 reference / start
  P1 : constant (p*, s*)  (T1 grid: p 1/3, 0.4..3.0 step 0.1 + fine pass, s 0.05..1.2 step 0.05)
  b  : price and share by 4 periods (evolution strategy 8 generations x 14 + coordinate search, as in the round-7 T2b re-search)
Reused (not recomputed): S1/M2 constant references (r7_gradient/t1_w0p25) and b (t2b/S1_static.json); S0/M2 constant references were reused from t1_r6 (w = 1) in the first pass and redone under sd_v2e_w025 on 2026-12-10 (old files in t3_static/w1_superseded).
Writes artifacts/v2_runs/t3_static/<setting>_<market>.json and warm-start files <setting>_<market>_start_{P0,P1,b}.json."""
import argparse, json, os, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import signal_lib as L  # noqa
import static_reference as SR  # noqa
import t1_static as T1  # noqa
import t2b_static as B  # noqa

OUT = L.WORK / "artifacts" / "v2_runs" / "t3_static"
PRESETS = {"M1": ("sd_v2e_w025", "driver_model_v2e_w025.json", "M1"), "M2": ("sd_v2e_w025", "driver_model_v2e_w025.json", "M2"),
           "M0": ("m0_v0rules", "driver_model_m0_v0rules.json", "M0"),      # both sides original-paper rules
           "T3c": ("sd_v2e_w025", "driver_model_v2e_w025.json", "M0")}      # passenger original rule, driver sd_v2e_w025 (driver side only)


def search_price4(pool, p0, seed=0, generations=6, population=12):
    """Price by 4 periods at the fixed share 0.75."""
    rs = np.random.RandomState(seed)
    mean = np.full(4, p0); lo, hi = np.full(4, 1 / 3), np.full(4, 3.0); sigma = np.full(4, 0.25)
    f = lambda xs: pool.map(B.job, [(x, [0.75], SR.SEARCH_SEEDS) for x in xs])
    best, best_val = mean.copy(), f([mean])[0]
    for _ in range(generations):
        cand = np.clip(mean + sigma * rs.randn(population, 4), lo, hi)
        vals = np.array(f(list(cand)))
        order = np.argsort(vals)[::-1][: population // 3]
        mean = cand[order].mean(0)
        if vals[order[0]] > best_val:
            best, best_val = cand[order[0]].copy(), float(vals[order[0]])
        sigma *= 0.8
    for _ in range(2):
        for k in range(4):
            for sign in (+1, -1):
                trial = best.copy(); trial[k] = np.clip(trial[k] + sign * 0.05, lo[k], hi[k])
                v = f([trial])[0]
                if v > best_val:
                    best, best_val = trial, v
    return best, best_val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True, choices=["S0", "S1"]); ap.add_argument("--market", required=True, choices=["M0", "M1", "M2", "T3c"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--timing", choices=["legacy", "before_dispatch"], default="legacy", help="round 9: driver decision order (env RL_DRIVER_DECISION_TIMING, inherited by the pool)")
    ap.add_argument("--preset_file", default=None, help="driver preset file under configs/ (default: the cell's file)")
    ap.add_argument("--kdelta", type=float, default=None, help="round 9 task 6: override kappa_delta (needs --kmean)")
    ap.add_argument("--kmean", type=float, default=None, help="round 9 task 6: override kappa_mean")
    ap.add_argument("--tag", default="", help="suffix of the cell name / output files")
    ap.add_argument("--out", default=None, help="output folder (default artifacts/v2_runs/t3_static)")
    a = ap.parse_args()
    if a.timing != "legacy":
        os.environ["RL_DRIVER_DECISION_TIMING"] = a.timing
    out_dir = Path(a.out) if a.out else OUT
    t0 = time.time()
    cell = "{}_{}".format(a.setting, a.market)
    pname, pfile, pm = PRESETS[a.market]
    if a.preset_file:
        pfile = a.preset_file
        if pname != "m0_v0rules":
            pname = json.loads((L.ROOT / "configs" / pfile).read_text())["presets"].keys().__iter__().__next__()
    kw = T1.preset_kw(a.setting, pname, str(L.ROOT / "configs" / pfile), pm)[0]
    if a.kdelta is not None:
        kw["driver_kappa_delta"] = a.kdelta
    if a.kmean is not None:
        kw["driver_kappa_mean"] = a.kmean
    cell = cell + a.tag
    folder = str(L.SETTINGS[a.setting]["folder"])
    SR._init(folder, kw)
    res = dict(cell=cell, config=kw, reused=[], timing=a.timing, preset_file=pfile)
    reuse_const = reuse_b = None
    if cell == "S1_M2" and a.kdelta is None and a.timing == "legacy" and not a.preset_file:
        reuse_const = json.loads((L.WORK / "artifacts/v2_runs/r7_gradient/t1_w0p25/S1.json").read_text())
        reuse_b = json.loads((L.WORK / "artifacts/v2_runs/t2b/S1_static.json").read_text())["b_price4_share4"]
    out_dir.mkdir(parents=True, exist_ok=True)
    with Pool(a.workers, initializer=SR._init, initargs=(folder, kw)) as pool:
        if reuse_const:
            p_const, (p1, s1) = reuse_const["const_p_s075"]["p_star"], (reuse_const["p_star"], reuse_const["s_star"]); res["reused"].append("const")
            res["boundary"] = dict(p=reuse_const.get("boundary_p"), s=reuse_const.get("boundary_s"))
        else:
            cp = SR.const_p(pool); p_const = cp["p_star"]
            cps = SR.const_ps(pool); p1, s1 = cps["p_star"], cps["s_star"]
            res["boundary"] = dict(p=cps["boundary_p"], s=cps["boundary_s"], p_const_at_bound=p_const in (1 / 3, 3.0))
            print("const", p_const, p1, s1, res["boundary"], round((time.time() - t0) / 60), "min", flush=True)
        p4, p4_val = search_price4(pool, p_const)
        print("price4", p4.round(3), round((time.time() - t0) / 60), "min", flush=True)
        if reuse_b:
            xb = np.r_[reuse_b["price"], reuse_b["share"]]; res["reused"].append("b")
        else:
            xb, _ = B.search(pool, 4, p1, s1)
        print("b", xb.round(3), round((time.time() - t0) / 60), "min", flush=True)
        search = lambda pr, sh, per: SR.evaluate(np.atleast_1d(pr), np.atleast_1d(sh), SR.SEARCH_SEEDS, per)[0]
        sv_const, sv_p4 = search(p_const, [0.75], 1), search(p4, [0.75], 4)
        p0_choice = "price4" if sv_p4 > sv_const else "const"
        res["P0_choice"] = dict(choice=p0_choice, search_profit_const=float(sv_const), search_profit_price4=float(sv_p4))
        cells = dict(P0_const=T1.describe(p_const, 0.75, 1, "P0 constant price, s = 0.75"),
                     P0_price4=T1.describe(p4, [0.75] * 4, 4, "P0 price by 4 periods, s = 0.75"),
                     P1=T1.describe(p1, s1, 1, "P1 constant (p*, s*)"),
                     b=T1.describe(xb[:4], xb[4:], 4, "price and share by 4 periods"))
    res["evaluations"] = cells
    res["elapsed_min"] = (time.time() - t0) / 60
    (out_dir / (cell + ".json")).write_text(json.dumps(res, indent=1))
    (out_dir / (cell + "_start_P1.json")).write_text(json.dumps(dict(p_star=p1, s_star=s1)))
    (out_dir / (cell + "_start_P0.json")).write_text(json.dumps(dict(periods=4, p_star=[float(x) for x in p4], s_star=[0.75] * 4) if p0_choice == "price4" else dict(p_star=p_const, s_star=0.75)))
    (out_dir / (cell + "_start_b.json")).write_text(json.dumps(dict(periods=4, p_star=[float(x) for x in xb[:4]], s_star=[float(x) for x in xb[4:]])))
    print("done", cell, {k: (round(v["profit"]), round(v["profit_ci"])) for k, v in cells.items()}, p0_choice, round(res["elapsed_min"]), "min", flush=True)


if __name__ == "__main__":
    main()
