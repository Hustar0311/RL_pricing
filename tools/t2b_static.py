#!/usr/bin/env python
"""Round 7 T2b: 4-period static optima on S1 at w = 0.25 (same simulator configuration as the T1 of r7_gradient/t1_w0p25).
  (a) price by period, one constant share      : (p_1..p_4, s)      5 parameters
  (b) price and share by period                : (p_1..p_4, s_1..s_4) 8 parameters -- the 'four_period' entry of the T1 file; searched again here with more generations
Search days 101/102, test days 201-220 (CRN, same as every other reference).  Writes artifacts/v2_runs/t2b/S1_static.json and the warm-start files."""
import argparse, json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import signal_lib as L  # noqa
import static_reference as SR  # noqa
import t1_static as T1  # noqa

OUT = L.WORK / "artifacts" / "v2_runs" / "t2b"
PRESET = str(L.WORK / "artifacts" / "nyc_driver_params" / "driver_model_v2e_draft.json")


def job(args):
    price, share, seeds = args
    return SR.evaluate(np.asarray(price), np.asarray(share), seeds, periods=4)[0]


def search(pool, dim_s, p0, s0, generations=8, population=14, seed=0):
    """Evolution strategy then coordinate search; x = (p_1..p_4, s_1..s_dim_s)."""
    rs = np.random.RandomState(seed)
    d = 4 + dim_s
    mean = np.r_[np.full(4, p0), np.full(dim_s, s0)]
    lo, hi = np.r_[np.full(4, 1 / 3), np.full(dim_s, 0.05)], np.r_[np.full(4, 3.0), np.full(dim_s, 1.2)]
    sigma = np.r_[np.full(4, 0.25), np.full(dim_s, 0.1)]
    f = lambda xs: pool.map(job, [(x[:4], x[4:], SR.SEARCH_SEEDS) for x in xs])
    best, best_val = mean.copy(), f([mean])[0]
    for _ in range(generations):
        cand = np.clip(mean + sigma * rs.randn(population, d), lo, hi)
        vals = np.array(f(list(cand)))
        order = np.argsort(vals)[::-1][: population // 3]
        mean = cand[order].mean(0)
        if vals[order[0]] > best_val:
            best, best_val = cand[order[0]].copy(), float(vals[order[0]])
        sigma *= 0.8
    steps = np.r_[np.full(4, 0.05), np.full(dim_s, 0.025)]
    for _ in range(2):
        for k in range(d):
            for sign in (+1, -1):
                trial = best.copy(); trial[k] = np.clip(trial[k] + sign * steps[k], lo[k], hi[k])
                v = f([trial])[0]
                if v > best_val:
                    best, best_val = trial, v
    return best, best_val


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    t0 = time.time()
    t1 = json.loads((L.WORK / "artifacts/v2_runs/r7_gradient/t1_w0p25/S1.json").read_text())
    kw = T1.preset_kw("S1", "sd_v2e", PRESET)[0]
    uw = json.loads((L.WORK / "artifacts/v2_runs/r7_gradient/uw_params.json").read_text())["0.25|S1"]
    kw["driver_signal_unmet_weight"] = 0.25; kw["driver_kappa_mean"] = uw["kmean"]
    folder = str(L.SETTINGS["S1"]["folder"])
    SR._init(folder, kw)
    res = {"p_star": t1["p_star"], "s_star": t1["s_star"], "start": "r7_gradient/t1_w0p25/S1.json"}
    with Pool(a.workers, initializer=SR._init, initargs=(folder, kw)) as pool:
        xa, va = search(pool, 1, t1["p_star"], t1["s_star"])
        res["a_price4_const_share"] = dict(price=xa[:4].tolist(), share=float(xa[4]), search_profit=va)
        xb, vb = search(pool, 4, t1["p_star"], t1["s_star"])
        res["b_price4_share4"] = dict(price=xb[:4].tolist(), share=xb[4:].tolist(), search_profit=vb)
        res["b_from_T1_file"] = t1["four_period"]
        for key, (pr, sh) in dict(const=(t1["p_star"], t1["s_star"]), a=(xa[:4], [xa[4]]), b=(xb[:4], xb[4:]), b_T1_file=(t1["four_period"]["price"], t1["four_period"]["share"])).items():
            cells = SR.evaluate(np.asarray(pr), np.asarray(sh), SR.EVAL_SEEDS, periods=4 if key != "const" else 1)[1]
            pf = [m["profit"] for m in cells]
            res["test_" + key] = dict(mean=float(np.mean(pf)), ci=float(1.96 * np.std(pf, ddof=1) / len(pf) ** 0.5), n_days=len(pf))
            print(key, res["test_" + key], flush=True)
    res["elapsed_min"] = (time.time() - t0) / 60
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "S1_static.json").write_text(json.dumps(res, indent=1))
    for name, p, s in (("start_b.json", xb[:4], xb[4:]), ("start_a.json", xa[:4], np.full(4, xa[4]))):
        (OUT / name).write_text(json.dumps(dict(periods=4, p_star=[float(x) for x in p], s_star=[float(x) for x in s])))
    print("done", res["elapsed_min"], "min")


if __name__ == "__main__":
    main()
