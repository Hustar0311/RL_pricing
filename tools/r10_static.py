#!/usr/bin/env python
"""Round 10: static references of one cell under before_dispatch, with PAIRED statistics on the 20 CRN test days (201-220).
  python tools/r10_static.py --setting S1 --market M2 [--kmean K] [--kdelta D] [--q Q] [--preset_file driver_model_v2e_w025_bdB.json] --out DIR --tag _x --workers 14
Searches (search days 101/102): constant (p*, s*), (b) = price and share by 4 periods (evolution strategy + coordinate search, as tools/t3_static.py).
Evaluation (test days, same seeds for every policy -> paired): profit, orders, driver income, driver hourly pay, online vehicles overall and by 4 periods,
price / share by period.  Output <out>/<setting>_<market><tag>.json with per-day arrays for paired differences (b) - const."""
import argparse, json, os, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import signal_lib as L, static_reference as SR, t2b_static as B, r9_gate as G, t3_static as T3S  # noqa
import evaluation as ev  # noqa

PRESET_B = "driver_model_v2e_w025_bdB.json"


def kw_of(setting, market, kmean=None, kdelta=None, q=1.0, preset_file=PRESET_B):
    new = "preset_file" in L.SETTINGS.get(setting, {})   # round 14 settings: driver-model entries live in configs/<preset_file>
    if new:
        preset_file = L.SETTINGS[setting]["preset_file"]
    if kmean is None and market not in ("M0", "M3"):   # target-B kappa from the preset file (kw_for itself reads the sd_v2e_w025 base preset: only kappa_mean differs)
        kmean = json.loads((L.ROOT / "configs" / preset_file).read_text())["presets"]["sd_v2e_w025_bdB"]["scenarios"][setting]["kappa_mean"]
    kw = G.kw_for(setting, "before_dispatch", kmean, market)
    if kdelta is not None and market not in ("M0", "M3"):
        kw["driver_kappa_delta"] = kdelta
    if q != 1.0:
        kw["driver_dropoff_decision_prob"] = q
    return kw


def day(a):
    price, share, periods, seed = a
    scenario, cfg = SR._STATE["scenario"], SR._STATE["config"]
    n = scenario[0].shape[0]
    rec, nveh, _ = ev.run_policy(scenario, ev.StaticPolicy(n, price, share, periods), seed, cfg, minutes=SR.MINUTES)
    s = ev.summarize(rec, nveh)
    T = len(rec)
    idx = np.arange(T) * 4 // T
    act = np.array([r["active"] for r in rec], float); srv = np.array([r["served"] for r in rec], float); ent = np.array([r["entered"] for r in rec], float)
    pay = np.array([r["driver_pay"] for r in rec], float)
    per = lambda x, f=np.mean: [float(f(x[idx == k])) for k in range(4)]
    return dict(profit=s["profit"], orders=s["orders"], driver_income=s["driver_income"], driver_hourly=s["driver_hourly"], mean_active=s["mean_active"], revenue=s["revenue"], consumer_surplus=s["consumer_surplus"],
                switches=s["switches_per_vehicle_day"], active_period=per(act), served_period=per(srv, np.sum), entered_period=per(ent, np.sum), income_period=per(pay, np.sum),
                price_period=per(np.array([r["price_mean"] for r in rec], float)), share_period=per(np.array([r["share_mean"] for r in rec], float)))


def describe(pool, price, share, periods):
    price, share = np.atleast_1d(price).astype(float), np.atleast_1d(share).astype(float)
    days = pool.map(day, [(price if periods > 1 else float(price[0]), share if periods > 1 else float(share[0]), periods, s) for s in SR.EVAL_SEEDS])
    return dict(price=price.tolist(), share=share.tolist(), days={k: [d[k] for d in days] for k in days[0]})


def paired(x, y):
    d = np.array(y, float) - np.array(x, float)
    return float(d.mean()), float(1.96 * d.std(ddof=1) / np.sqrt(len(d)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True); ap.add_argument("--market", required=True, choices=["M0", "M1", "M2", "M3", "T3c"])
    ap.add_argument("--kmean", type=float); ap.add_argument("--kdelta", type=float); ap.add_argument("--q", type=float, default=1.0)
    ap.add_argument("--preset_file", default=PRESET_B); ap.add_argument("--out", required=True); ap.add_argument("--tag", default=""); ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--b_seeds", type=int, nargs="+", default=[0, 1, 2], help="(b) search seeds (user decision 2026-12-14: 3 seeds, keep the one with the best SEARCH-day profit, report the range)")
    ap.add_argument("--start_b", default=None, help="json with p_star/s_star (4-period) used to seed the (b) search instead of (p*, s*)")
    a = ap.parse_args()
    t0 = time.time()
    kw = kw_of(a.setting, a.market, a.kmean, a.kdelta, a.q, a.preset_file)
    folder = str(L.SETTINGS[a.setting]["folder"])
    SR._init(folder, kw)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cell = "{}_{}{}".format(a.setting, a.market, a.tag)
    res = dict(cell=cell, config=kw, q=a.q, timing="before_dispatch")
    with Pool(a.workers, initializer=SR._init, initargs=(folder, kw)) as pool:
        cps = SR.const_ps(pool); p1, s1 = cps["p_star"], cps["s_star"]
        res["boundary"] = dict(p=cps["boundary_p"], s=cps["boundary_s"])
        print(cell, "const", p1, s1, res["boundary"], round((time.time() - t0) / 60), "min", flush=True)
        cp = SR.const_p(pool); p_const = cp["p_star"]
        p4, _ = T3S.search_price4(pool, p_const)
        search = lambda pr, sh, per: SR.evaluate(np.atleast_1d(pr), np.atleast_1d(sh), SR.SEARCH_SEEDS, per)[0]
        p0_choice = "price4" if search(p4, [0.75] * 4, 4) > search(p_const, [0.75], 1) else "const"
        print(cell, "P0", p_const, p4.round(3), p0_choice, flush=True)
        cands = []
        for bs in a.b_seeds:
            x, v = B.search(pool, 4, p1, s1, seed=bs)
            cands.append((bs, x, float(v)))
            print(cell, "b seed", bs, x.round(3), "search profit", round(v), round((time.time() - t0) / 60), "min", flush=True)
        best = max(cands, key=lambda c: c[2]); xb = best[1]
        res["b_search"] = [dict(seed=c[0], price=c[1][:4].tolist(), share=c[1][4:].tolist(), search_profit=c[2]) for c in cands]
        res["b_search_selected_seed"] = best[0]
        res["const"] = describe(pool, p1, s1, 1)
        res["b"] = describe(pool, xb[:4], xb[4:], 4)
        for r_, c_ in zip(res["b_search"], cands):   # test-day result of every seed (for the range only; the selection used the search days)
            r_["test_profit"] = float(np.mean(describe(pool, c_[1][:4], c_[1][4:], 4)["days"]["profit"])) if c_[0] != best[0] else float(np.mean(res["b"]["days"]["profit"]))
        res["ref_p1_s075"] = describe(pool, 1.0, 0.75, 1)
        res["P0_const"] = describe(pool, p_const, 0.75, 1); res["P0_price4"] = describe(pool, p4, [0.75] * 4, 4); res["P0_choice"] = p0_choice
    for k in ("profit", "orders", "driver_income", "driver_hourly", "mean_active", "consumer_surplus"):
        res["b_minus_const_" + k] = paired(res["const"]["days"][k], res["b"]["days"][k])
    pc, pb = np.mean(res["const"]["days"]["profit"]), np.mean(res["b"]["days"]["profit"])
    rel = (np.array(res["b"]["days"]["profit"]) / pc - np.array(res["const"]["days"]["profit"]) / pc)
    res["b_gain_range_pct"] = [float(100 * (min(r["test_profit"] for r in res["b_search"]) / pc - 1)), float(100 * (max(r["test_profit"] for r in res["b_search"]) / pc - 1))]   # over the search seeds, vs the constant
    res["b_gain_pct"] = [float(100 * rel.mean()), float(100 * 1.96 * rel.std(ddof=1) / np.sqrt(len(rel)))]
    res["elapsed_min"] = (time.time() - t0) / 60
    (out / (cell + ".json")).write_text(json.dumps(res, indent=1))
    (out / (cell + "_start_P0.json")).write_text(json.dumps(dict(periods=4, p_star=[float(x) for x in p4], s_star=[0.75] * 4) if p0_choice == "price4" else dict(p_star=p_const, s_star=0.75)))
    (out / (cell + "_start_P1.json")).write_text(json.dumps(dict(p_star=p1, s_star=s1)))
    (out / (cell + "_start_b.json")).write_text(json.dumps(dict(periods=4, p_star=[float(x) for x in xb[:4]], s_star=[float(x) for x in xb[4:]])))
    print("done", cell, "const", round(pc), (p1, s1), "b", round(pb), "gain%", np.round(res["b_gain_pct"], 2), "range over seeds", np.round(res["b_gain_range_pct"], 2), round(res["elapsed_min"]), "min", flush=True)


if __name__ == "__main__":
    main()
