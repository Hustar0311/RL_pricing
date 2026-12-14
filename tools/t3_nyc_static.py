#!/usr/bin/env python
"""Round 8 task 5: NYC static references under sd_v2e_w025 (low priority, single process, resumable; run under nice).
  python tools/t3_nyc_static.py --which sb     # nyc242_sb (M2, derived supply-constrained): constant (p*, s*) and 4-period (b)
  python tools/t3_nyc_static.py --which orig   # NYC-242 original: best price at s = 0.75, then price by 4 periods at s = 0.75
Coarse grid price 1/3, 0.4..3.0 step 0.1; share 0.1..1.0 step 0.1; 5 search days (101-105), 10 evaluation days (201-210), 2880-minute evaluations.
4-period search budget <= 2x the constant search (here 1 + 8 x 14 + 32 = 145 candidates x 5 days vs 28 x 10 x 5 + fine 9 x 5).
Every single evaluation is cached in artifacts/v2_runs/t3_static/nyc_<which>_cache.json (restart continues)."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import signal_lib as L  # noqa
import static_reference as SR  # noqa
import driver_preset as DP  # noqa

OUT = L.WORK / "artifacts" / "v2_runs" / "t3_static"
SEARCH, EVAL = tuple(range(101, 106)), tuple(range(201, 211))
CFG = dict(sb=dict(key="nyc242_sb", folder=L.WORK / "scenarios" / "nyc242_sb", entry=True), orig=dict(key="nyc242", folder=L.WORK / "RL_pricing_baseline" / "nyc_small", entry=False),
           sb30=dict(key="nyc30_sb", folder=L.WORK / "scenarios" / "nyc30_sb", entry=True), orig30=dict(key="nyc30", folder=L.WORK / "scenarios" / "nyc_agg30", entry=False))
# two-step search (user decision 2026-12-11): the full grid runs on the NYC-30 scenarios (sb30, orig30); NYC-242 (sb, orig) only searches around that optimum
# (price +-0.3, share +-0.15).  The 4-period search budget stays <= 2x the constant search.
REGION_FROM = dict(sb="sb30", orig="orig30")


SUFFIX = ""   # round 10: "_bd" = before_dispatch with the sd_v2e_w025_bdB preset (output files nyc_<which>_bd*.json); "" = legacy order, unchanged


def build_kw(which):
    c = CFG[which]
    pf, pn = ("driver_model_v2e_w025_bdB.json", "sd_v2e_w025_bdB") if SUFFIX else ("driver_model_v2e_w025.json", "sd_v2e_w025")
    data, _ = DP.load(str(L.ROOT / "configs" / pf)); p = data["presets"][pn]; sc = p["scenarios"][c["key"]]
    return dict(**({"driver_decision_timing": "before_dispatch"} if SUFFIX else {}), use_passenger_entry_br=c["entry"], passenger_model="M2", passenger_wait_sensitivity=0.1, use_driver_online_br=True, driver_state_dependence=True,
                beta_driver=sc["theta_d"], driver_kappa_mean=sc["kappa_mean"], driver_kappa_delta=sc["kappa_delta"], driver_decision_period=30,
                driver_earnings_signal="available", driver_signal_demand="entered", driver_signal_unmet_weight=0.25)


class Cache:
    def __init__(self, path):
        self.path = path; self.d = json.loads(path.read_text()) if path.exists() else {}

    def profit(self, price, share, periods, seeds):
        pr, sh = np.atleast_1d(price).astype(float), np.atleast_1d(share).astype(float)
        tot = []
        for s in seeds:
            k = "%s|%s|%d|%d" % (",".join("%.4f" % x for x in pr), ",".join("%.4f" % x for x in sh), periods, s)
            if k not in self.d:
                self.d[k] = SR.evaluate(pr if periods > 1 else float(pr[0]), sh if periods > 1 else float(sh[0]), (s,), periods)[1][0]["profit"]
                if len(self.d) % 10 == 0:
                    self.path.write_text(json.dumps(self.d))
            tot.append(self.d[k])
        return float(np.mean(tot))


def es4(cache, dim_s, p0, s0, seed=0, generations=8, population=14):
    """generations/population are lowered by the caller for the restricted NYC-242 search (budget rule)."""
    rs = np.random.RandomState(seed); d = 4 + dim_s
    mean = np.r_[np.full(4, p0), np.full(dim_s, s0)]
    lo, hi = np.r_[np.full(4, 1 / 3), np.full(dim_s, 0.05)], np.r_[np.full(4, 3.0), np.full(dim_s, 1.2)]
    sigma = np.r_[np.full(4, 0.25), np.full(dim_s, 0.1)]
    f = lambda x: cache.profit(x[:4], x[4:] if dim_s else [s0] * 4, 4, SEARCH) if dim_s else cache.profit(x[:4], [0.75] * 4, 4, SEARCH)
    best, bv = mean.copy(), f(mean)
    for _ in range(generations):
        cand = np.clip(mean + sigma * rs.randn(population, d), lo, hi)
        vals = np.array([f(x) for x in cand]); order = np.argsort(vals)[::-1][: population // 3]; mean = cand[order].mean(0)
        if vals[order[0]] > bv:
            best, bv = cand[order[0]].copy(), float(vals[order[0]])
        sigma *= 0.8
    steps = np.r_[np.full(4, 0.05), np.full(dim_s, 0.025)]
    for _ in range(2):
        for k in range(d):
            for sg in (1, -1):
                t = best.copy(); t[k] = np.clip(t[k] + sg * steps[k], lo[k], hi[k]); v = f(t)
                if v > bv:
                    best, bv = t, v
    return best, bv


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--which", choices=list(CFG), required=True)
    ap.add_argument("--timing", choices=["legacy", "before_dispatch"], default="legacy")
    a = ap.parse_args()
    global SUFFIX
    SUFFIX = "_bd" if a.timing == "before_dispatch" else ""
    SR.MINUTES = 2880
    kw = build_kw(a.which); SR._init(str(CFG[a.which]["folder"]), kw)
    cache = Cache(OUT / ("nyc_%s%s_cache.json" % (a.which, SUFFIX))); t0 = time.time(); res = dict(which=a.which, config=kw)
    full = a.which in ("sb30", "orig30")
    prices = np.r_[1 / 3, np.round(np.arange(0.4, 3.0 + 1e-9, 0.1), 4)]
    gens, pop = (8, 14) if full else (5, 12)
    if a.which in REGION_FROM:   # restricted region around the NYC-30 optimum
        cf = OUT / ("nyc_%s%s.json" % (REGION_FROM[a.which], SUFFIX))
        if not cf.exists() and SUFFIX:   # NYC-30 not re-searched under before_dispatch: centre the NYC-242 region on the legacy NYC-30 optimum (round 10 decision, see the report)
            cf = OUT / ("nyc_%s.json" % REGION_FROM[a.which]); res["region_from_legacy_nyc30"] = True
        c = json.loads(cf.read_text())
        pc, sc_ = c.get("p_star", c.get("p_const")), c.get("s_star", 0.75)
        prices = np.unique(np.round(np.clip(np.arange(pc - 0.3, pc + 0.3 + 1e-9, 0.1), 1 / 3, 3.0), 4))
        res["region"] = dict(center_from=REGION_FROM[a.which], p=pc, s=sc_)
    if a.which in ("sb", "sb30"):
        if full:
            shares = np.round(np.arange(0.1, 1.0 + 1e-9, 0.1), 4)
        else:
            shares = np.unique(np.round(np.clip(np.arange(sc_ - 0.15, sc_ + 0.15 + 1e-9, 0.05), 0.05, 1.2), 4))
        grid = {(float(p), float(s)): cache.profit(p, s, 1, SEARCH) for p in prices for s in shares}
        (p0, s0) = max(grid, key=grid.get)
        fine = np.unique(np.round(np.clip(np.arange(p0 - 0.1, p0 + 0.1 + 1e-9, 0.025), 1 / 3, 3.0), 5))
        pf = {float(p): cache.profit(p, s0, 1, SEARCH) for p in fine}; p_star = max(pf, key=pf.get)
        res.update(p_star=p_star, s_star=s0, boundary=dict(p=bool(p0 in (prices[0], prices[-1])), s=bool(s0 in (shares[0], shares[-1]))), n_const_evals=len(grid) + len(pf))
        xb, vb = es4(cache, 4, p_star, s0, generations=gens, population=pop)
        res["b"] = dict(price=xb[:4].tolist(), share=xb[4:].tolist(), search_profit=vb, n_cand=1 + gens * pop + 32)
        cases = dict(const=(p_star, s0, 1), b=(xb[:4], xb[4:], 4))
    else:
        pcs = {float(p): cache.profit(p, 0.75, 1, SEARCH) for p in prices}; p_const = max(pcs, key=pcs.get)
        fine = np.unique(np.round(np.clip(np.arange(p_const - 0.1, p_const + 0.1 + 1e-9, 0.025), 1 / 3, 3.0), 5))
        pf = {float(p): cache.profit(p, 0.75, 1, SEARCH) for p in fine}; p_const = max(pf, key=pf.get)
        res.update(p_const=p_const, boundary_p=bool(p_const in (prices[0], prices[-1])), n_const_evals=len(pcs) + len(pf))
        x4, v4 = es4(cache, 0, p_const, 0.75, generations=gens, population=pop)
        res["price4"] = dict(price=x4[:4].tolist(), share=[0.75] * 4, search_profit=v4, n_cand=1 + gens * pop + 16)
        cases = dict(const_s075=(p_const, 0.75, 1), price4_s075=(x4[:4], [0.75] * 4, 4))
    ev = {}
    for name, (pr, sh, per) in cases.items():
        days = [cache.profit(pr, sh, per, (s,)) for s in EVAL]
        ev[name] = dict(price=np.atleast_1d(pr).tolist(), share=np.atleast_1d(sh).tolist(), mean=float(np.mean(days)), ci=float(1.96 * np.std(days, ddof=1) / len(days) ** 0.5), days=days)
    res["evaluations"] = ev; res["elapsed_h"] = (time.time() - t0) / 3600
    cache.path.write_text(json.dumps(cache.d))
    (OUT / ("nyc_%s%s.json" % (a.which, SUFFIX))).write_text(json.dumps(res, indent=1)); print("done", a.which, {k: round(v["mean"]) for k, v in ev.items()}, flush=True)


if __name__ == "__main__":
    main()
