#!/usr/bin/env python
"""Round 14 U1: search noise of the static references (no new search).
  python tools/r14_u1.py spread [--dir ../artifacts/v2_runs/r10/proto2]     -> artifacts/v2_runs/r11/u1_spread.{md,json}   (local, JSON files only)
      per protocol-v2 cell: the 3 search seeds' constant and (b) candidates, each scored on the 20 CRN test days (constant candidates from the cell's constgrid file):
      candidate mean, max - min, and the selected solution's paired CI against the best / worst candidate.
  python tools/r14_u1.py near --setting S1 --market M2 [--tag _x] [--workers 14] [--out DIR]   -> <out>/<cell>_near.json
      near-optimal range of the constant share: (p*, s) for s = s* +- 0.1 (step 0.025), p fixed at p*, on the 20 CRN test days; 'range' = the s values whose paired difference to the best
      point has a 95% CI containing 0 (computed by 'spread' / the summary).  p* and s* come from <out>/<cell>.json.  New simulations (about 180 days of the cell's setting)."""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
W = Path(__file__).resolve().parents[2]; PROTO = W / "artifacts/v2_runs/r10/proto2"; OUT = W / "artifacts/v2_runs/r11"


def ci(d): d = np.asarray(d, float); return float(1.96 * d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")


def spread(a):
    d = Path(a.dir); rows = []; md = ["## U1：静态参照的搜索噪声（3 个搜索种子的候选在 20 个 CRN 测试日上的评估）", "",
                                       "| cell | 常数候选均值 | 常数 max−min | 选中常数 − 最差候选（CI） | (b) 候选均值 | (b) max−min | 选中 (b) − 最差候选（CI） | (b) − 常数 选中（CI） | 噪声/增益 |", "|---|---|---|---|---|---|---|---|---|"]
    for f in sorted(d.glob("*.json")):
        n = f.name[:-5]
        if any(x in n for x in ("_start_", "constgrid", "_near", "_cache")): continue
        c = json.loads(f.read_text())
        if "const_search" not in c or "b_search" not in c or not (d / (n + "_constgrid.json")).exists(): continue
        g = json.loads((d / (n + "_constgrid.json")).read_text())
        cd = [np.array(g["points"][x["grid_index"]]["days"]["profit"], float) for x in c["const_search"]]
        bd = [np.array(x["days"]["profit"], float) for x in c["b_search"] if "days" in x]
        sel_c = np.array(c["const"]["days"]["profit"], float); sel_b = np.array(c["b"]["days"]["profit"], float)
        mc, mb = [x.mean() for x in cd], [x.mean() for x in bd]
        wc, wb = cd[int(np.argmin(mc))], bd[int(np.argmin(mb))]
        gain = sel_b.mean() - sel_c.mean()
        r = dict(cell=n, const_means=mc, const_range=float(max(mc) - min(mc)), b_means=mb, b_range=float(max(mb) - min(mb)), const_vs_worst=[float((sel_c - wc).mean()), ci(sel_c - wc)],
                 b_vs_worst=[float((sel_b - wb).mean()), ci(sel_b - wb)], b_minus_const=[float(gain), ci(sel_b - sel_c)], noise_over_gain=float(max(max(mc) - min(mc), max(mb) - min(mb)) / abs(gain)) if gain else None)
        rows.append(r)
        md.append("| %s | %.0f | %.0f | %+.0f ±%.0f | %.0f | %.0f | %+.0f ±%.0f | %+.0f ±%.0f | %s |" % (n, np.mean(mc), r["const_range"], *r["const_vs_worst"], np.mean(mb), r["b_range"], *r["b_vs_worst"], *r["b_minus_const"],
                                                                                                 "%.2f" % r["noise_over_gain"] if r["noise_over_gain"] else "-"))
    (OUT / "u1_spread.md").write_text("\n".join(md) + "\n"); (OUT / "u1_spread.json").write_text(json.dumps(rows, indent=1)); print("\n".join(md))


def near(a):
    import r10_static as R, signal_lib as L, static_reference as SR
    from multiprocessing import Pool
    seeds = SR.EVAL_SEEDS
    if getattr(a, "nyc", None):   # round 17: NYC cells (2880-minute days, 10 CRN test days 201-210, before_dispatch preset); cell names sb_M2 / sb30_M2 as written by r10_proto --nyc
        import t3_nyc_static as N
        N.SUFFIX = "_bd"; SR.MINUTES = 2880; seeds = tuple(range(201, 211)); kw = N.build_kw(a.nyc); folder = str(N.CFG[a.nyc]["folder"]); a.setting, a.market = a.nyc, "M2"
    cell = "{}_{}{}".format(a.setting, a.market, a.tag); out = Path(a.out); c = json.loads((out / (cell + "_start_P1.json")).read_text())   # the start file holds the selected constant solution
    p, s = float(np.ravel(c["p_star"])[0]), float(np.ravel(c["s_star"])[0])
    if not getattr(a, "nyc", None): kw = R.kw_of(a.setting, a.market); folder = str(L.SETTINGS[a.setting]["folder"])
    if getattr(a, "scenario_dir", None): folder = str(Path(a.scenario_dir).resolve())
    for item in a.override:
        k, v = item.split("=", 1)
        try: kw[k] = float(v)
        except ValueError: kw[k] = v
    grid = [round(x, 5) for x in np.arange(s - 0.1, s + 0.1 + 1e-9, 0.025) if 0.05 - 1e-9 <= x <= 1.2]
    with Pool(a.workers, initializer=SR._init, initargs=(folder, kw)) as pool:
        res = pool.map(R.day, [(p, float(x), 1, d) for x in grid for d in seeds])
    n = len(seeds); pts = [dict(price=p, share=x, days={k: [res[i * n + j][k] for j in range(n)] for k in ("profit", "driver_hourly", "mean_active", "driver_income", "consumer_surplus", "orders")}) for i, x in enumerate(grid)]
    (out / (cell + "_near.json")).write_text(json.dumps(dict(cell=cell, p_star=p, s_star=s, points=pts))); print("done", cell, len(grid), "points")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("spread"); s.add_argument("--dir", default=str(PROTO)); s.set_defaults(f=spread)
    n = sub.add_parser("near"); n.add_argument("--setting"); n.add_argument("--nyc", choices=["sb30", "sb"], help="round 17: NYC scenario (replaces --setting / --market)"); n.add_argument("--market", default="M2"); n.add_argument("--tag", default=""); n.add_argument("--workers", type=int, default=14)
    n.add_argument("--out", default=str(PROTO)); n.add_argument("--override", action="append", default=[]); n.add_argument("--scenario_dir"); n.set_defaults(f=near)
    a = ap.parse_args(); a.f(a)
