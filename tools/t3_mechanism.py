#!/usr/bin/env python
"""Round 8 mechanism diagnostic (no training): S1xM2 (or any cell) under the constant (p*, s*) and the 4-period (b), by 6-hour period.
  python tools/t3_mechanism.py --cell S1_M2 [--workers 2]
Per period, mean over the 20 CRN test days (+ 95 % CI over days): online vehicles, entering demand (requests/min and per period), served orders, unserved
(entered - served), unmatched requests that left, income signal omega, reference income, driver hourly pay (driver pay per online hour), profit.
Writes artifacts/v2_runs/t3/mechanism_<cell>.json and .md"""
import argparse, json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import signal_lib as L  # noqa
import static_reference as SR  # noqa
import evaluation as ev  # noqa
import t1_static as T1  # noqa
import t3_static as T3  # noqa

OUT = L.WORK / "artifacts" / "v2_runs" / "t3"


def one(args):
    price, share, periods, seed = args
    scenario, kw = SR._STATE["scenario"], SR._STATE["config"]
    n = scenario[0].shape[0]
    rec, nveh, _ = ev.run_policy(scenario, ev.StaticPolicy(n, price, share, periods), seed, kw, minutes=SR.MINUTES)
    out = []
    T = len(rec)
    for k in range(periods if periods > 1 else 4):
        r = [x for x in rec if (x["t"] % 1440) * 4 // 1440 == k]
        act = np.array([x["active"] for x in r], float); ent = np.array([x["entered"] for x in r]); srv = np.array([x["served"] for x in r], float)
        pay = np.array([x["driver_pay"] for x in r]); om = np.array([x["omega"] for x in r], float); ref = np.array([x["reference"] for x in r], float)
        out.append(dict(online=act.mean(), entered=ent.sum(), served=srv.sum(), unserved=(ent - srv).sum(), left=float(sum(x["left"] for x in r)),
                        omega=float(np.nanmean(om)), reference=float(np.nanmean(ref)), driver_hourly=float(pay.sum() / max(act.sum() / 60.0, 1e-9)),
                        profit=float(sum(x["profit"] for x in r)), price=float(np.mean([x["price_mean"] for x in r])), share=float(np.mean([x["share_mean"] for x in r]))))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cell", default="S1_M2"); ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    setting, market = a.cell.split("_")
    res = json.loads((T3.OUT / (a.cell + ".json")).read_text())
    pname, pfile, pm = T3.PRESETS[market]
    kw = T1.preset_kw(setting, pname, str(L.ROOT / "configs" / pfile), pm)[0]
    folder = str(L.SETTINGS[setting]["folder"])
    p1, b = res["evaluations"]["P1"], res["evaluations"]["b"]
    sb = T3.OUT / (a.cell + "_start_b.json")   # the (b) actually used as warm start (re-searched for S1_M0, S1_M1)
    if sb.exists():
        d = json.loads(sb.read_text()); b = dict(price=d["p_star"], share=d["s_star"])
    cases = {"const (p*,s*)": (np.atleast_1d(p1["price"]), np.atleast_1d(p1["share"]), 1), "(b) 4 periods": (np.array(b["price"]), np.array(b["share"]), 4)}
    out = {}
    with Pool(a.workers, initializer=SR._init, initargs=(folder, kw)) as pool:
        for name, (pr, sh, per) in cases.items():
            days = pool.map(one, [(pr, sh, per, s) for s in SR.EVAL_SEEDS])
            arr = {k: np.array([[d[i][k] for i in range(4)] for d in days]) for k in days[0][0]}
            out[name] = {k: dict(mean=v.mean(0).tolist(), ci=(1.96 * v.std(0, ddof=1) / np.sqrt(len(v))).tolist()) for k, v in arr.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / ("mechanism_%s.json" % a.cell)).write_text(json.dumps(dict(cell=a.cell, cases={k: dict(price=v[0].tolist(), share=v[1].tolist()) for k, v in cases.items()}, per_period=out), indent=1))
    lines = ["| metric | policy | P1 (0-6h) | P2 (6-12h) | P3 (12-18h) | P4 (18-24h) |", "|---|---|---|---|---|---|"]
    for k in ("online", "entered", "served", "unserved", "left", "omega", "reference", "driver_hourly", "profit", "price", "share"):
        for name in cases:
            m, c = out[name][k]["mean"], out[name][k]["ci"]
            lines.append("| %s | %s | %s |" % (k, name, " | ".join("%.3g ± %.2g" % (x, y) for x, y in zip(m, c))))
    (OUT / ("mechanism_%s.md" % a.cell)).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
