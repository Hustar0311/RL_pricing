#!/usr/bin/env python
"""Round 8: check of the (b) 4-period static references.
  python tools/t3_recheck.py --cells S1_M0 S1_M1 [--research] [--workers 8]
--research: search (b) again from (p*, s*) with another search seed (1), same strength as before (8 generations x population 14, 2 coordinate passes,
            search days 101/102 = 145 evaluations x 2 days); the new (b) replaces the old one only if its SEARCH-day profit is higher (never selected on test days).
Always: per-day (20 CRN test days) profits of (p*, s*) and (b) -> paired gain of (b) over (p*, s*) with 95 % CI, and the boundary flags
(price >= 2.95 or <= 0.35, share <= 0.06 or >= 1.19).  Writes artifacts/v2_runs/t3_static/recheck_<cell>.json and, if (b) changed, <cell>_start_b.json (old one kept as _start_b_old.json)."""
import argparse, json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import signal_lib as L  # noqa
import static_reference as SR  # noqa
import t1_static as T1  # noqa
import t2b_static as B  # noqa
import t3_static as T3  # noqa

OUT = T3.OUT


def paired(a, b):
    d = np.array(b) - np.array(a)
    return float(d.mean()), float(1.96 * d.std(ddof=1) / len(d) ** 0.5)


def flags(price, share):
    pr, sh = np.atleast_1d(price), np.atleast_1d(share)
    return dict(price_at_upper=[int(i) + 1 for i in np.where(pr >= 2.95)[0]], price_at_lower=[int(i) + 1 for i in np.where(pr <= 0.35)[0]],
                share_at_lower=[int(i) + 1 for i in np.where(sh <= 0.06)[0]], share_at_upper=[int(i) + 1 for i in np.where(sh >= 1.19)[0]])


def days(price, share, periods):
    return [m["profit"] for m in SR.evaluate(np.atleast_1d(price), np.atleast_1d(share), SR.EVAL_SEEDS, periods)[1]]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cells", nargs="+", required=True); ap.add_argument("--research", action="store_true")
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--search_seed", type=int, default=1)
    a = ap.parse_args()
    for cell in a.cells:
        setting, market = cell.split("_")
        res = json.loads((OUT / (cell + ".json")).read_text())
        pname, pfile, pm = T3.PRESETS[market]
        kw = T1.preset_kw(setting, pname, str(L.ROOT / "configs" / pfile), pm)[0]
        folder = str(L.SETTINGS[setting]["folder"]); SR._init(folder, kw)
        p1 = res["evaluations"]["P1"]; b = res["evaluations"]["b"]
        out = dict(cell=cell, old_b=dict(price=b["price"], share=b["share"]), p1=dict(price=p1["price"], share=p1["share"]), search_budget="8 generations x 14 + 2 coordinate passes = %d evaluations x 2 search days" % (1 + 8 * 14 + 2 * 8 * 2))
        with Pool(a.workers, initializer=SR._init, initargs=(folder, kw)) as pool:
            if a.research:
                xb, vb = B.search(pool, 4, p1["price"], p1["share"], seed=a.search_seed)
                old_val = SR.evaluate(np.array(b["price"]), np.array(b["share"]), SR.SEARCH_SEEDS, 4)[0]
                out["new_b"] = dict(price=xb[:4].tolist(), share=xb[4:].tolist(), search_profit=float(vb), old_search_profit=float(old_val), search_seed=a.search_seed)
                if vb > old_val:
                    (OUT / (cell + "_start_b_old.json")).write_text((OUT / (cell + "_start_b.json")).read_text())
                    (OUT / (cell + "_start_b.json")).write_text(json.dumps(dict(periods=4, p_star=xb[:4].tolist(), s_star=xb[4:].tolist())))
                    out["replaced"] = True; b = dict(price=xb[:4].tolist(), share=xb[4:].tolist())
                else:
                    out["replaced"] = False
        d1 = days(p1["price"], p1["share"], 1); db = days(b["price"], b["share"], 4)
        out["p1_days_mean"] = float(np.mean(d1)); out["b_days_mean"] = float(np.mean(db))
        gain, g_ci = paired(d1, db)
        out.update(gain=gain, gain_ci=g_ci, gain_rel=gain / float(np.mean(d1)), gain_rel_ci=g_ci / float(np.mean(d1)), flags_b=flags(b["price"], b["share"]), flags_p1=flags(p1["price"], p1["share"]))
        (OUT / ("recheck_" + cell + ".json")).write_text(json.dumps(out, indent=1))
        print(cell, "gain b over (p*,s*) %.1f%% ± %.1f%%" % (100 * out["gain_rel"], 100 * out["gain_rel_ci"]), out.get("replaced"), out.get("new_b", {}).get("search_profit"), out.get("new_b", {}).get("old_search_profit"), flags(b["price"], b["share"]), flush=True)


if __name__ == "__main__":
    main()
