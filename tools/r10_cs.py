#!/usr/bin/env python
"""Add passenger surplus (evaluation.summarize consumer_surplus, served-weighted logit log-sum) to existing r10 cell json files by re-evaluating their saved
constant (p*, s*) and (b) solutions on the 20 CRN test days (same seeds -> same profit/orders as stored; check printed).  Writes <cell>_cs.json next to the cell.
  python tools/r10_cs.py DIR [--workers 14] [--only NAME ...]"""
import argparse, json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import signal_lib as L, static_reference as SR, r10_static as R  # noqa


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--workers", type=int, default=14); ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    for f in sorted(Path(a.dir).glob("*.json")):
        if "_start_" in f.name or f.name.endswith("_cs.json") or f.name == "cal.json":
            continue
        if a.only and not any(o in f.name for o in a.only):
            continue
        out = f.with_name(f.stem + "_cs.json")
        d = json.loads(f.read_text())
        if out.exists() or "config" not in d or "const" not in d:
            continue
        setting = d["cell"].split("_")[0]
        kw = d["config"]; folder = str(L.SETTINGS[setting]["folder"])
        with Pool(a.workers, initializer=SR._init, initargs=(folder, kw)) as pool:
            res = {}
            for k in ("const", "b"):
                x = d[k]; per = len(x["price"])
                r = R.describe(pool, x["price"], x["share"], per)
                res[k] = dict(consumer_surplus=r["days"]["consumer_surplus"], check_profit_diff=float(np.max(np.abs(np.array(r["days"]["profit"]) - np.array(x["days"]["profit"])))))
        out.write_text(json.dumps(res)); print(f.name, {k: (round(float(np.mean(v["consumer_surplus"]))), round(v["check_profit_diff"], 3)) for k, v in res.items()}, flush=True)


if __name__ == "__main__":
    main()
