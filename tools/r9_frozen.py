#!/usr/bin/env python
"""Round 9 task 5: re-score the frozen T3 policies (no training) under before_dispatch, with the OLD and the NEW kappa_mean.
  python tools/r9_frozen.py run --cells S1_M2 S0_M2 --workers 6      # main.py --crn_test --eval_timing ... (writes crn_test_epoch<N>_<tag>.json next to the original file; originals untouched)
  python tools/r9_frozen.py report                                    # tables -> artifacts/v2_runs/r9_gate/frozen_*.csv
Tags: bdold = before_dispatch with the old kappa_mean of the run's preset; bdnew = before_dispatch with the re-calibrated kappa_mean (r9_gate/kappa_bd.json).
Seed selection per class = best validation profit of the original (legacy) run, as in the earlier rounds."""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t2_run as R  # noqa: E402
import t2_w25_report as W  # noqa: E402
import r9_gate as G  # noqa: E402

POL = {"P0": "P0", "P1": "P1S3", "P1.5": "P1.5S", "P2": "P2S", "P2-K": "P2KS"}
OUT = G.OUT


def build(cell, pol, seed):
    setting, market = cell.split("_")
    return R.build(SimpleNamespace(setting=setting, policy=pol, start="warm", seed=seed, epochs=100, passenger_model="M2", w=0.25, t3=True, market=market))


def folders(cell, pol, seed):
    _, args = build(cell, pol, seed)
    _, results = W.folders(args)
    return args, Path(results), Path(str(results).replace("/results/", "/tests/"))


def best_epoch(results):
    return int(json.loads((results / "validation_log.json").read_text())["best_epoch"])


def kappas(cell):
    st = cell.split("_")[0]
    return {"bdold": G.kw_for(st, "legacy")["driver_kappa_mean"], "bdnew": json.loads(G.CAL.read_text())[st]["kmean_new"]}


def one(a):
    cell, pol, seed, tag = a
    args, results, tests = folders(cell, pol, seed)
    ep = best_epoch(results)
    if (tests / "crn_test_epoch{}_{}.json".format(ep, tag)).exists():
        return a, 0
    args = ["test" if x == "train" else x for x in args]
    cmd = [sys.executable, str(R.ROOT / "main.py")] + args + ["--crn_test", "--eval_epoch", str(ep), "--eval_checkpoint", "best",
                                                              "--eval_timing", "before_dispatch", "--eval_kappa_mean", str(kappas(cell)[tag]), "--eval_tag", tag]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", TMPDIR=str(R.WORK / "tmp"))
    rc = subprocess.run(cmd, cwd=str(R.ROOT), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if rc.returncode:
        print("FAILED", a, rc.stderr.decode()[-400:], flush=True)
    return a, rc.returncode


def run(a):
    jobs = [(c, p, s, t) for c in a.cells for p in POL.values() for s in range(1, 6) for t in ("bdold", "bdnew")]
    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(one, jobs))
    print("failed:", [r[0] for r in res if r[1]])


def report(a):
    rows = []
    for cell in a.cells:
        for label, pol in POL.items():
            for seed in range(1, 6):
                try:
                    args, results, tests = folders(cell, pol, seed)
                    ep = best_epoch(results)
                    val = max(json.loads((results / "validation_log.json").read_text())["history"], key=lambda r: r["validation_profit"])["validation_profit"]
                except (FileNotFoundError, KeyError):
                    continue
                for tag, fn in (("legacy", "crn_test_epoch{}.json".format(ep)), ("bdold", "crn_test_epoch{}_bdold.json".format(ep)), ("bdnew", "crn_test_epoch{}_bdnew.json".format(ep))):
                    f = tests / fn
                    if not f.exists():
                        continue
                    d = json.loads(f.read_text())
                    for i, sd in enumerate(d["seeds"]):
                        rows.append(dict(cell=cell, cls=label, train_seed=seed, config=tag, eval_seed=sd, profit=d["profits"][i], mean_active=d["mean_active"][i],
                                         orders=d["orders"][i], driver_hourly=d["driver_hourly"][i], val_profit=val))
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "frozen_days.csv", index=False)
    seed_tab = df.groupby(["cell", "cls", "config", "train_seed"]).agg(profit=("profit", "mean"), active=("mean_active", "mean"), val=("val_profit", "first")).reset_index()
    seed_tab.to_csv(OUT / "frozen_seeds.csv", index=False)
    out = []
    for (cell, cls, cfg), g in seed_tab.groupby(["cell", "cls", "config"]):
        best = g.loc[g.val.idxmax()]
        days = df[(df.cell == cell) & (df.cls == cls) & (df.config == cfg)]
        med = days.mean_active.median()
        out.append(dict(cell=cell, cls=cls, config=cfg, n_seeds=len(g), profit_mean=g.profit.mean(), profit_best_val_seed=best.profit, best_seed=int(best.train_seed),
                        active_mean=g.active.mean(), active_best_val_seed=best.active, collapse_days=int((days.mean_active < 0.25 * med).sum()), days=len(days)))
    tab = pd.DataFrame(out)
    tab.to_csv(OUT / "frozen_classes.csv", index=False)
    pd.set_option("display.width", 250)
    print(tab.round(1).to_string())
    inc = []
    order = ["P0", "P1", "P1.5", "P2", "P2-K"]
    for (cell, cfg), g in tab.groupby(["cell", "config"]):
        p = g.set_index("cls")
        for hi, lo in (("P1", "P0"), ("P1.5", "P1"), ("P2", "P1.5"), ("P2", "P0"), ("P2-K", "P2")):
            if hi in p.index and lo in p.index:
                inc.append(dict(cell=cell, config=cfg, step="%s-%s" % (hi, lo), mean_all=p.profit_mean[hi] - p.profit_mean[lo], best_val=p.profit_best_val_seed[hi] - p.profit_best_val_seed[lo],
                                pct_of_P0=100 * (p.profit_mean[hi] - p.profit_mean[lo]) / p.profit_mean["P0"]))
    inc = pd.DataFrame(inc)
    inc.to_csv(OUT / "frozen_increments.csv", index=False)
    print(inc.round(2).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"]); ap.add_argument("--cells", nargs="+", default=["S1_M2", "S0_M2"]); ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    {"run": run, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
