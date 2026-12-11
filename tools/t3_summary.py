#!/usr/bin/env python
"""Round 8 T3 summary tables and policy increments (spec section 15).
  python tools/t3_summary.py [--cells S1_M2 ...] [--boot 10000]
For every cell (scenario x market) with finished runs: per policy and seed the 20-test-day profit (CRN, validation-selected checkpoint),
fall-back, gap to the own static reference, collapse days; then the increments P1-P0, P1.5-P1, P2-P1.5, P2-P0 (and P2K-P2 on M2).
Increment statistics: per seed the mean of the day-paired differences (20 CRN days), then a stratified bootstrap (resample seeds with replacement,
then the 20 days within every drawn seed with replacement; `--boot` replicates) -> 95 % percentile CI; the t-interval over the seed means (t_{.975,n-1}) is the check.
Absolute values and % of P0 are reported (% = increment / mean P0 profit of the same replicate).  Writes artifacts/v2_runs/t3/summary_<cell>.{md,json} and summary_all.md."""
import argparse, json, statistics as st, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import t3_report as R  # noqa
import t2_w25_report as W  # noqa

OUT = R.R.WORK / "artifacts" / "v2_runs" / "t3"
POL = {"P0": "P0", "P1": "P1S3", "P1.5": "P1.5S", "P2": "P2S", "P2-K": "P2KS"}
PAIRS = [("P1", "P0"), ("P1.5", "P1"), ("P2", "P1.5"), ("P2", "P0"), ("P2-K", "P2")]
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447}


def day_profits(cell, pol, seed):
    from types import SimpleNamespace
    setting, market = cell.split("_")
    _, args = R.R.build(SimpleNamespace(setting=setting, policy=pol, start="warm", seed=seed, epochs=100, passenger_model="M2", w=0.25, t3=True, market=market))
    _, results = W.folders(args)
    tests = Path(str(results).replace("/results/", "/tests/"))
    fs = list(tests.glob("crn_test_epoch*.json"))
    return np.array(json.loads(fs[0].read_text())["profits"]) if fs else None


def strat_boot(data, rng, B):
    """data: dict seed -> (n_days,) array (already a paired difference or a level).  Returns the B bootstrap means."""
    seeds = list(data)
    out = np.empty(B)
    for b in range(B):
        pick = rng.integers(0, len(seeds), len(seeds))
        out[b] = np.mean([data[seeds[i]][rng.integers(0, len(data[seeds[i]]), len(data[seeds[i]]))].mean() for i in pick])
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cells", nargs="*"); ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()
    rng = np.random.default_rng(20261211)
    rows = R.judge()
    by = {}
    for r in rows:
        by.setdefault(r["cell"], []).append(r)
    cells = a.cells or sorted(by)
    allmd = []
    for cell in cells:
        runs = by.get(cell, [])
        lv = {}
        for label, pol in POL.items():
            for sd in range(1, 6):
                d = day_profits(cell, pol, sd) if any(r["policy"] == pol and r["seed"] == sd for r in runs) else None
                if d is not None:
                    lv.setdefault(label, {})[sd] = d
        md = ["### %s" % cell, "", "| policy | seeds | test-day profit (95 % CI) | % of P0 | gap to own static ref (mean/max) | fall-back (mean/max; seeds > 10 %) | collapse days |", "|---|---|---|---|---|---|---|"]
        js = dict(cell=cell, levels={}, increments={})
        p0 = lv.get("P0")
        for label, pol in POL.items():
            if label not in lv:
                continue
            ds = lv[label]; rr = [r for r in runs if r["policy"] == pol]
            bt = strat_boot(ds, rng, a.boot); m = float(np.mean([v.mean() for v in ds.values()])); lo, hi = np.percentile(bt, [2.5, 97.5])
            pct = "-"
            if p0 and label != "P0":
                common = [s for s in ds if s in p0]
                if common:
                    base = np.mean([p0[s].mean() for s in common]); pct = "%+.1f%%" % (100 * (np.mean([ds[s].mean() for s in common]) / base - 1))
            gaps = [r["gap"] for r in rr if "gap" in r]; fbs = [r["fallback"] for r in rr if "fallback" in r]
            md.append("| %s | %d | %.0f (%.0f, %.0f) | %s | %+.1f%% / %+.1f%% | %.1f%% / %.1f%%; %d | %s |" % (label, len(ds), m, lo, hi, pct, 100 * np.mean(gaps), 100 * max(gaps), 100 * np.mean(fbs), 100 * max(fbs),
                       sum(f > 0.10 for f in fbs), sum(len(r.get("collapse_days", [])) for r in rr)))
            js["levels"][label] = dict(mean=m, ci=[float(lo), float(hi)], seeds=sorted(ds), per_seed={str(s): float(v.mean()) for s, v in ds.items()},
                                        fallback={str(r["seed"]): r.get("fallback") for r in rr}, gap={str(r["seed"]): r.get("gap") for r in rr})
        md += ["", "| increment | seeds | absolute (boot 95 % CI) | t-interval over seeds (check) | % of P0 (boot 95 % CI) |", "|---|---|---|---|---|"]
        for hi_, lo_ in PAIRS:
            if hi_ not in lv or lo_ not in lv:
                continue
            common = sorted(set(lv[hi_]) & set(lv[lo_]))
            if not common:
                continue
            diff = {s: lv[hi_][s] - lv[lo_][s] for s in common}; base = {s: lv[lo_][s] for s in common}
            seed_means = np.array([diff[s].mean() for s in common]); mean = float(seed_means.mean())
            bt = strat_boot(diff, rng, a.boot); lo, hi = np.percentile(bt, [2.5, 97.5])
            # % of P0: bootstrap ratio increment / P0 mean (P0 is the reference for the % column; for P1.5-P1 etc. still divided by P0, as asked)
            p0b = {s: lv["P0"][s] for s in common if "P0" in lv and s in lv["P0"]} if "P0" in lv else None
            pc = "-"
            if p0b and len(p0b) == len(common):
                seeds = list(common); rat = np.empty(a.boot)
                for b in range(a.boot):
                    pick = rng.integers(0, len(seeds), len(seeds)); num = []; den = []
                    for i in pick:
                        sdx = seeds[i]; idx = rng.integers(0, len(diff[sdx]), len(diff[sdx])); num.append(diff[sdx][idx].mean()); den.append(p0b[sdx][idx].mean())
                    rat[b] = np.mean(num) / np.mean(den)
                pl, ph = np.percentile(rat, [2.5, 97.5]); pc = "%+.1f%% (%+.1f, %+.1f)" % (100 * mean / np.mean([p0b[s].mean() for s in common]), 100 * pl, 100 * ph)
            if len(common) > 1:
                half = T975.get(len(common) - 1, 1.96) * seed_means.std(ddof=1) / np.sqrt(len(common)); tci = "(%.0f, %.0f)" % (mean - half, mean + half)
            else:
                tci = "n/a (1 seed)"
            name = "%s − %s" % (hi_, lo_)
            md.append("| %s | %d | %+.0f (%+.0f, %+.0f) | %s | %s |" % (name, len(common), mean, lo, hi, tci, pc))
            js["increments"][name] = dict(n_seeds=len(common), mean=mean, boot_ci=[float(lo), float(hi)], t_ci=tci)
        (OUT / ("summary_%s.json" % cell)).write_text(json.dumps(js, indent=1)); (OUT / ("summary_%s.md" % cell)).write_text("\n".join(md) + "\n")
        allmd += md + [""]
    (OUT / "summary_all.md").write_text("\n".join(allmd))
    print("\n".join(allmd))


if __name__ == "__main__":
    main()
