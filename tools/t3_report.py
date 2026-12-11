#!/usr/bin/env python
"""Round 8: judge T3 / trial runs (registry names t3_*; exit code 0).  python tools/t3_report.py [--cells S1_M0 ...] [--md out.md]
Per run: test-day profit (20 CRN days, validation-selected checkpoint), gap to the own-class static reference
(P0 -> the better of constant price / 4-period price at s=.75; P1* -> constant (p*,s*); P1.5*/P2* -> 4-period (b)), gap to (p*,s*),
validation fall-back (last-best)/best, collapse days (daily mean online < 25 % of the run median), pass = gap<=5 % and no collapse day and fall-back<=5 %."""
import argparse, json, statistics as st, sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parent))
import t2_run as R  # noqa
import t2_w25_report as W  # noqa

STATIC = R.WORK / "artifacts" / "v2_runs" / "t3_static"
ci = W.ci


def ref_of(cell, policy):
    ev = json.loads((STATIC / (cell + ".json")).read_text())["evaluations"]
    if policy == "P0":
        r = max(ev["P0_const"], ev["P0_price4"], key=lambda x: x["profit"])
    elif policy.startswith("P1S") or policy == "P1":
        r = ev["P1"]
    else:
        r = ev["b"]
    return r, ev["P1"]


def judge(prefix="t3_"):
    rows = []
    for name, r in sorted(W.finished(prefix).items()):
        _, setting, market, policy, seed = name.split("_")
        cell = setting + "_" + market
        ns = SimpleNamespace(setting=setting, policy=policy, start="warm", seed=int(seed[4:]), epochs=100, passenger_model="M2", w=0.25, t3=True, market=market)
        _, args = R.build(ns)
        models, results = W.folders(args)
        tests = Path(str(results).replace("/results/", "/tests/"))
        ref, p1 = ref_of(cell, policy)
        row = dict(name=name, cell=cell, policy=policy, seed=int(seed[4:]), ref=ref["label"], ref_profit=ref["profit"], ref_ci=ref["profit_ci"])
        vp = results / "validation_log.json"
        if vp.exists():
            v = json.loads(vp.read_text()); h = v["history"]
            best = max(x["validation_profit"] for x in h)
            row.update(val_best_epoch=v["best_epoch"], val_best=best, val_last=h[-1]["validation_profit"], fallback=(best - h[-1]["validation_profit"]) / best)
        for f in tests.glob("crn_test_epoch*.json"):
            c = json.loads(f.read_text()); pr = c["profits"]; m, e = st.mean(pr), ci(pr)
            row.update(test_epoch=c["epoch"], test_profit=m, test_ci=e, gap=(ref["profit"] - m) / ref["profit"], gap_p1=(p1["profit"] - m) / p1["profit"],
                       collapse_days=[c["seeds"][i] for i in W.collapse(c["mean_active"])], test_share=st.mean(c.get("mean_share", [float("nan")])),
                       test_price=st.mean(c.get("mean_price", [float("nan")])))
        row["pass"] = bool("gap" in row and row["gap"] <= 0.05 and not row["collapse_days"] and row.get("fallback", 1) <= 0.05)
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(R.WORK / "artifacts" / "v2_runs" / "t3" / "trial_report.json"))
    a = ap.parse_args()
    rows = judge()
    Path(a.out).write_text(json.dumps(rows, indent=1))
    for r in rows:
        print("{cell} {policy:5s} s{seed} | ref {rp:.0f} | test {tp} | gap {g} | gap(p*,s*) {g1} | fallback {fb} | share {sh} price {pr} | collapse {cd} | {ok}".format(
            cell=r["cell"], policy=r["policy"], seed=r["seed"], rp=r["ref_profit"], tp="%.0f±%.0f" % (r["test_profit"], r["test_ci"]) if "test_profit" in r else "-",
            g="%+.1f%%" % (100 * r["gap"]) if "gap" in r else "-", g1="%+.1f%%" % (100 * r["gap_p1"]) if "gap_p1" in r else "-",
            fb="%.1f%%" % (100 * r["fallback"]) if "fallback" in r else "-", sh="%.2f" % r["test_share"] if "test_share" in r else "-",
            pr="%.2f" % r["test_price"] if "test_price" in r else "-", cd=r.get("collapse_days", "-"), ok="PASS" if r["pass"] else "FAIL"))


if __name__ == "__main__":
    main()
