#!/usr/bin/env python
"""Round 7: judge the w = 0.25 T2 queue (runs t2w25_*; exit code 0 in the registry).
  python tools/t2_w25_report.py [--crn]      --crn first scores every finished run's validation-selected checkpoint on the 20 CRN test days
                                              (tools/t2_crn.py --w 0.25) unless crn_test_epoch*.json already exists.
Per run: validation best / last, test-day profit, gap to the static reference (P0 -> best price at s=.75, P1/P1.5 -> (p*,s*), P2* -> (p*,s*) and the
4-period optimum), 5 % criterion, collapse days (training epochs: act_veh < 25 % of the run's median; test days: mean_active < 25 % of the run's median).
Writes artifacts/v2_runs/t2/w25_report.{json,csv}."""
import argparse, csv, json, statistics as st, subprocess, sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t2_run as R  # noqa: E402

OUT = R.WORK / "artifacts" / "v2_runs" / "t2"
REF = {"S1": R.WORK / R.W025["t1"] / "S1.json", "S0": R.WORK / "artifacts" / "v2_runs" / "t1_r6" / "S0.json"}


def ci(x):
    return 1.96 * st.stdev(x) / len(x) ** 0.5 if len(x) > 1 else float("nan")


def finished(prefix="t2w25_"):
    last = {}
    for l in open(OUT / "registry.jsonl"):
        try:
            r = json.loads(l)
        except ValueError:
            continue
        last[r["name"]] = r
    return {n: r for n, r in last.items() if n.startswith(prefix) and r["exit_code"] == 0 and r["seconds"] > 600}


def folders(args):
    out = subprocess.run([sys.executable, str(R.ROOT / "main.py")] + args + ["--dry_run"], cwd=str(R.ROOT), capture_output=True, text=True).stdout
    p = json.loads(out[out.index("{"):])["paths"]
    return Path(p["models"]), Path(p["results"])


def collapse(vals, frac=0.25):
    m = st.median(vals)
    return [i for i, v in enumerate(vals) if v < frac * m]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crn", action="store_true")
    a = ap.parse_args()
    rows = []
    for name, r in sorted(finished().items()):
        _, setting, policy, start, seed = name.split("_")
        seed = int(seed[4:])
        ns = SimpleNamespace(setting=setting, policy=policy, start=start, seed=seed, epochs=100, passenger_model="M2", w=0.25)
        _, args = R.build(ns)
        models, results = folders(args)
        tests = Path(str(results).replace("/results/", "/tests/"))
        if a.crn and not list(tests.glob("crn_test_epoch*.json")):
            subprocess.run([sys.executable, str(Path(__file__).parent / "t2_crn.py"), "--setting", setting, "--policy", policy, "--start", start,
                            "--seed", str(seed), "--w", "0.25"], cwd=str(R.ROOT))
        t1 = json.loads(REF[setting].read_text())["evaluations"]
        ref = {"P0": t1[1], "P1": t1[0], "P1S": t1[0], "P1.5S": t1[0]}.get(policy, t1[3])
        row = dict(name=name, setting=setting, policy=policy, seed=seed, static_label=ref["label"], static_profit=ref["profit"], static_ci=ref["profit_ci"])
        v = json.loads((results / "validation_log.json").read_text()) if (results / "validation_log.json").exists() else None
        if v:
            h = v["history"]
            row.update(val_best_epoch=v["best_epoch"], val_best=max(x["validation_profit"] for x in h), val_last=h[-1]["validation_profit"])
        logs = sorted(results.glob("train_log_*.csv"), key=lambda p: int(p.stem.split("_")[-1]))
        if logs:
            import pandas as pd
            df = pd.read_csv(logs[-1])
            row["train_collapse_epochs"] = [int(e) + 1 for e in df["epoch"][collapse(list(df["act_veh"]))]]
        for f in tests.glob("crn_test_epoch*.json"):
            c = json.loads(f.read_text())
            pr = c["profits"]
            m, e = st.mean(pr), ci(pr)
            ma = c["mean_active"]
            row.update(test_epoch=c["epoch"], test_profit=m, test_ci=e, test_collapse_days=[c["seeds"][i] for i in collapse(ma)], test_median_active=st.median(ma),
                       gap=(ref["profit"] - m) / ref["profit"], gap_ci=((ref["profit_ci"] ** 2 + e ** 2) ** 0.5) / ref["profit"],
                       test_share=st.mean(c.get("mean_share", [float("nan")])), test_price=st.mean(c.get("mean_price", [float("nan")])))
            row["within_5pct"] = row["gap"] <= 0.05
        rows.append(row)
    (OUT / "w25_report.json").write_text(json.dumps(rows, indent=1))
    keys = sorted({k for r in rows for k in r})
    with open(OUT / "w25_report.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print("{setting} {policy:6s} s{seed} | val best {vb} last {vl} | test {tp} | gap {g} | collapse train {tc} test {tcd}".format(
            setting=r["setting"], policy=r["policy"], seed=r["seed"], vb="%.0f@%s" % (r["val_best"], r["val_best_epoch"]) if "val_best" in r else "-",
            vl="%.0f" % r["val_last"] if "val_last" in r else "-", tp="%.0f" % r["test_profit"] if "test_profit" in r else "-",
            g="%+.1f%%±%.1f" % (100 * r["gap"], 100 * r["gap_ci"]) if "gap" in r else "-", tc=r.get("train_collapse_epochs", "-"), tcd=r.get("test_collapse_days", "-")))


if __name__ == "__main__":
    main()
