#!/usr/bin/env python
"""Round 7 task 2/3: collect every T2 run (all variants, seeds), compare with the static references and draw the divergence diagnostics.
  python tools/t2_report.py [--figure]
Reads results/<scenario>/{results,tests}/..._t2<variant><s seed>_BR_..., the T1 references (t1_r6/S*.json) and writes
artifacts/v2_runs/t2/report.json, report.csv (+ diag_S1.png with --figure).
Variants (folder tag): '' plain (P0/P1/P1.5/P2 by share policy), K4 = P2 with 2x2 block groups, S = P2 stabilised (share lr x0.1, |s-s*|<=0.2),
N = P2 with share exploration noise x0.1, D = P2 + action statistics log.  Gap = (static - RL) / static on the 20 CRN test days (CI from both).
"""
import argparse
import csv
import json
import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent
OUT = WORK / "artifacts" / "v2_runs" / "t2"
SCEN = {"S0": "grid_small_dynamic_4_4", "S1": ".._scenarios_supply_binding"}
VARIANT_NAME = {"": None, "K4": "P2K", "S": "P2S", "N": "P2N", "D": "P2D"}
POLICY = {"shareP0": "P0", "shareP1": "P1", "shareP1p5": "P1.5", "shareP2": "P2"}


def ci(x):
    x = list(x)
    return 1.96 * st.stdev(x) / len(x) ** 0.5 if len(x) > 1 else float("nan")


def parse(name):
    m = re.search(r"_t2(K4|S|N|D)?(?:s(\d+))?_BR_", name)
    if not m:
        return None
    pol = next((v for k, v in POLICY.items() if "_" + k + "_" in name), None)
    variant = m.group(1) or ""
    return (VARIANT_NAME[variant] or pol), int(m.group(2) or 5), ("warm" if "_res_" in name else "cold")


def refs(setting):
    t = json.loads((WORK / "artifacts" / "v2_runs" / "t1_r6" / "{}.json".format(setting)).read_text())
    e = t["evaluations"]
    return {"P0": e[1], "P1": e[0], "P1.5": e[0], "P2": e[3]}


def collect(setting):
    base = ROOT / "results" / SCEN[setting]
    ref = refs(setting)
    rows = []
    for d in sorted((base / "results").glob("*_t2*_BR_*")):
        if d.name.endswith("OLDnoZeroInit") or "OLD" in d.name:
            continue
        info = parse(d.name)
        if info is None:
            continue
        policy, seed, start = info
        for sub in d.glob("*/"):
            v = sub / "validation_log.json"
            logs = sorted(sub.glob("train_log_*.csv"), key=lambda p: int(p.stem.split("_")[-1]))
            if not logs:
                continue
            n_done = int(logs[-1].stem.split("_")[-1])
            row = dict(setting=setting, policy=policy, seed=seed, start=start, epochs_done=n_done, name=d.name)
            if v.exists():
                hist = json.loads(v.read_text())["history"]
                best = max(hist, key=lambda r: r["validation_profit"])
                row.update(val_best_epoch=best["epoch"], val_best=best["validation_profit"], val_last=hist[-1]["validation_profit"], val_first=hist[0]["validation_profit"])
            for f in sorted((base / "tests" / d.name / sub.name).glob("crn_test_epoch*.json")):
                c = json.loads(f.read_text())
                key = "last" if c["epoch"] == n_done or c["epoch"] == 100 else "sel"
                row["test_%s_epoch" % key] = c["epoch"]
                row["test_%s_profit" % key] = st.mean(c["profits"])
                row["test_%s_ci" % key] = ci(c["profits"])
                row["test_%s_orders" % key] = st.mean(c.get("orders", [float("nan")]))
                row["test_%s_price" % key] = st.mean(c.get("mean_price", [float("nan")]))
                row["test_%s_share" % key] = st.mean(c.get("mean_share", [float("nan")]))
                for k, r in (("static", ref[policy.replace("P2K", "P2").replace("P2S", "P2").replace("P2N", "P2").replace("P2D", "P2")]),):
                    row["static_profit"], row["static_ci"] = r["profit"], r["profit_ci"]
                    row["static_label"] = r["label"]
                    row["gap_%s" % key] = (r["profit"] - row["test_%s_profit" % key]) / r["profit"]
                    row["gap_%s_ci" % key] = ((r["profit_ci"] ** 2 + row["test_%s_ci" % key] ** 2) ** 0.5) / r["profit"]
                if policy in ("P1.5", "P2", "P2K", "P2S", "P2N", "P2D"):
                    r1 = ref["P1"]
                    row["gap_vs_P1static_%s" % key] = (r1["profit"] - row["test_%s_profit" % key]) / r1["profit"]
            rows.append(row)
    return rows


def figure(setting="S1"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    base = ROOT / "results" / SCEN[setting] / "results"
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    for d in sorted(base.glob("*_t2*_BR_*")):
        info = parse(d.name)
        if info is None or "OLD" in d.name or info[1] != 5 or info[2] != "warm":
            continue
        for sub in d.glob("*/"):
            logs = sorted(sub.glob("train_log_*.csv"), key=lambda p: int(p.stem.split("_")[-1]))
            if not logs:
                continue
            df = pd.read_csv(logs[-1])
            diag = sorted(sub.glob("training_diagnostics_*.json"), key=lambda p: int(p.stem.split("_")[-1]))
            dg = pd.DataFrame(json.loads(diag[-1].read_text())) if diag else None
            lab = info[0]
            ax[0, 0].plot(df["epoch"] + 1, df["reward"], label=lab)
            if "share_mean" in df:
                ax[0, 1].plot(df["epoch"] + 1, df["share_mean"], label=lab)
                ax[0, 2].plot(df["epoch"] + 1, df["share_max"] - df["share_min"], label=lab)
            if dg is not None:
                ax[1, 0].semilogy(dg["epoch"] + 1, dg["value_loss"], label=lab)
                ax[1, 1].semilogy(dg["epoch"] + 1, dg["critic_gradient_norm"], label=lab)
            v = sub / "validation_log.json"
            if v.exists():
                h = json.loads(v.read_text())["history"]
                ax[1, 2].plot([r["epoch"] for r in h], [r["validation_profit"] for r in h], marker="o", label=lab)
    ref = refs(setting)
    for k, c in (("P1", "k"), ("P2", "gray")):
        ax[1, 2].axhline(ref[k]["profit"], color=c, ls="--", lw=0.8)
    for a, t in zip(ax.ravel(), ["training reward (noisy policy)", "mean executed share", "executed share range (max - min over epoch)", "critic loss", "critic grad norm", "validation profit (dashed: static (p*,s*) / 4-period; test-day values)"]):
        a.set_title(t, fontsize=9); a.set_xlabel("epoch")
    ax[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "diag_{}.png".format(setting), dpi=110)


def zone_stats():
    """P2D: per-epoch executed price / share by zone from action_stats.jsonl -> deviation from the warm-start centre."""
    base = ROOT / "results" / SCEN["S1"] / "results"
    t1 = json.loads((WORK / "artifacts" / "v2_runs" / "t1_r6" / "S1.json").read_text())
    out = []
    for f in base.glob("*t2D_BR*/*/action_stats.jsonl"):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            sh, pr = r["share_by_zone"], r["price_by_zone"]
            out.append(dict(epoch=r["epoch"], share_mean=st.mean(sh), share_zone_sd=st.pstdev(sh), share_dev_from_s_star=st.mean(abs(x - t1["s_star"]) for x in sh),
                            share_time_sd=st.mean(r["share_time_std_by_zone"]), share_cross_zone_sd_inst=r["share_cross_zone_std"],
                            price_mean=st.mean(pr), price_dev_from_p_star=st.mean(abs(x - t1["p_star"]) for x in pr), price_zone_sd=st.pstdev(pr)))
    return sorted(out, key=lambda r: r["epoch"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure", action="store_true")
    a = ap.parse_args()
    rows = collect("S1") + collect("S0")
    (OUT / "report.json").write_text(json.dumps(rows, indent=1))
    keys = sorted({k for r in rows for k in r})
    with open(OUT / "report.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    zs = zone_stats()
    if zs:
        (OUT / "zone_stats_P2D.json").write_text(json.dumps(zs, indent=1))
    for r in rows:
        print("{setting} {policy:5s} {start} s{seed} ep{epochs_done:3d} | val best {vb} last {vl} | test sel {ts} last {tl} | static {sp:.0f} gap sel {gs} last {gl}".format(
            setting=r["setting"], policy=r["policy"], start=r["start"], seed=r["seed"], epochs_done=r["epochs_done"],
            vb="%.0f@%s" % (r["val_best"], r["val_best_epoch"]) if "val_best" in r else "-", vl="%.0f" % r["val_last"] if "val_last" in r else "-",
            ts="%.0f" % r["test_sel_profit"] if "test_sel_profit" in r else "-", tl="%.0f" % r["test_last_profit"] if "test_last_profit" in r else "-",
            sp=r.get("static_profit", float("nan")), gs="%+.1f%%±%.1f" % (100 * r["gap_sel"], 100 * r["gap_sel_ci"]) if "gap_sel" in r else "-",
            gl="%+.1f%%±%.1f" % (100 * r["gap_last"], 100 * r["gap_last_ci"]) if "gap_last" in r else "-"))
    if a.figure:
        figure("S1")


if __name__ == "__main__":
    main()
