#!/usr/bin/env python
"""Round 10 S1xM2 retrain summary (before_dispatch, target-B kappa).  python tools/r10_summary.py
Per class (P0, P1S3, P1.5S, P2S, P2KS) x 5 seeds: 20 CRN test-day profit; class mean and CI, increments, gap to the class's own best static policy
(P0: better of const-price / 4-period price at s=.75 [P0_choice]; P1S3: constant (p*,s*); P1.5S, P2S, P2KS: 4-period (b)); also gap to (b) for every class.
Writes artifacts/v2_runs/r10/s1m2_summary.{json,md}."""
import json, sys
from pathlib import Path
import numpy as np
W = Path(__file__).resolve().parents[2]
TESTS = W / "RL_pricing_modified/results/.._scenarios_supply_binding/tests"
OUT = W / "artifacts/v2_runs/r10"
TAG = {"P0": "t10W25", "P1S3": "t10S13W25", "P1.5S": "t10S15W25", "P2S": "t10SW25", "P2KS": "t10K4SW25"}
REF = {"P0": "P0", "P1S3": "const", "P1.5S": "b", "P2S": "b", "P2KS": "b"}
PAIRS = [("P1S3", "P0"), ("P1.5S", "P1S3"), ("P2S", "P1.5S"), ("P2KS", "P2S"), ("P2S", "P0"), ("P2KS", "P0")]
KEYS = ["profit", "orders", "driver_hourly", "mean_active", "mean_price", "mean_share"]
st = json.loads((OUT / "static_B/S1_M2.json").read_text())


def load(pol, seed):
    pre = "TD3_CNN_perm_auto_Gaussian_0_0_%s%s_BR_" % (TAG[pol], "" if seed == 5 else "s%d" % seed)
    fs = [f for d in TESTS.iterdir() if d.name.startswith(pre) for f in d.glob("*/crn_test_epoch*.json")]
    assert len(fs) == 1, (pol, seed, fs)
    return json.loads(fs[0].read_text())


def sdays(name):
    return st[name]["days"]


ref_p0 = st["P0_choice"]; ref_p0 = "P0_price4" if ref_p0 == "price4" else "P0_const"
refs = {"P0": sdays(ref_p0), "const": sdays("const"), "b": sdays("b")}
D = {p: {s: load(p, s) for s in range(1, 6)} for p in TAG}
rng = np.random.default_rng(20261214)


def boot(per_seed, B=10000):  # per_seed: list of (20,) arrays -> stratified bootstrap of the mean
    out = np.empty(B); n = len(per_seed)
    for b in range(B):
        pick = rng.integers(0, n, n); out[b] = np.mean([per_seed[i][rng.integers(0, len(per_seed[i]), len(per_seed[i]))].mean() for i in pick])
    return np.percentile(out, [2.5, 97.5])


js = dict(static={k: dict(mean=float(np.mean(refs[k]["profit"]))) for k in refs}, classes={}, increments={})
md = ["### S1 x M2, before_dispatch, target-B kappa: 25 runs (5 classes x 5 seeds), 20 CRN test days", "",
      "| class | profit (95% CI) | per-seed means | own best static | gap to own static | gap to (b) | orders | driver $/h | online | price | share |", "|---|---|---|---|---|---|---|---|---|---|---|"]
for p in TAG:
    prof = {s: np.array(D[p][s]["profits"]) for s in D[p]}
    m = float(np.mean([v.mean() for v in prof.values()])); lo, hi = boot(list(prof.values()))
    rs = float(np.mean(refs[REF[p]]["profit"])); rb = float(np.mean(refs["b"]["profit"]))
    ex = {k: float(np.mean([np.mean(D[p][s][k]) for s in D[p]])) for k in KEYS[1:] if k in D[p][1]}
    js["classes"][p] = dict(mean=m, ci=[float(lo), float(hi)], per_seed={s: float(v.mean()) for s, v in prof.items()}, ref=REF[p], ref_profit=rs,
                            gap_own_pct=100 * (rs - m) / rs, gap_b_pct=100 * (rb - m) / rb, extra=ex)
    md.append("| %s | %.0f (%.0f, %.0f) | %s | %s %.0f | %+.2f%% | %+.2f%% | %.0f | %.1f | %.2f | %.2f | %.2f |" % (
        p, m, lo, hi, " ".join("%.0f" % v.mean() for v in prof.values()), REF[p], rs, 100 * (rs - m) / rs, 100 * (rb - m) / rb,
        ex.get("orders", float("nan")), ex.get("driver_hourly", float("nan")), ex.get("mean_active", float("nan")), ex.get("mean_price", float("nan")), ex.get("mean_share", float("nan"))))
md += ["", "(gap = static - RL, so positive means RL below its static reference)", "", "| increment | mean (95% CI) | seeds positive |", "|---|---|---|"]
for a, b in PAIRS:
    diff = [np.array(D[a][s]["profits"]) - np.array(D[b][s]["profits"]) for s in range(1, 6)]
    mean = float(np.mean([d.mean() for d in diff])); lo, hi = boot(diff)
    npos = sum(d.mean() > 0 for d in diff)
    js["increments"]["%s-%s" % (a, b)] = dict(mean=mean, ci=[float(lo), float(hi)], seeds_positive=int(npos))
    md.append("| %s - %s | %+.0f (%+.0f, %+.0f) | %d/5 |" % (a, b, mean, lo, hi, npos))
(OUT / "s1m2_summary.json").write_text(json.dumps(js, indent=1)); (OUT / "s1m2_summary.md").write_text("\n".join(md) + "\n")
print("\n".join(md)); print("static means:", {k: round(v["mean"]) for k, v in js["static"].items()}, "P0 ref:", ref_p0)

# ---- protocol v2 references (decision 2026-12-15): gap to the selected solution and to the best of the 3 search seeds (test days); old (single/2-day) reference for comparison
pv = json.loads((OUT / "proto2/S1_M2.json").read_text()); gridf = json.loads((OUT / "proto2/S1_M2_constgrid.json").read_text())
b_sel = float(np.mean(pv["b"]["days"]["profit"])); b_best = max(c["test_profit"] for c in pv["b_search"]); c_sel = float(np.mean(pv["const"]["days"]["profit"])); c_best = max(c["test_profit"] for c in pv["const_search"])
c_grid = max(float(np.mean(pt["days"]["profit"])) for pt in gridf["points"])
old = json.loads((OUT / "q3/S1_M2_M2_q1.0_dk3.7.json").read_text()); b_old = float(np.mean(old["b"]["days"]["profit"])); c_old = float(np.mean(old["const"]["days"]["profit"]))
md2 = ["", "### 两种口径的差距（静态参照 − RL，正值 = RL 更低；参照 = 协议 v2）", "", "| 类 | RL | 静态参照 | 对被选中的种子 | 对三个种子中测试最高的 | 对旧参照 |", "|---|---|---|---|---|---|"]
js["gap2"] = {}
for p in TAG:
    m = js["classes"][p]["mean"]
    if p in ("P1.5S", "P2S", "P2KS"):
        g = (100 * (b_sel - m) / b_sel, 100 * (b_best - m) / b_best, 100 * (b_old - m) / b_old); name = "(b) 选中 %.0f / 3 种子最高 %.0f（旧 %.0f）" % (b_sel, b_best, b_old)
    elif p == "P1S3":
        g = (100 * (c_sel - m) / c_sel, 100 * (c_best - m) / c_best, 100 * (c_old - m) / c_old); name = "常数 选中 %.0f / 3 种子最高 %.0f（旧 %.0f；细网格测试日最好 %.0f，仅诊断）" % (c_sel, c_best, c_old, c_grid)
    else:
        continue
    js["gap2"][p] = dict(sel=g[0], best=g[1], old=g[2]); md2.append("| %s | %.0f | %s | %+.2f%% | %+.2f%% | %+.2f%% |" % (p, m, name, g[0], g[1], g[2]))
(OUT / "s1m2_summary.json").write_text(json.dumps(js, indent=1)); (OUT / "s1m2_summary.md").write_text("\n".join(md) + "\n" + "\n".join(md2) + "\n"); print("\n".join(md2))
