#!/usr/bin/env python
"""Round 11 batch B summary (130 platform runs, prefix t11): offline verification + class tables, increments, gaps, interactions, profit decomposition.
  python tools/t11_summary.py [--root ../artifacts/platform_retrieved/t11] [--boot 5000]
Reads only the retrieved files (policy_best.pt, crn_test_epoch*.json, validation_log.json, train_log_100.csv, registry.jsonl, packer state) and the protocol-v2 references in
artifacts/v2_runs/r10/proto2/.  Writes artifacts/v2_runs/r11/b_summary.{md,json}.
Revenue / driver income / non-pay cost of an RL run are recovered from the CRN file: pay = driver_hourly * mean_active * 24 h, R = pay / (1 - take_rate), C = R - pay - profit."""
import argparse, csv, json, math, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; W = ROOT.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
OUT = W / "artifacts/v2_runs/r11"; PROTO = W / "artifacts/v2_runs/r10/proto2"
CLS = {"M0": ["P0", "P1S3", "P1.5S", "P2S"], "M1": ["P0", "P1S3", "P1.5S", "P2S"], "M2": ["P0", "P1S3", "P1.5S", "P2S", "P2KS"]}
REF = {"P0": "P0", "P1S3": "const", "P1.5S": "b", "P2S": "b", "P2KS": "b"}
PAIRS = [("P1S3", "P0"), ("P1.5S", "P1S3"), ("P2S", "P1.5S"), ("P2KS", "P2S"), ("P2S", "P0")]
KEYS = ["orders", "driver_hourly", "mean_active", "mean_price", "mean_share"]
rng = np.random.default_rng(20261215)


def manifest():
    return [l.split() for l in (ROOT / "platform/manifests/t11_grid.txt").read_text().splitlines() if l.strip()]


def paths(ln):
    os.environ.update(T2_R10="1", T2_PFX="t11", T2_R10_START="r10/proto2", T2_VAL_DAYS="8")
    import t2_run as R
    _, st, mk, pol, seed = ln
    name, args = R.build(SimpleNamespace(setting=st, policy=pol, start="warm", seed=int(seed), epochs=100, passenger_model="M2", w=0.25, t3=True, market=mk))
    out = subprocess.run([sys.executable, str(ROOT / "main.py")] + args + ["--dry_run"], cwd=str(ROOT), capture_output=True, text=True).stdout
    p = json.loads(out[out.index("{"):])["paths"]
    return name, p["models"], p["results"], p["results"].replace("/results/", "/tests/", 1)


def verify(ln, rel, root, done, regs):
    name, models, results, tests = rel
    R_ = root / "RL_pricing_modified"; P = []
    key = " ".join(ln)
    if key not in done: P.append("not in done.txt")
    if name not in regs or regs[name] != 0: P.append("packer.log rc=%s" % regs.get(name))   # the t2 registry was not retrieved (retrieval.py bug, fixed): rc of t2_run+post_run+verify_t3 from packer.log
    log = R_ / results / "train_log_100.csv"
    try:
        n = sum(1 for _ in csv.reader(open(log))) - 1
        if n != 100: P.append("train log rows %d" % n)
    except OSError: P.append("train_log_100.csv missing")
    best = None
    try:
        v = json.loads((R_ / results / "validation_log.json").read_text()); best = int(v["best_epoch"])
        if best not in [int(h["epoch"]) for h in v["history"]]: P.append("best not in history")
    except Exception as e: P.append("validation log %r" % e)
    c = None
    if best is not None:
        try:
            c = json.loads((R_ / tests / ("crn_test_epoch%d.json" % best)).read_text())
            if int(c["epoch"]) != best or len(c["profits"]) != 20 or not all(math.isfinite(x) for x in c["profits"]): P.append("CRN file bad")
        except Exception as e: P.append("crn %r" % e)
    if not (R_ / models / "policy_best.pt").exists(): P.append("policy_best.pt missing")
    return P, c, v if best is not None else None


def boot(per_seed, B):  # per_seed: list of (n_days,) arrays
    out = np.empty(B); n = len(per_seed)
    for b in range(B):
        pick = rng.integers(0, n, n); out[b] = np.mean([per_seed[i][rng.integers(0, len(per_seed[i]), len(per_seed[i]))].mean() for i in pick])
    return out


def derived(c):
    pay = np.array(c["driver_hourly"]) * np.array(c["mean_active"]) * 24.0
    R = pay / (1 - np.array(c["take_rate"])); prof = np.array(c["profits"])
    return dict(profit=prof, orders=np.array(c["orders"]), revenue=R, pay=pay, cost=R - pay - prof)


def decomp(a, b):  # midpoint three-term decomposition, day by day (a, b: derived dicts)
    A = dict(R=a["revenue"], N=a["orders"], s=a["pay"] / a["revenue"], C=a["cost"]); B = dict(R=b["revenue"], N=b["orders"], s=b["pay"] / b["revenue"], C=b["cost"])
    fa, fb = A["R"] / A["N"], B["R"] / B["N"]; m = {k: 0.5 * (A[k] + B[k]) for k in A}; fm = 0.5 * (fa + fb)
    return dict(share=-m["R"] * (B["s"] - A["s"]), fare=(1 - m["s"]) * m["N"] * (fb - fa), volume=(1 - m["s"]) * fm * (B["N"] - A["N"]) - (B["C"] - A["C"]))


def ci(x): return "(%+.0f, %+.0f)" % tuple(np.percentile(x, [2.5, 97.5]))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default=str(W / "artifacts/platform_retrieved/t11")); ap.add_argument("--boot", type=int, default=5000)
    a = ap.parse_args(); root = Path(a.root); B = a.boot; OUT.mkdir(parents=True, exist_ok=True)
    lines = manifest(); assert len(lines) == 130
    cache = OUT / "t11_paths.json"
    if cache.exists(): rels = [tuple(x) for x in json.loads(cache.read_text())]
    else:
        with ThreadPoolExecutor(8) as ex: rels = list(ex.map(paths, lines))
        cache.write_text(json.dumps(rels))
    done = set(); [done.update((p / "done.txt").read_text().splitlines()) for p in (root / "artifacts/v2_runs/packer").glob("t11_grid_*") if (p / "done.txt").exists()]
    failed = [l for p in (root / "artifacts/v2_runs/packer").glob("t11_grid_*") if (p / "failed.txt").exists() for l in (p / "failed.txt").read_text().splitlines()]
    regs = {}   # key -> last rc of that manifest line in packer.log; mapped to run names below
    keyrc = {}
    for p in (root / "artifacts/v2_runs/packer").glob("t11_grid_*"):
        for l in (p / "packer.log").read_text().splitlines():
            f = l.split("\t")
            if len(f) >= 3 and f[2].startswith("rc="): keyrc[f[1]] = int(f[2][3:])
    for ln, rel in zip(lines, rels): regs[rel[0]] = keyrc.get(" ".join(ln))
    data, probs, vals = {}, {}, {}
    for ln, rel in zip(lines, rels):
        P, c, v = verify(ln, rel, root, done, regs)
        if P: probs[" ".join(ln)] = P
        else: data[(ln[1], ln[2], ln[3], int(ln[4]))] = c; vals[(ln[1], ln[2], ln[3], int(ln[4]))] = v
    md = ["## 第十一轮 B 批：130 个运行的核验与汇总", "", "### 核验", "", "%d / 130 个运行通过（done.txt、registry 退出码 0、100 行训练日志、验证日志、CRN 文件 20 个有限利润且 epoch = 最优 epoch、policy_best.pt）；failed.txt 记录 %d 条。" % (len(data), len(failed))]
    for k, v in probs.items(): md.append("- 未通过：%s：%s" % (k, "; ".join(v)))
    print("\n".join(md[:6]), flush=True)
    js = dict(verified=len(data), problems=probs, cells={})
    for st in ("S0", "S1"):
        for mk in ("M0", "M1", "M2"):
            cell = "%s_%s" % (st, mk); pv = json.loads((PROTO / (cell + ".json")).read_text())
            ref = {"P0": float(np.mean(pv["P0_choice"] if isinstance(pv["P0_choice"], list) else pv["P0_price4" if pv["P0_choice"] == "price4" else "P0_const"]["days"]["profit"])) if False else None}
            p0 = pv["P0_price4" if pv["P0_choice"] == "price4" else "P0_const"]
            refm = {"P0": float(np.mean(p0["days"]["profit"])), "const": float(np.mean(pv["const"]["days"]["profit"])), "b": float(np.mean(pv["b"]["days"]["profit"]))}
            bbest = max(c["test_profit"] for c in pv["b_search"]); cbest = max(c["test_profit"] for c in pv.get("const_search", pv["b_search"]) if "test_profit" in c) if False else None
            D = {p: {s: derived(data[(st, mk, p, s)]) for s in range(1, 6) if (st, mk, p, s) in data} for p in CLS[mk]}
            L = {p: {s: D[p][s]["profit"] for s in D[p]} for p in D}
            md += ["", "### %s（静态参照：P0 %s %.0f，常数 %.0f，(b) %.0f（3 个搜索种子最高 %.0f））" % (cell, pv["P0_choice"], refm["P0"], refm["const"], refm["b"], bbest), "",
                   "| 类 | 种子数 | 利润（95% CI） | 本类静态参照 | 差距（静态−RL）% | 对 (b) 差距 % | 订单 | 司机时薪 | 司机总收入 | 在线车数 |", "|---|---|---|---|---|---|---|---|---|---|"]
            js["cells"][cell] = dict(ref=refm, b_best=bbest, classes={}, increments={})
            for p in CLS[mk]:
                ps = list(L[p].values()); m = float(np.mean([x.mean() for x in ps])); bt = boot(ps, B); lo, hi = np.percentile(bt, [2.5, 97.5])
                g = 100 * (refm[REF[p]] - m) / refm[REF[p]]; gb = 100 * (refm["b"] - m) / refm["b"]
                ex = {k: float(np.mean([np.mean(data[(st, mk, p, s)][k]) for s in L[p]])) for k in KEYS}
                inc = float(np.mean([D[p][s]["pay"].mean() for s in D[p]]))
                js["cells"][cell]["classes"][p] = dict(mean=m, ci=[float(lo), float(hi)], per_seed={s: float(v.mean()) for s, v in L[p].items()}, gap_own_pct=g, gap_b_pct=gb, driver_income=inc, **ex)
                md.append("| %s | %d | %.0f (%.0f, %.0f) | %s %.0f | %+.2f | %+.2f | %.0f | %.2f | %.0f | %.2f |" % (p, len(ps), m, lo, hi, REF[p], refm[REF[p]], g, gb, ex["orders"], ex["driver_hourly"], inc, ex["mean_active"]))
            md += ["", "| 增量 | 均值（配对自助法 95% CI） | 为正的种子 |", "|---|---|---|"]
            for hi_, lo_ in PAIRS:
                if hi_ not in L or lo_ not in L: continue
                diff = [L[hi_][s] - L[lo_][s] for s in L[hi_] if s in L[lo_]]; mean = float(np.mean([d.mean() for d in diff])); bt = boot(diff, B)
                js["cells"][cell]["increments"]["%s-%s" % (hi_, lo_)] = dict(mean=mean, ci=[float(x) for x in np.percentile(bt, [2.5, 97.5])], pos=int(sum(d.mean() > 0 for d in diff)))
                md.append("| %s − %s | %+.0f %s | %d/5 |" % (hi_, lo_, mean, ci(bt), sum(d.mean() > 0 for d in diff)))
            # profit decomposition of the increments (three midpoint terms), averaged over seeds and days
            md += ["", "| 增量的利润三项分解 | Δ利润 | 分成项 | 票价项 | 订单量项（含成本） | 误差 |", "|---|---|---|---|---|---|"]
            for hi_, lo_ in PAIRS:
                if hi_ not in D or lo_ not in D: continue
                tot = {"share": [], "fare": [], "volume": [], "d": []}
                for s in D[hi_]:
                    if s not in D[lo_]: continue
                    t = decomp(D[lo_][s], D[hi_][s])
                    for k in ("share", "fare", "volume"): tot[k].append(t[k].mean())
                    tot["d"].append((D[hi_][s]["profit"] - D[lo_][s]["profit"]).mean())
                mm = {k: float(np.mean(v)) for k, v in tot.items()}
                js["cells"][cell]["increments"]["%s-%s" % (hi_, lo_)]["decomp"] = mm
                md.append("| %s − %s | %+.0f | %+.0f | %+.0f | %+.0f | %.1e |" % (hi_, lo_, mm["d"], mm["share"], mm["fare"], mm["volume"], mm["d"] - mm["share"] - mm["fare"] - mm["volume"]))
            # (b) vs constant allocation, static, for comparison with RL (driver income / passenger surplus proxy)
            sb, sc = pv["b"]["days"], pv["const"]["days"]
            md += ["", "静态 (b) 相对常数（本机协议 v2，20 个测试日）：司机总收入 %+.0f，司机时薪 %+.2f，订单 %+.0f，乘客剩余 %+.0f" % (
                np.mean(sb["driver_income"]) - np.mean(sc["driver_income"]), np.mean(sb["driver_hourly"]) - np.mean(sc["driver_hourly"]), np.mean(sb["orders"]) - np.mean(sc["orders"]),
                np.mean(sb["consumer_surplus"]) - np.mean(sc["consumer_surplus"]) if "consumer_surplus" in sb else float("nan"))]
    # interactions
    md += ["", "### 交互效应 [P2S − P0]_M − [P2S − P0]_M0（独立重抽样；M0 是原规则）", "", "| 场景 | [P2−P0]_M0 | [P2−P0]_M1 | [P2−P0]_M2 | M1−M0（CI） | M2−M0（CI） |", "|---|---|---|---|---|---|"]
    js["interaction"] = {}
    for st in ("S0", "S1"):
        bs = {}
        for mk in ("M0", "M1", "M2"):
            diff = [np.array(data[(st, mk, "P2S", s)]["profits"]) - np.array(data[(st, mk, "P0", s)]["profits"]) for s in range(1, 6)]; bs[mk] = (float(np.mean([d.mean() for d in diff])), boot(diff, B))
        i1, i2 = bs["M1"][1] - bs["M0"][1], bs["M2"][1] - bs["M0"][1]
        js["interaction"][st] = dict(M0=bs["M0"][0], M1=bs["M1"][0], M2=bs["M2"][0], M1_M0=[bs["M1"][0] - bs["M0"][0], [float(x) for x in np.percentile(i1, [2.5, 97.5])]], M2_M0=[bs["M2"][0] - bs["M0"][0], [float(x) for x in np.percentile(i2, [2.5, 97.5])]])
        md.append("| %s | %+.0f | %+.0f | %+.0f | %+.0f %s | %+.0f %s |" % (st, bs["M0"][0], bs["M1"][0], bs["M2"][0], bs["M1"][0] - bs["M0"][0], ci(i1), bs["M2"][0] - bs["M0"][0], ci(i2)))
    # S1 x M2: old warm start (round 10) vs new
    old = json.loads((W / "artifacts/v2_runs/r10/s1m2_summary.json").read_text()); new = js["cells"]["S1_M2"]
    md += ["", "### S1×M2：旧热启动（第十轮，(b) = 43,613）对新热启动（协议 v2，(b) = %.0f）" % new["ref"]["b"], "", "| 类 | 旧 25 个运行 | 旧参照差距 % | 新 25 个运行 | 新参照差距 % | 第 5 个 epoch 验证利润（新，种子均值） | 最终验证最优（新） |", "|---|---|---|---|---|---|---|"]
    js["warm_vs_new"] = {}
    for p in CLS["M2"]:
        v5 = np.mean([[h["validation_profit"] for h in vals[("S1", "M2", p, s)]["history"] if h["epoch"] == 5][0] for s in range(1, 6)]); vb = np.mean([max(h["validation_profit"] for h in vals[("S1", "M2", p, s)]["history"]) for s in range(1, 6)])
        o = old["classes"][p]; n = new["classes"][p]
        js["warm_vs_new"][p] = dict(old=o["mean"], new=n["mean"], val5=float(v5), valbest=float(vb))
        md.append("| %s | %.0f | %+.2f | %.0f | %+.2f | %.0f | %.0f |" % (p, o["mean"], o["gap_own_pct"] if "gap_own_pct" in o else float("nan"), n["mean"], n["gap_own_pct"], v5, vb))
    (OUT / "b_summary.json").write_text(json.dumps(js, indent=1, default=float)); (OUT / "b_summary.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main()
