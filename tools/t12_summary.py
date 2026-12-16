#!/usr/bin/env python
"""Round 11 follow-up (prefix t12): verification of the 40 single-sided RL runs, T3c interaction table, T4 (S1/S2/S3 static), disclosure re-solves.
  python tools/t12_summary.py [--root ../artifacts/platform_retrieved/t12] [--boot 5000]  -> artifacts/v2_runs/r11/t12_summary.{md,json}
Static cells are read from <root>/artifacts/v2_runs/r10/proto2 (retrieved), grid cells from the local proto2 / t11 retrieval."""
import argparse, json, os, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import t11_summary as S
W, ROOT, OUT = S.W, S.ROOT, S.OUT
rng = S.rng


def paths12(ln):
    os.environ.update(T2_R10="1", T2_PFX="t12", T2_R10_START="r10/proto2", T2_VAL_DAYS="8")
    import subprocess, t2_run as R
    _, st, mk, pol, seed = ln
    name, args = R.build(SimpleNamespace(setting=st, policy=pol, start="warm", seed=int(seed), epochs=100, passenger_model="M2", w=0.25, t3=True, market=mk))
    out = subprocess.run([sys.executable, str(ROOT / "main.py")] + args + ["--dry_run"], cwd=str(ROOT), capture_output=True, text=True).stdout
    p = json.loads(out[out.index("{"):])["paths"]
    return name, p["models"], p["results"], p["results"].replace("/results/", "/tests/", 1)


def bdiff(d_list, B):   # d_list: list of per-seed day arrays -> bootstrap means over seeds (and days)
    return S.boot(d_list, B)


def bd_indep(groups, f, B):   # groups: dict name -> list of per-seed arrays (independent seeds); f(means dict) -> value
    out = np.empty(B)
    for b in range(B):
        m = {}
        for k, ps in groups.items():
            n = len(ps); pick = rng.integers(0, n, n); m[k] = np.mean([ps[i][rng.integers(0, len(ps[i]), len(ps[i]))].mean() for i in pick])
        out[b] = f(m)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default=str(W / "artifacts/platform_retrieved/t12")); ap.add_argument("--boot", type=int, default=3000)
    a = ap.parse_args(); root = Path(a.root); B = a.boot
    lines = [l.split() for l in (ROOT / "platform/manifests/t12_t3c.txt").read_text().splitlines() if l.strip()]; assert len(lines) == 40
    rels = [paths12(l) for l in lines]
    pk = root / "artifacts/v2_runs/packer"; done = set(); keyrc = {}
    for p in pk.glob("t12_t3c_*"):
        if (p / "done.txt").exists(): done.update((p / "done.txt").read_text().splitlines())
        for l in (p / "packer.log").read_text().splitlines():
            f = l.split("\t")
            if len(f) >= 3 and f[2].startswith("rc="): keyrc[f[1]] = int(f[2][3:])
    regs = {rel[0]: keyrc.get(" ".join(ln)) for ln, rel in zip(lines, rels)}
    data, probs = {}, {}
    for ln, rel in zip(lines, rels):
        P, c, v = S.verify(ln, rel, root, done, regs)
        if P: probs[" ".join(ln)] = P
        else: data[(ln[1], ln[2], ln[3], int(ln[4]))] = (c, v)
    md = ["## 第十二轮汇总（prefix t12）", "", "### 1. 核验", "", "%d / 40 个 RL 运行通过核验（done.txt、packer.log rc = 0、100 行训练日志、验证日志、CRN 文件 20 个有限利润且 epoch = 最优 epoch、policy_best.pt）。" % len(data)]
    for k, v in probs.items(): md.append("- 未通过：%s：%s" % (k, "; ".join(v)))
    P12 = root / "artifacts/v2_runs/r10/proto2"; P11 = S.PROTO
    def cellp(st, mk): return json.loads(((P12 if (P12 / ("%s_%s.json" % (st, mk))).exists() else P11) / ("%s_%s.json" % (st, mk))).read_text())
    md += ["", "静态 cell 9 个：" + ", ".join(sorted(p.name[:-5] for p in P12.glob("*.json") if "start" not in p.name and "constgrid" not in p.name)) + "。", "",
           "合理性：RL 利润与同格静态参照（P0 / (b)）的差距，及验证最优 epoch：", "", "| 格 | 类 | RL 利润（5 种子均值） | 静态参照 | 差距 % | 验证最优 epoch（各种子） |", "|---|---|---|---|---|---|"]
    js = dict(verified=len(data), problems=probs, t3c={}, t4={}, disc={})
    # per (setting, market, policy): per-seed day-profit arrays
    L = {}
    for (st, mk, p, s), (c, v) in data.items(): L.setdefault((st, mk, p), {})[s] = np.array(c["profits"], float)
    t11root = W / "artifacts/platform_retrieved/t11"; t11paths = json.loads((OUT / "t11_paths.json").read_text()); man11 = S.manifest()
    for ln, rel in zip(man11, t11paths):
        _, st, mk, p, s = ln
        if st in ("S0", "S1") and mk in ("M0", "M2") and p in ("P0", "P2S"):
            f = t11root / "RL_pricing_modified" / rel[3]; vl = json.loads((t11root / "RL_pricing_modified" / rel[2] / "validation_log.json").read_text()); best = int(vl["best_epoch"])
            L.setdefault((st, mk, p), {})[int(s)] = np.array(json.loads((f / ("crn_test_epoch%d.json" % best)).read_text())["profits"], float)
    bestep = {}
    for (st, mk, p, s), (c, v) in data.items(): bestep.setdefault((st, mk, p), []).append(int(v["best_epoch"]))
    refs = {}
    for st in ("S0", "S1"):
        for mk in ("M3", "T3c", "M0", "M2"):
            pv = cellp(st, mk); p0 = pv["P0_price4" if pv["P0_choice"] == "price4" else "P0_const"]
            refs[(st, mk)] = dict(P0=float(np.mean(p0["days"]["profit"])), const=float(np.mean(pv["const"]["days"]["profit"])), b=float(np.mean(pv["b"]["days"]["profit"])), pv=pv)
    for st in ("S0", "S1"):
        for mk in ("M3", "T3c"):
            for p in ("P0", "P2S"):
                m = float(np.mean([x.mean() for x in L[(st, mk, p)].values()])); r = refs[(st, mk)]["P0" if p == "P0" else "b"]
                md.append("| %s×%s | %s | %.0f | %.0f | %+.2f | %s |" % (st, mk, p, m, r, 100 * (r - m) / r, bestep.get((st, mk, p))))
    # 2. T3c
    md += ["", "### 2. T3c：单侧有限理性", "", "RL 利润（5 种子均值，20 天），括号为配对自助法 95% CI；M0、M2 来自 t11 批，M3、T3c 来自 t12 批。M0 = 两侧原规则；M3 = 只开乘客侧；T3c = 只开司机侧；M2 = 两侧都开。", "",
           "| 设定 | 市场 | P0 | P2S | P2S − P0 | 静态 const | 静态 (b) | 静态 (b) − P0 |", "|---|---|---|---|---|---|---|---|"]
    MK = ["M0", "M3", "T3c", "M2"]
    for st in ("S0", "S1"):
        js["t3c"][st] = {}
        for mk in MK:
            l0, l2 = list(L[(st, mk, "P0")].values()), list(L[(st, mk, "P2S")].values())
            d = [L[(st, mk, "P2S")][s] - L[(st, mk, "P0")][s] for s in sorted(L[(st, mk, "P0")]) if s in L[(st, mk, "P2S")]]
            bt = S.boot(d, B); r = refs[(st, mk)]
            js["t3c"][st][mk] = dict(P0=float(np.mean([x.mean() for x in l0])), P2S=float(np.mean([x.mean() for x in l2])), d=float(np.mean([x.mean() for x in d])), d_ci=[float(x) for x in np.percentile(bt, [2.5, 97.5])], ref={k: r[k] for k in ("P0", "const", "b")})
            md.append("| %s | %s | %.0f | %.0f | %+.0f %s | %.0f | %.0f | %+.0f |" % (st, mk, js["t3c"][st][mk]["P0"], js["t3c"][st][mk]["P2S"], js["t3c"][st][mk]["d"], S.ci(bt), r["const"], r["b"], r["b"] - r["P0"]))
    md += ["", "交互效应（相对 M0；effect(m) = [P2S−P0]_m − [P2S−P0]_M0；各市场种子独立，自助法同时重抽种子和天）：", "", "| 设定 | 只开乘客侧 M3 | 只开司机侧 T3c | 两者之和 | 两侧都开 M2 | M2 − 和（交互） |", "|---|---|---|---|---|---|"]
    for st in ("S0", "S1"):
        G = {}
        for mk in MK:
            for p in ("P0", "P2S"): G[(mk, p)] = [L[(st, mk, p)][s] for s in sorted(L[(st, mk, p)])]
        # paired within market by seed: use difference arrays
        Dg = {mk: [L[(st, mk, "P2S")][s] - L[(st, mk, "P0")][s] for s in sorted(L[(st, mk, "P0")])] for mk in MK}
        e = lambda m, mk: m[mk] - m["M0"]
        fs = {"M3": lambda m: e(m, "M3"), "T3c": lambda m: e(m, "T3c"), "sum": lambda m: e(m, "M3") + e(m, "T3c"), "M2": lambda m: e(m, "M2"), "int": lambda m: e(m, "M2") - e(m, "M3") - e(m, "T3c")}
        out = {k: np.empty(B) for k in fs}
        for b in range(B):
            m = {}
            for mk, ps in Dg.items():
                n = len(ps); pick = rng.integers(0, n, n); m[mk] = np.mean([ps[i][rng.integers(0, len(ps[i]), len(ps[i]))].mean() for i in pick])
            for k, f in fs.items(): out[k][b] = f(m)
        pt = {mk: float(np.mean([x.mean() for x in Dg[mk]])) for mk in MK}
        val = {"M3": pt["M3"] - pt["M0"], "T3c": pt["T3c"] - pt["M0"], "M2": pt["M2"] - pt["M0"]}; val["sum"] = val["M3"] + val["T3c"]; val["int"] = val["M2"] - val["sum"]
        js["t3c"][st]["interaction"] = {k: dict(mean=float(val[k]), ci=[float(x) for x in np.percentile(out[k], [2.5, 97.5])]) for k in fs}
        md.append("| %s | %+.0f %s | %+.0f %s | %+.0f %s | %+.0f %s | %+.0f %s |" % (st, val["M3"], S.ci(out["M3"]), val["T3c"], S.ci(out["T3c"]), val["sum"], S.ci(out["sum"]), val["M2"], S.ci(out["M2"]), val["int"], S.ci(out["int"])))
    # static-only analogue: (b) - P0 across markets
    md += ["", "同一张表的静态版本（(b) − P0，静态参照）：", "", "| 设定 | M0 | M3 | T3c | M2 | M3+T3c−2·M0 与 M2−M0 |", "|---|---|---|---|---|---|"]
    for st in ("S0", "S1"):
        v = {mk: refs[(st, mk)]["b"] - refs[(st, mk)]["P0"] for mk in MK}
        md.append("| %s | %+.0f | %+.0f | %+.0f | %+.0f | 单侧和 %+.0f，双侧 %+.0f |" % (st, v["M0"], v["M3"], v["T3c"], v["M2"], (v["M3"] - v["M0"]) + (v["T3c"] - v["M0"]), v["M2"] - v["M0"]))
    # levels table of static solutions in the four markets
    md += ["", "四种市场的静态解水平（p*, s* 为常数解；(b) 的分成为四时段均值）：", "", "| 设定 | 市场 | P0 利润 | 常数 (p*, s*) | 常数利润 | (b) 利润 | 司机时薪（常数） | 在线车数（常数） | 乘客剩余（常数） |", "|---|---|---|---|---|---|---|---|---|"]
    for st in ("S0", "S1"):
        for mk in MK:
            pv = refs[(st, mk)]["pv"]; c = pv["const"]
            md.append("| %s | %s | %.0f | (%.3f, %.3f) | %.0f | %.0f | %.1f | %.1f | %.0f |" % (st, mk, refs[(st, mk)]["P0"], np.ravel(c["price"])[0], np.ravel(c["share"])[0], refs[(st, mk)]["const"], refs[(st, mk)]["b"], np.mean(c["days"]["driver_hourly"]), np.mean(c["days"]["mean_active"]), np.mean(c["days"]["consumer_surplus"])))
    # 3. T4
    md += ["", "### 3. T4：供给弹性（S1 → S2 → S3，M2，目标 B κ̄，静态协议 v2）", "", "S1 θ_d = 1.0（κ̄ 1.6032）、S2 θ_d = 0.3（κ̄ 3.6148）、S3 θ_d = 0.1（κ̄ 10.8133）；σ(V/θ_d+κ) 里 θ_d 越小司机对收入越敏感，所以 S1 → S3 是供给弹性升高（ε^SD 0.26 / 0.46 / 0.65）。", "",
           "| 设定 | 常数 p* | 常数 s* | 常数利润 | (b) 利润 | (b) 增益 vs 常数（配对 95% CI） | P0 利润 | 司机时薪（常数） | 在线车数 | 乘客剩余 | (b) 分成四时段 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for st in ("S1", "S2", "S3"):
        pv = cellp(st, "M2"); c, b = pv["const"], pv["b"]; p0 = pv["P0_price4" if pv["P0_choice"] == "price4" else "P0_const"]
        d = np.array(b["days"]["profit"]) - np.array(c["days"]["profit"]); h = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
        js["t4"][st] = dict(p=float(np.ravel(c["price"])[0]), s=float(np.ravel(c["share"])[0]), const=float(np.mean(c["days"]["profit"])), b=float(np.mean(b["days"]["profit"])), gain=float(d.mean()), ci=float(h), P0=float(np.mean(p0["days"]["profit"])), b_share=np.ravel(b["share"]).tolist())
        md.append("| %s | %.3f | %.3f | %.0f | %.0f | %+.0f ±%.0f | %.0f | %.1f | %.1f | %.0f | %s |" % (st, js["t4"][st]["p"], js["t4"][st]["s"], js["t4"][st]["const"], js["t4"][st]["b"], d.mean(), h, js["t4"][st]["P0"], np.mean(c["days"]["driver_hourly"]), np.mean(c["days"]["mean_active"]), np.mean(c["days"]["consumer_surplus"]), np.round(np.ravel(b["share"]), 3).tolist()))
    # 4. disclosure
    md += ["", "### 4. 信息披露：S1×M2 在披露 A / B / A+B 下重求的静态解（20 个 CRN 测试日，配对）", "", "A：司机收益信号 = 在线司机真实时薪（c = 0.3068）；B：信号立即更新（income_window = 1）。重求 = 在新信号下重新做协议 v2 搜索。差值 = 情景 − 基线（括号为配对 95% CI）。", ""]
    base = cellp("S1", "M2"); fz = json.loads((OUT / "t7_summary.json").read_text())
    KS = [("profit", "平台利润"), ("driver_hourly", "司机时薪"), ("driver_income", "司机总收入"), ("mean_active", "在线车数"), ("consumer_surplus", "乘客剩余"), ("orders", "订单")]
    for nm, lab in (("const", "常数解"), ("b", "(b)")):
        md += ["**%s**" % lab, "", "| 情景 | 解（价格 / 分成） | " + " | ".join(n for _, n in KS) + " | 冻结基线解的利润变化 |", "|---|---|" + "---|" * (len(KS) + 1)]
        bs = base[nm]
        md.append("| 基线 | %s / %s | %s | - |" % (np.round(np.ravel(bs["price"]), 3).tolist(), np.round(np.ravel(bs["share"]), 3).tolist(), " | ".join("%.1f" % np.mean(bs["days"][k]) for k, _ in KS)))
        for sc in ("discA", "discB", "discAB"):
            pv = json.loads((P12 / ("S1_M2_%s.json" % sc)).read_text()); x = pv[nm]; cells = []
            for k, _ in KS:
                d = np.array(x["days"][k], float) - np.array(bs["days"][k], float); h = 1.96 * d.std(ddof=1) / np.sqrt(len(d)); cells.append("%.1f (%+.1f ±%.1f)" % (np.mean(x["days"][k]), d.mean(), h))
                js["disc"].setdefault(sc, {}).setdefault(nm, {})[k] = (float(np.mean(x["days"][k])), float(d.mean()), float(h))
            js["disc"][sc][nm]["price"] = np.ravel(x["price"]).tolist(); js["disc"][sc][nm]["share"] = np.ravel(x["share"]).tolist()
            frz = fz[sc]["静态常数" if nm == "const" else "静态 (b)"]["profit"]
            md.append("| %s | %s / %s | %s | %+.0f ±%.0f |" % (sc, np.round(np.ravel(x["price"]), 3).tolist(), np.round(np.ravel(x["share"]), 3).tolist(), " | ".join(cells), frz[1], frz[2]))
        md.append("")
    (OUT / "t12_summary.md").write_text("\n".join(md) + "\n"); (OUT / "t12_summary.json").write_text(json.dumps(js, indent=1, default=float)); print("\n".join(md))


if __name__ == "__main__":
    main()
