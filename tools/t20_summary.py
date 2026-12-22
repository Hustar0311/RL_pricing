#!/usr/bin/env python
"""Round 20 summary with the pre-registered verdicts of platform/plans/R20_PLAN.md section 4 (local, JSON only).
  python tools/t20_summary.py   -> artifacts/v2_runs/r11/t20_summary.{md,json}
Levels: (1) within instance: paired test-day difference, mean and 95 % t interval; (2) the 4 instance effects; (3) their mean / sd / range; (4) search noise = test-profit
range over the search candidates of the cell(s) involved.  Instances are never pooled into one CI.  The script can run before the NYC cells are retrieved."""
import json
from pathlib import Path
import numpy as np
W = Path(__file__).resolve().parents[2]; V = W / "artifacts/v2_runs"; OUT = V / "r11"
OLD, NEW, DEC, NYC = V / "r10/proto2", V / "r20/proto2", V / "r20/decomp", V / "r20/proto2_nyc"
T975 = {10: 2.262, 20: 2.093}
INST = ["种子 0", "s1", "s2", "s3"]; S = ["S1", "S1r1", "S1r2", "S1r3"]
MD, RES = [], {}


def path(name, suffix=""):
    for d in (NEW, OLD, NYC, V / "r10/proto2_nyc"):
        f = d / (name + suffix + ".json")
        if f.exists(): return f
    return None


def load(name, suffix=""):
    f = path(name, suffix); return json.loads(f.read_text()) if f else None


def days(c, k, key="profit"): return np.array(c[k]["days"][key], float)


def ci(d):
    d = np.asarray(d, float); n = len(d)
    return float(d.mean()), float(T975[n] * d.std(ddof=1) / np.sqrt(n))


def G(c): return days(c, "b") - days(c, "const")


def noise(c):
    lo, hi = c["const_range_test_profit"]; b = [x["test_profit"] for x in c["b_search"] if "test_profit" in x]
    return float(max(hi - lo, max(b) - min(b)))


def e(x, d=0): return "%+.*f ±%.*f" % (d, x[0], d, x[1])


def effect_table(title, rows, d=0):
    """rows: [(label, [(mean, half)] x 4, [noise] x 4)] -> table, returns stats per label."""
    MD.extend(["| %s | %s | 实例均值 ± 标准差 [范围] | CI 不含 0 且同号 | 其中超过搜索噪声 | 搜索噪声（种子 0/s1/s2/s3） |" % (title, " | ".join(INST)), "|" + "---|" * 9])
    st = {}
    for label, eff, nz in rows:
        m = np.array([x[0] for x in eff]); sign = 1 if (m > 0).sum() >= (m < 0).sum() else -1
        sig = [x[0] * sign > 0 and abs(x[0]) > x[1] for x in eff]; rob = [s and abs(x[0]) > n for s, x, n in zip(sig, eff, nz)]
        st[label] = dict(effects=eff, noise=nz, mean=float(m.mean()), sd=float(m.std(ddof=1)), n_sig=int(sum(sig)), n_robust=int(sum(rob)), sign=sign)
        MD.append("| %s | %s | %+.*f ± %.*f [%+.*f, %+.*f] | %d/4 | %d/4 | %s |" % (label, " | ".join(e(x, d) for x in eff), d, m.mean(), d, m.std(ddof=1), d, m.min(), d, m.max(), sum(sig), sum(rob), "/".join("%.0f" % n for n in nz)))
    MD.append("")
    return st


def near(name):
    n = load(name, "_near")
    if not n: return None
    pr = [np.array(p["days"]["profit"], float) for p in n["points"]]; best = max(range(len(pr)), key=lambda i: pr[i].mean())
    ok = [p["share"] for i, p in enumerate(n["points"]) if i == best or abs(ci(pr[best] - pr[i])[0]) <= ci(pr[best] - pr[i])[1]]
    return (min(ok), max(ok))


def rng(r): return "[%.3f, %.3f]" % r


def overlap(rs): return max(r[0] for r in rs) <= min(r[1] for r in rs) + 1e-9


def theta():
    MD.extend(["## 1. 司机敏感度 θ_d（P1-a、P1-b）", "", "每格：常数解 s\\*，近优区间（p 固定在 p\\*，20 个测试日配对差的 95% CI 含 0 的分成）。", "",
               "| θ_d | " + " | ".join(INST) + " |", "|---|---|---|---|---|"])
    cells = {1.0: ["%s_M2" % s for s in S], 0.5: ["S1t05_M2"] + ["S1r%d_M2_t05" % r for r in (1, 2, 3)],
             0.3: ["S1t03_M2"] + ["S1r%d_M2_t03" % r for r in (1, 2, 3)], 0.1: ["S1t01_M2"] + ["S1r%dt01_M2" % r for r in (1, 2, 3)]}
    R, SS = {}, {}
    for th in (1.0, 0.5, 0.3, 0.1):
        R[th] = [near(n) for n in cells[th]]; SS[th] = [float(np.ravel(load(n)["const"]["share"])[0]) for n in cells[th]]
        MD.append("| %g | %s |" % (th, " | ".join("%.3f %s" % (s, rng(r)) for s, r in zip(SS[th], R[th]))))
    ov = [overlap([R[t][i] for t in R]) for i in range(4)]
    MD.extend(["| 四个区间有公共部分 | %s |" % " | ".join("是" if x else "否" for x in ov), ""])
    if sum(ov) >= 3:
        v = "在当前参数范围和搜索精度下，未观察到司机敏感度对最优分成有稳定的方向性影响；相比之下，保留收入离散度的影响更明显。"
    else:
        v = "近优区间只在 %d/4 实例上有公共部分，照实报告：s\\* 从 θ_d = 1 到 0.1 的变化为 %s。" % (sum(ov), ", ".join("%+.3f" % (SS[0.1][i] - SS[1.0][i]) for i in range(4)))
    MD.extend(["**判定**（%d/4 实例有公共部分）：%s" % (sum(ov), v), "", "### θ_d = 0.1 时 s\\* 的差异"])
    widths = [r[1] - r[0] for r in R[0.1]]
    MD.extend(["", "- θ_d = 0.1 的近优区间宽度：%s；是否覆盖 0.20–0.325：%s。" % (", ".join("%.3f" % x for x in widths), ", ".join("是" if r[0] <= 0.2 and r[1] >= 0.325 else "否" for r in R[0.1])),
               "- θ_d = 0.1 的四个区间有公共部分：%s；θ_d = 1 的四个区间有公共部分：%s。" % ("是" if overlap(R[0.1]) else "否", "是" if overlap(R[1.0]) else "否")])
    b_case = max(widths) <= 0.05 and not overlap(R[0.1]) and overlap(R[1.0])
    MD.extend(["- θ_d 从 1 降到 0.3：s\\* 变化 %s（4 个实例方向一致才算有方向；此处只列数值）。" % ", ".join("%+.3f" % (SS[0.3][i] - SS[1.0][i]) for i in range(4)),
               "- **判断**：%s" % ("符合 (b)：区间窄且互不重叠，而 θ_d = 1 的区间重叠；不是目标函数平坦。下表列出的 P0 在线车数和保留收入分位数在 4 个实例间很接近，看不出差异来源。" if b_case else "不完全符合 (b)，见上面的区间。")])
    vp_dirs = ["supply_binding", "supply_binding_s1", "supply_binding_s2", "supply_binding_s3"]
    MD.extend(["", "| 实例 | θ_d=0.1 的 P0 在线车数 | 保留收入分位数 10/25/50/75/90 |", "|---|---|---|"])
    for i in range(4):
        c = load(cells[0.1][i]); vp = np.load(W / "scenarios" / vp_dirs[i] / "vp.npy")
        p0 = "P0_price4" if c["P0_choice"] == "price4" else "P0_const"
        MD.append("| %s | %.2f | %s |" % (INST[i], days(c, p0, "mean_active").mean(), " / ".join("%.2f" % q for q in np.percentile(vp, [10, 25, 50, 75, 90]))))
    MD.append("")
    RES["theta"] = dict(s_star=SS, near=R, overlap=ov, verdict=v)


def qcurve():
    qs = [0.0, 0.25, 0.5, 0.75, 1.0]
    names = {0.0: ["S1_M2_q0.0_kfix"] + ["S1r%d_M2_q0.0" % r for r in (1, 2, 3)], 1.0: ["%s_M2" % s for s in S]}
    for q in (0.25, 0.5, 0.75):
        names[q] = ["S1_M2_q%s_kfix" % q] + ["S1r%d_M2_q%s" % (r, q) for r in (1, 2, 3)]
    C = {q: [load(n) for n in names[q]] for q in qs}
    MD.extend(["## 2. 退出摩擦 q（P1-c，κ̄ 固定 1.6032）", "", "G = (b) − 常数解 的利润增益（元，20 个测试日配对）。", ""])
    st = effect_table("G(q)", [("q = %g" % q, [ci(G(c)) for c in C[q]], [noise(c) for c in C[q]]) for q in qs])
    diff = effect_table("差值", [("G(0) − G(0.25)", [ci(G(a) - G(b)) for a, b in zip(C[0.0], C[0.25])], [max(noise(a), noise(b)) for a, b in zip(C[0.0], C[0.25])])])["G(0) − G(0.25)"]
    mono = [all(G(C[a][i]).mean() >= G(C[b][i]).mean() for a, b in zip(qs, qs[1:])) for i in range(4)]
    n_ci = sum(x[0] > x[1] for x in diff["effects"])
    ok = sum(mono[i] and diff["effects"][i][0] > diff["effects"][i][1] for i in range(4))
    v = "退出摩擦效应集中在 q 接近 0。" if ok >= 3 else "不满足预定判据（单调不增 %d/4，G(0) − G(0.25) 的 CI > 0 %d/4），不写“集中在 q 接近 0”。" % (sum(mono), n_ci)
    MD.extend(["- G 随 q 单调不增：%s（%d/4）。" % (", ".join("是" if m else "否" for m in mono), sum(mono)), "- **判定**（单调且差值 CI > 0 的实例 %d/4；其中差值超过搜索噪声 %d/4）：%s" % (ok, diff["n_robust"], v)])
    rc = load("S1_M2_q0.0_dk3.7")
    MD.extend(["- q = 0 的增益（种子 0）：主口径（κ̄ = 1.6032）%s；重标定口径（κ̄ = %.3f）%s。两者 κ̄ 不同，不是同一个对照。" % (e(ci(G(C[0.0][0]))), rc["config"]["driver_kappa_mean"], e(ci(G(rc)))),
               "", "P0（只定价）下的平均在线车数：", "", "| q | " + " | ".join(INST) + " |", "|---|---|---|---|---|"])
    for q in qs:
        MD.append("| %g | %s |" % (q, " | ".join("%.2f" % days(c, "P0_price4" if c["P0_choice"] == "price4" else "P0_const", "mean_active").mean() for c in C[q])))
    MD.append("")
    RES["q"] = dict(table=st, diff=diff, monotone=mono, verdict=v)
    return C


def inertia(C):
    A = {(3.7, 0): C[0.0], (3.7, 1): C[1.0],
         (0, 0): [load("S1_M2_q0.0_dk0.0_kfix")] + [load("S1r%d_M2_q0.0_dk0.0" % r) for r in (1, 2, 3)],
         (0, 1): [load("S1_M2_q1.0_dk0.0_kfix")] + [load("S1r%d_M2_q1.0_dk0.0" % r) for r in (1, 2, 3)]}
    MD.extend(["## 3. 惯性 × 退出摩擦（P2-a，2 × 2，κ̄ 固定 1.6032）", ""])
    st = effect_table("G(Δκ, q)", [("G(%g, %d)" % k, [ci(G(c)) for c in A[k]], [noise(c) for c in A[k]]) for k in A])
    mx = lambda keys, i: max(noise(A[k][i]) for k in keys)
    rows = [("惯性主效应, q = 0", [ci(G(A[(3.7, 0)][i]) - G(A[(0, 0)][i])) for i in range(4)], [mx([(3.7, 0), (0, 0)], i) for i in range(4)]),
            ("惯性主效应, q = 1", [ci(G(A[(3.7, 1)][i]) - G(A[(0, 1)][i])) for i in range(4)], [mx([(3.7, 1), (0, 1)], i) for i in range(4)]),
            ("交互 I", [ci((G(A[(3.7, 0)][i]) - G(A[(3.7, 1)][i])) - (G(A[(0, 0)][i]) - G(A[(0, 1)][i]))) for i in range(4)], [mx(list(A), i) for i in range(4)])]
    eff = effect_table("效应", rows)
    I = eff["交互 I"]
    v = ("惯性放大退出摩擦对分时价值的影响。" if I["n_sig"] >= 3 and I["sign"] > 0 else
         "惯性缩小退出摩擦对分时价值的影响（I 稳定为负）。" if I["n_sig"] >= 3 else "在当前参数下，未检测到惯性与退出摩擦的交互。")
    MD.extend(["**判定**（I 同号且 CI 不含 0 的实例 %d/4，其中超过搜索噪声 %d/4）：%s" % (I["n_sig"], I["n_robust"], v), ""])
    RES["inertia"] = dict(G=st, effects=eff, verdict=v)


def decomp():
    MD.extend(["## 4. 价格 / 分成分解（P1-d，Shapley）", "", "A 常数价 + 常数分成；B 四时段价 + 常数分成；C 常数价 + 四时段分成；D 四时段价 + 四时段分成。同一批 20 个测试日，单位元。", ""])
    out = {}
    conds = [("基准 (q = 1)", ["%s_M2" % s for s in S]), ("q = 0", ["S1_M2_q0.0_kfix"] + ["S1r%d_M2_q0.0" % r for r in (1, 2, 3)])]
    keys = [("B_minus_A", "B − A"), ("C_minus_A", "C − A"), ("D_minus_B", "D − B"), ("D_minus_C", "D − C"), ("interaction", "D − B − C + A"), ("V_price", "V_价格"), ("V_share", "V_分成"),
            ("V_share_minus_V_price", "V_分成 − V_价格"), ("D_minus_A", "D − A")]
    daily = {}
    for label, names in conds:
        X = [json.loads((DEC / (n + "_decomp.json")).read_text()) for n in names]
        P = [{"A": np.array(x["A"]["days"]["profit"]), "D": np.array(x["D"]["days"]["profit"]), "B": np.array(x["modes"]["B"]["days"]["profit"]), "C": np.array(x["modes"]["C"]["days"]["profit"])} for x in X]
        f = dict(B_minus_A=lambda p: p["B"] - p["A"], C_minus_A=lambda p: p["C"] - p["A"], D_minus_B=lambda p: p["D"] - p["B"], D_minus_C=lambda p: p["D"] - p["C"],
                 interaction=lambda p: p["D"] - p["B"] - p["C"] + p["A"], V_price=lambda p: (p["B"] - p["A"] + p["D"] - p["C"]) / 2, V_share=lambda p: (p["C"] - p["A"] + p["D"] - p["B"]) / 2,
                 V_share_minus_V_price=lambda p: (p["C"] - p["A"] + p["D"] - p["B"]) / 2 - (p["B"] - p["A"] + p["D"] - p["C"]) / 2, D_minus_A=lambda p: p["D"] - p["A"])
        for p in P: assert np.allclose(f["V_price"](p) + f["V_share"](p), f["D_minus_A"](p))
        cand = lambda x, m: [c["test_profit"] for c in x["modes"][m]["candidates"] if c["kind"] == "search"]
        rg = [{m: float(max(cand(x, m)) - min(cand(x, m))) for m in "BC"} for x in X]
        nz = [max(rg[i]["B"], rg[i]["C"], noise(load(names[i]))) for i in range(4)]
        MD.extend(["### %s" % label, ""])
        st = effect_table("指标", [(lab, [ci(f[k](p)) for p in P], nz) for k, lab in keys])
        d = st["V_分成 − V_价格"]
        v = ("分时价值主要来自%s。" % ("分成" if d["sign"] > 0 else "价格")) if d["n_sig"] >= 3 else "V_分成 − V_价格 不稳定（同号且 CI 不含 0 的实例 %d/4），不写“主要来自某一项”。" % d["n_sig"]
        MD.append("- **判定**：%s（V_分成 − V_价格 超过搜索噪声的实例 %d/4。）" % (v, d["n_robust"]))
        bad = ["%s 实例 %s：%+.0f（3 次搜索极差 %.0f）" % (m, INST[i], (P[i][m] - P[i]["A"]).mean(), rg[i][m]) for i in range(4) for m in "BC" if (P[i][m] - P[i]["A"]).mean() < 0]
        MD.append("- 测试日上劣于 A 的情况：%s。" % ("；".join(bad) if bad else "无"))
        worse = ["%s %.0f" % (INST[i], x["modes"]["C"]["search_profit_pooled"] - x["D_search_profit_pooled"]) for i, x in enumerate(X) if x["modes"]["C"]["search_profit_pooled"] > x["D_search_profit_pooled"]]
        worse_b = ["%s %.0f" % (INST[i], x["modes"]["B"]["search_profit_pooled"] - x["D_search_profit_pooled"]) for i, x in enumerate(X) if x["modes"]["B"]["search_profit_pooled"] > x["D_search_profit_pooled"]]
        MD.append("- 搜索日上 C 优于 D（D 包含 C，出现即说明 D 的搜索不充分）：%s；B 优于 D：%s。" % ("，".join(worse) or "无", "，".join(worse_b) or "无"))
        MD.append("- 恒等式：V_分成 − V_价格 = C − B，与 D 无关。")
        MD.append("- 数值核对 V_价格 + V_分成 = D − A：通过。(b) 在平台上复现：%d/4。" % sum(bool(x["source_reproduced"]) for x in X))
        MD.extend(["", "所选解（分成按四时段）：", "", "| 实例 | A (p, s) | B 价格 / 分成 | C 价格 / 分成 | D 分成 |", "|---|---|---|---|---|"])
        for i, x in enumerate(X):
            MD.append("| %s | (%.3f, %.3f) | %s / %.3f | %.3f / %s | %s |" % (INST[i], x["A"]["price"][0], x["A"]["share"][0], np.round(x["modes"]["B"]["price"], 2).tolist(), x["modes"]["B"]["share"][0],
                                                                        x["modes"]["C"]["price"][0], np.round(x["modes"]["C"]["share"], 3).tolist(), np.round(x["D"]["share"], 3).tolist()))
        MD.append("")
        out[label] = dict(table=st, verdict=v); daily[label] = ([f["D_minus_B"](p) for p in P], nz)
    MD.extend(["### 对 q = 0 结果的限定", "",
               "q = 0 的 (b) 解（本节的 D，也是第 2、3 节 q = 0 的增益所用的解）在 4 个实例上都不如 C，搜索日和测试日都是如此。因此：",
               "- q = 0 的 G = D − A 是**下界**，D − B 也是下界；本节 q = 0 的 D − C < 0 和 V_价格 < 0 是 D 搜索不足造成的，不能解读为“价格分时有负价值”。",
               "- “分时价值主要来自分成”（V_分成 − V_价格 = C − B）不受影响。",
               "- 第 2 节的 G(0) − G(0.25) 和第 3 节的交互 I 使用了 G(3.7, 0)；它偏低会使这两项偏保守，但 Δκ = 0 的 q = 0 格（G(0,0)）和其他 q 值的 (b) 解是否同样偏低，本轮没有检验。",
               "- 修正办法（未做，需要补交作业）：以 C 的解为起点重跑 q = 0 的 (b) 搜索。", ""])
    MD.extend(["### 退出摩擦是否放大分成分时的价值", ""])
    a, b = daily["基准 (q = 1)"], daily["q = 0"]
    st = effect_table("指标", [("(D − B)[q=0] − (D − B)[基准]", [ci(y - x) for x, y in zip(a[0], b[0])], [max(m, n) for m, n in zip(a[1], b[1])])])
    RES["decomp"] = out; RES["decomp_q_amplification"] = st


def nyc():
    MD.extend(["## 5. NYC 30 区供给参数敏感性检验（P2-b，10 个测试日）", ""])
    cells = [("基线 sb30_M2", "sb30_M2"), ("θ_d × 0.5", "sb30_M2_thd"), ("离散度 × 0.5", "sb30_M2_c05")]
    if not (load(cells[1][1]) or load(cells[2][1])):
        MD.extend(["结果未取回。", ""]); return
    MD.extend(["| 项目 | " + " | ".join(c[0] for c in cells) + " |", "|---|---|---|---|"])
    rows, info = {}, {}
    for lab, n in cells:
        c, nr = load(n), load(n, "_near")
        if not c:
            continue
        p0 = "P0_price4" if c["P0_choice"] == "price4" else "P0_const"; r = {"κ̄": "%.4f" % c["config"]["driver_kappa_mean"], "θ_d": "%.4f" % c["config"]["beta_driver"]}
        for k, name in ((p0, "P0"), ("const", "常数解"), ("b", "(b)")):
            r[name + " 在线车数"] = "%.1f" % days(c, k, "mean_active").mean(); r[name + " 司机时薪"] = "%.2f" % days(c, k, "driver_hourly").mean(); r[name + " 利润"] = "%.0f" % days(c, k).mean()
        s = float(np.ravel(c["const"]["share"])[0]); iv = near(n)
        r["s\\*"] = "%.3f" % s; r["p\\*"] = "%.3f" % float(np.ravel(c["const"]["price"])[0]); r["近优区间"] = rng(iv) if iv else "-"
        r["常数解 − P0 利润"] = e(ci(days(c, "const") - days(c, p0))); r["(b) − 常数解 利润"] = e(ci(G(c))); r["搜索噪声"] = "%.0f" % noise(c)
        if nr:
            lo, hi = min(nr["points"], key=lambda p: p["share"]), max(nr["points"], key=lambda p: p["share"])
            m = lambda p, k: float(np.mean(p["days"][k]))
            arc = lambda x0, x1: (x1 - x0) / ((x0 + x1) / 2)
            dA = arc(m(lo, "mean_active"), m(hi, "mean_active"))
            r["在线对时薪的弧弹性"] = "%.3f" % (dA / arc(m(lo, "driver_hourly"), m(hi, "driver_hourly"))); r["在线对分成的弧弹性"] = "%.3f" % (dA / arc(lo["share"], hi["share"]))
            r["弹性所用分成两端"] = "%.3f – %.3f" % (lo["share"], hi["share"])
        rows[lab] = r; info[n] = dict(s_star=s, near=iv, **r)
    for k in next(iter(rows.values())):
        MD.append("| %s | %s |" % (k, " | ".join(rows.get(lab, {}).get(k, "-") for lab, _ in cells)))
    MD.append("")
    have = [info[n] for _, n in cells[1:] if n in info]
    if len(have) == 2:
        ss = [h["s_star"] for h in have]
        if max(ss) >= 0.30: v = "最优分成对该参数敏感，基准结果依赖短期供给标定。"
        elif max(ss) <= 0.20: v = "在这两项供给参数变化下，最优分成仍然很低。"
        else: v = "两格 s\\* 介于 0.20 与 0.30 之间，预定的两条判定都不适用，只报告数值。"
        MD.extend(["**判定**（相对基准 s\\* = 0.125：%s）：%s" % ("；".join("%s %+.3f" % (cells[i + 1][0], s - 0.125) for i, s in enumerate(ss)), v), ""])
        info["verdict"] = v
    MD.extend(["外部对照：数据的长期弹性 0.468 [0.274, 0.596] 是稳态在线比例对时薪的弹性（小时级风险模型），与这里的均衡弧弹性口径不同；任务书中的 0.07–0.18 来源待核。", ""])
    RES["nyc"] = info


def main():
    MD.extend(["# 第二十轮汇总：小场景单因素补强、价格 / 分成分解、NYC 供给参数敏感性", "",
               "生成：`tools/t20_summary.py`。统计层级与判定规则见 `platform/plans/R20_PLAN.md` 第 4 节。“≥3/4 同号”是预先写定的稳健性筛选标准，不等于统计显著性。区间是实例内测试日配对差的 95% t 区间，4 个实例不合并。", "",
               "相关文件：`artifacts/v2_runs/r20/cell_registry.csv`、`artifacts/v2_runs/r20/dispersion_welfare.md`（第 0 节：S1c05 的 κ̄ 标定做过，不补做）。", ""])
    theta(); inertia(qcurve()); decomp(); nyc()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "t20_summary.md").write_text("\n".join(MD) + "\n"); (OUT / "t20_summary.json").write_text(json.dumps(RES, indent=1, default=float))
    print("\n".join(MD))


if __name__ == "__main__":
    main()
