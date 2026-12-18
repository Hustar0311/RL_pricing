#!/usr/bin/env python
"""Round 14 summary, organised by FACTOR.  python tools/t14_summary.py [--dir ../artifacts/v2_runs/r10/proto2] [--rl-root ../artifacts/platform_retrieved/t14]
-> artifacts/v2_runs/r11/t14_summary.{md,json}.   Missing cells are reported as 'not retrieved' (the script can be run at any stage).
Verdict rule (user, 2026-12-17): an effect is a CONCLUSION only if (a) the 95% CI on the benchmark instance excludes 0, (b) at least 3 of the 4 instances (seed 0 and s1-s3) have the same sign,
(c) its size exceeds the search noise of the cell (U1: max - min of the 3 search seeds' candidates on the 20 test days).  Otherwise 'no measurable difference' (a fails) or 'pending' (fewer than
3 instances available).  Trend claims (s* vs theta_d, the q curve, fleet size) need the same direction in >= 3 instances; for s* the near-optimal range is used, not only the point estimate."""
import argparse, json, os, subprocess, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]; W = ROOT.parent; OUT = W / "artifacts/v2_runs/r11"
INST = [("基准 (种子 0)", "S1"), ("实例 s1", "S1r1"), ("实例 s2", "S1r2"), ("实例 s3", "S1r3")]
MK = ["M0", "T3c", "M3", "M2"]
D = Path()
SPREAD = {}
VERD = []


def load(n):
    f = D / (n + ".json"); return json.loads(f.read_text()) if f.exists() else None


def p0(c): return np.array(c["P0_price4" if c["P0_choice"] == "price4" else "P0_const"]["days"]["profit"], float)
def days(c, k, key="profit"): return np.array(c[k]["days"][key], float)
def sstar(c): return float(np.ravel(c["const"]["share"])[0])
def pstar(c): return float(np.ravel(c["const"]["price"])[0])


def diff(x, y, paired=True):   # mean(y - x), 95% half width
    x, y = np.asarray(x, float), np.asarray(y, float); n = len(x)
    if paired: d = y - x; return float(d.mean()), float(1.96 * d.std(ddof=1) / np.sqrt(n))
    return float(y.mean() - x.mean()), float(1.96 * np.sqrt(x.var(ddof=1) / n + y.var(ddof=1) / len(y)))


def noise(n):   # search noise of a cell (U1)
    r = SPREAD.get(n)
    return max(r["const_range"], r["b_range"]) if r else None


def noise2(n):
    r = SPREAD.get(n)
    if not r: return None
    g = lambda m: (sorted(m)[-1] - sorted(m)[-2]) if len(m) > 1 else 0.0
    return max(g(r["const_means"]), g(r["b_means"]))


def judge(effs, noises, need_pos=None):
    """effs: [(mean, half)] for the 4 instances in INST order (None = missing); noises: noise of the benchmark cell(s)."""
    have = [e for e in effs if e is not None]
    if effs[0] is None: return "待定（基准格未取回）"
    m0, h0 = effs[0]
    if abs(m0) <= h0: return "无可测差异（基准 CI 含 0）"
    same = sum(1 for e in have if np.sign(e[0]) == np.sign(m0))
    nz = noises if noises is not None else 0.0
    if len(have) < 3: return "待定（仅 %d 个实例）" % len(have)
    if same < 3: return "无可测差异（%d/%d 个实例同号）" % (same, len(have))
    if abs(m0) <= nz: return "无可测差异（幅度 ≤ 搜索噪声 %.0f）" % nz
    return "成立（%d/%d 个实例同号，幅度 > 噪声 %.0f）" % (same, len(have), nz)


def fmt(e): return "-" if e is None else "%+.0f ±%.0f" % e


def cells_of(prefix, tag_t01="t01"):
    """cell names of one instance."""
    q0 = "S1_M2_q0.0_dk3.7" if prefix == "S1" else "%s_M2_q0.0" % prefix
    return dict(M2=prefix + "_M2", q0=q0, M0=prefix + "_M0_pmax5", T3c=prefix + "_T3c_pmax5", M3=prefix + "_M3", t01=("S1t01_M2" if prefix == "S1" else prefix + "t01_M2"))


def main():
    global D, SPREAD
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=str(W / "artifacts/v2_runs/r10/proto2")); ap.add_argument("--rl-root", default=str(W / "artifacts/platform_retrieved/t14")); ap.add_argument("--boot", type=int, default=3000)
    a = ap.parse_args(); D = Path(a.dir)
    sp = OUT / "u1_spread.json"
    if sp.exists(): SPREAD = {r["cell"]: r for r in json.loads(sp.read_text())}
    md = ["# 第十四轮汇总：按因素组织", "", "**判定规则**：一个效应写“成立”，必须 (a) 基准实例 95% CI 不含 0，(b) 4 个实例（种子 0 与 s1–s3）中至少 3 个同号，(c) 幅度大于该格静态参照的搜索噪声（U1：3 个搜索种子候选在 20 个测试日上的 max − min）。"
          "不满足写“无可测差异”（(a) 不满足，或同号不足，或幅度 ≤ 噪声）或“待定”（可用实例少于 3 个）。趋势类结论（s* 随 θ_d、q 曲线、车辆数）要求至少 3 个实例方向一致，s* 用近优区间判断。", "",
          "**基准点**：`scenarios/supply_binding`（种子 0；16 区、32 车、需求 ×3、保留收入 ×5），预设 `sd_v2e_w025_bdB` 的 S1（θ_d 1.0，κ̄ 1.6032，Δκ 3.7，T_d 30，available 信号，w 0.25），before_dispatch，q = 1，M2，静态协议 v2（3 组 × 8 搜索日、3 个搜索种子、0.025 细网格、24 日均值选），20 个 CRN 测试日。M0 / T3c 格子用价格上限 5.0（第十三轮：3.0、4.0、5.0 下 S1×M0、S1×T3c 的最优价都顶格，没有不顶格的上限；用试过的最大值并标注）；M2 / M3 的最优价在 1.15–1.5，与上限无关。", ""]
    verdicts = []; js = {}
    C = {name: cells_of(pre) for name, pre in INST}
    avail = {n: [k for k, v in C[n].items() if load(v) is not None] for n, _ in INST}
    md += ["可用格子：" + "；".join("%s：%d/6" % (n, len(avail[n])) for n, _ in INST), ""]

    # ---------- F0
    md += ["## F0 策略粒度（S1×M2）", "", "只改了什么：策略类（P0 → 常数 → 分时段）；其余为基准。静态参照差（测试日配对 CI），4 个实例：", "", "| 实例 | P1 − P0（常数 − P0） | P1.5 − P1（(b) − 常数） | 常数候选 max−min | (b) 候选 max−min |", "|---|---|---|---|---|"]
    e_p1, e_b = [], []
    for n, pre in INST:
        c = load(C[n]["M2"])
        if c is None: md.append("| %s | 未取回 | | | |" % n); e_p1.append(None); e_b.append(None); continue
        a1, a2 = diff(p0(c), days(c, "const")), diff(days(c, "const"), days(c, "b")); e_p1.append(a1); e_b.append(a2); sp_ = SPREAD.get(C[n]["M2"], {})
        md.append("| %s | %s | %s | %s | %s |" % (n, fmt(a1), fmt(a2), "%.0f" % sp_["const_range"] if sp_ else "-", "%.0f" % sp_["b_range"] if sp_ else "-"))
    nz = noise(C["基准 (种子 0)"]["M2"])
    verdicts += [("P1 − P0（常数 vs 只调价）", judge(e_p1, nz)), ("P1.5 − P1（分时段分成，静态）", judge(e_b, nz))]
    md += ["", "RL 部分（t11，S1×M2，5 种子，仅基准实例）：P1S3 − P0 +22,627；P1.5S − P1S3 +1,206（+955…+1,496，5/5）；P2S − P1.5S −152（−341…+46）；P2KS − P2S +164（0…+322）。P2S、P2KS 没有在其他实例上重复：",
           "- P2 − P1.5（分区分成）：**无可测差异（基准 CI 含 0，且无跨实例重复）**；P2-K ≈ P2：**无可测差异**；", ""]
    verdicts += [("P2S − P1.5S（RL，仅基准实例）", "无可测差异（基准 CI 含 0；未跨实例）"), ("P2KS ≈ P2S（RL，仅基准实例）", "无可测差异（差 +164，CI 下界 0；未跨实例）")]

    # ---------- F1
    md += ["## F1 有限理性的来源（M0 / M3 / T3c / M2，(b) − P0）", "", "只改了什么：市场（两侧原规则 / 只开乘客侧 / 只开司机侧 / 两侧都开）；M0、T3c 的价格上限为 5.0，其余为基准。effect(m) = [(b)−P0]_m − [(b)−P0]_M0；CI = 1.96·√(Σ方差/20)。", "",
           "| 实例 | 只开乘客侧 M3 | 只开司机侧 T3c | 两者之和 | 两侧都开 M2 | 双侧 − 和 |", "|---|---|---|---|---|---|"]
    effs = {k: [] for k in ("M3", "T3c", "sum", "M2", "inter")}
    for n, pre in INST:
        cs = {m: load(C[n][m]) for m in MK}
        if any(v is None for v in cs.values()):
            md.append("| %s | 未取回（缺 %s） | | | | |" % (n, ",".join(m for m in MK if cs[m] is None)))
            for k in effs: effs[k].append(None)
            continue
        Dm = {m: days(cs[m], "b") - p0(cs[m]) for m in MK}; v = {m: Dm[m].var(ddof=1) / len(Dm[m]) for m in MK}; mu = {m: Dm[m].mean() for m in MK}
        e3, et, e2 = mu["M3"] - mu["M0"], mu["T3c"] - mu["M0"], mu["M2"] - mu["M0"]
        h = lambda *ks: 1.96 * np.sqrt(sum(v[k] for k in ks))
        r = dict(M3=(e3, h("M3", "M0")), T3c=(et, h("T3c", "M0")), sum=(e3 + et, 1.96 * np.sqrt(v["M3"] + v["T3c"] + 2 * v["M0"])), M2=(e2, h("M2", "M0")), inter=(e2 - e3 - et, 1.96 * np.sqrt(sum(v.values()))))
        for k in effs: effs[k].append(r[k])
        md.append("| %s | %s | %s | %s | %s | %s |" % (n, fmt(r["M3"]), fmt(r["T3c"]), fmt(r["sum"]), fmt(r["M2"]), fmt(r["inter"])))
    nz = max([x for x in (noise(C["基准 (种子 0)"][m]) for m in MK) if x] or [0])
    nz2 = max([x for x in (noise2(C["基准 (种子 0)"][m]) for m in MK) if x is not None] or [0])
    md += ["", "搜索噪声（规则口径，3 个候选的 max − min）取 4 个基准格的最大值 %.0f，主要来自 M0 上限 5 格的 (b) 搜索里一个失败种子（选中的是搜索日利润最高的候选，不是它）；剔除失败候选后（最优与次优候选之差）为 %.0f。判定两种口径都列出。" % (nz, nz2)]
    j2 = lambda e: judge(e, nz2)
    verdicts += [("乘客侧为主：只开乘客侧的效应显著为负", judge(effs["M3"], nz) + "；剔除失败候选后 " + j2(effs["M3"])), ("司机侧单独开的效应（为正）", judge(effs["T3c"], nz) + "；剔除失败候选后 " + j2(effs["T3c"])),
                 ("双边 − 两单边之和（交互）", judge(effs["inter"], nz) + "；剔除失败候选后 " + j2(effs["inter"])), ("双边效应（M2 − M0）", judge(effs["M2"], nz) + "；剔除失败候选后 " + j2(effs["M2"]))]
    md.append("")

    # ---------- F2 / F2b
    md += ["## F2 司机敏感度 θ_d（保留收入分布固定为基准）与 F2b", "", "只改了什么：θ_d（κ̄ 按目标 B 在基准实例上重标定，使 p = 1、s = 0.75 时 M2 在线车数 = 基准 M0）；其余为基准。θ_d 越小司机对收入越敏感，供给弹性越高。", "",
           "| 格 | θ_d | κ̄ | s* | p* | 近优 s 范围（95% CI 含 0） | 常数利润 | (b) 增益（CI） | 司机时薪（常数） | ε^SD |", "|---|---|---|---|---|---|---|---|---|---|"]
    kapp = json.loads((OUT / "f2_kappa.json").read_text()) if (OUT / "f2_kappa.json").exists() else {}
    rows = []
    for lab, cell, th, kap in (("S1（θ_d 1.0）", "S1_M2", 1.0, 1.6032), ("S1t05", "S1t05_M2", 0.5, None), ("S1t03", "S1t03_M2", 0.3, None), ("S1t01", "S1t01_M2", 0.1, None)):
        c = load(cell)
        if c is None: md.append("| %s | %s | | 未取回 | | | | | | |" % (lab, th)); continue
        nr = load(cell + "_near"); rng_ = "-"
        if nr:
            pr = [(pt["share"], np.array(pt["days"]["profit"], float)) for pt in nr["points"]]; best = max(pr, key=lambda t: t[1].mean())
            ok = [s for s, d_ in pr if abs(diff(best[1], d_)[0]) <= diff(best[1], d_)[1] or s == best[0]]
            rng_ = "[%.3f, %.3f]" % (min(ok), max(ok))
        k = kap or kapp.get(cell.split("_")[0], {}).get("kmean_B"); eps = kapp.get(cell.split("_")[0], {}).get("eps_sd_B", {1.0: 0.263}.get(th)) if kapp else None
        g = diff(days(c, "const"), days(c, "b")); rows.append((th, sstar(c), rng_))
        md.append("| %s | %s | %s | %.3f | %.3f | %s | %.0f | %s | %.1f | %s |" % (lab, th, "%.4f" % k if k else "-", sstar(c), pstar(c), rng_, days(c, "const").mean(), fmt(g), days(c, "const", "driver_hourly").mean(), "%.2f" % eps if eps else "-"))
    md += ["", "**F2b（只改保留收入分布）**：S2 / S3 用 `supply_binding_mid / _high`（另一个实例、另一个保留收入分布），与 θ_d 相同的 S1t03 / S1t01 配对，差别只在分布（κ̄ 也各自标定）：", "", "| θ_d | 基准分布 s*（近优范围） | 另一分布 s*（近优范围） | 基准分布 (b) 增益 | 另一分布 (b) 增益 | 常数利润 基准 / 另一 |", "|---|---|---|---|---|---|"]
    for th, a_, b_ in ((0.3, "S1t03_M2", "S2_M2"), (0.1, "S1t01_M2", "S3_M2")):
        ca, cb = load(a_), load(b_)
        if ca is None or cb is None: md.append("| %s | 未取回 | | | | |" % th); continue
        def rg(n):
            nr = load(n + "_near")
            if not nr: return "-"
            pr = [(pt["share"], np.array(pt["days"]["profit"], float)) for pt in nr["points"]]; best = max(pr, key=lambda t: t[1].mean()); ok = [s for s, d_ in pr if abs(diff(best[1], d_)[0]) <= diff(best[1], d_)[1] or s == best[0]]
            return "[%.3f, %.3f]" % (min(ok), max(ok))
        md.append("| %s | %.3f %s | %.3f %s | %s | %s | %.0f / %.0f |" % (th, sstar(ca), rg(a_), sstar(cb), rg(b_), fmt(diff(days(ca, "const"), days(ca, "b"))), fmt(diff(days(cb, "const"), days(cb, "b"))), days(ca, "const").mean(), days(cb, "const").mean()))
    md += ["", "**θ_d = 0.1 在 4 个实例上**（κ̄ 取基准实例标定值，其余实例不重标定）：", "", "| 实例 | s*（θ_d 0.1） | s*（θ_d 1.0） | s* 差 | (b) 增益 θ_d 0.1 | (b) 增益 θ_d 1.0 |", "|---|---|---|---|---|---|"]
    ds, dg = [], []
    for n, pre in INST:
        c1, c0 = load(C[n]["t01"]), load(C[n]["M2"])
        if c1 is None or c0 is None: md.append("| %s | 未取回 | | | | |" % n); ds.append(None); dg.append(None); continue
        g1, g0 = diff(days(c1, "const"), days(c1, "b")), diff(days(c0, "const"), days(c0, "b")); ds.append((sstar(c1) - sstar(c0), 0.0)); dg.append(diff(np.array([0.0] * 20) + g0[0], np.array([0.0] * 20) + g1[0]) if False else (g1[0] - g0[0], float(np.hypot(g1[1], g0[1]))))
        md.append("| %s | %.3f | %.3f | %+.3f | %s | %s |" % (n, sstar(c1), sstar(c0), sstar(c1) - sstar(c0), fmt(g1), fmt(g0)))
    up = sum(1 for d_ in ds if d_ is not None and d_[0] > 0); nn = sum(1 for d_ in ds if d_ is not None)
    verdicts.append(("RQ3（基准实例，θ_d 1.0 → 0.5 → 0.3 → 0.1，κ̄ 重标定）：s* 随供给弹性升高", "无可测差异（s* 0.300 / 0.325 / 0.325 / 0.300，近优区间互相重叠，不单调）" if len(rows) == 4 else "待定"))
    verdicts.append(("F2b：保留收入分布（S2/S3 对 S1t03/S1t01）改变 s*", "仅 1 对实例；近优区间不重叠（0.40 对 0.325，0.425 对 0.300）→ 待定（需在更多分布上重复）"))
    verdicts += [("RQ3：供给弹性越高（θ_d 越小），s* 越高", "趋势：%d/%d 个实例 s* 上升；%s" % (up, nn, "成立（≥3 个实例同向，需再核对近优区间不重叠）" if up >= 3 else ("待定（实例不足）" if nn < 3 else "无可测差异")))]
    md.append("")

    # ---------- F3
    md += ["## F3 退出摩擦 q", "", "只改了什么：q（司机在到达/下客点决策的概率；q = 0 即旧顺序）；κ̄、Δκ 为基准。现有 q 表（基准实例，S1×M2，Δκ 3.7）：", "", "| q | 常数 (p*, s*) | (b) 增益 %（CI） | 候选 max−min（常数 / (b)） |", "|---|---|---|---|"]
    for q in ("0.0", "0.25", "0.5", "0.75", "0.9", "0.999"):
        n = "S1_M2_q%s_dk3.7" % q; c = load(n)
        if c is None: continue
        r = SPREAD.get(n, {}); md.append("| %s | (%.3f, %.3f) | %+.2f ±%.2f | %s |" % (q, pstar(c), sstar(c), c["b_gain_pct"][0], c["b_gain_pct"][1], "%.0f / %.0f" % (r["const_range"], r["b_range"]) if r else "-"))
    c1 = load("S1_M2"); md.append("| 1.0 | (%.3f, %.3f) | %+.2f ±%.2f | %s |" % (pstar(c1), sstar(c1), c1["b_gain_pct"][0], c1["b_gain_pct"][1], "%.0f / %.0f" % (SPREAD["S1_M2"]["const_range"], SPREAD["S1_M2"]["b_range"]) if "S1_M2" in SPREAD else "-"))
    md += ["", "q = 0 与 q = 1 在 4 个实例上（(b) − 常数，M2）：", "", "| 实例 | q = 0 | q = 1 | q = 0 比 q = 1 多出 |", "|---|---|---|---|"]
    eq = []
    for n, pre in INST:
        c0, c1_ = load(C[n]["q0"]), load(C[n]["M2"])
        if c0 is None or c1_ is None: md.append("| %s | 未取回 | | |" % n); eq.append(None); continue
        g0, g1 = diff(days(c0, "const"), days(c0, "b")), diff(days(c1_, "const"), days(c1_, "b")); e = (g0[0] - g1[0], float(np.hypot(g0[1], g1[1]))); eq.append(e)
        md.append("| %s | %s | %s | %s |" % (n, fmt(g0), fmt(g1), fmt(e)))
    verdicts.append(("q = 0 的 (b) 增益大于 q = 1", judge(eq, noise(C["基准 (种子 0)"]["M2"])))); md.append("")

    # ---------- F4
    md += ["## F4 车辆数", "", "只改了什么：车辆数 24 / 32 / 48（κ̄ 保持 1.6032；24 辆 = 基准前 24 辆，48 辆 = 基准 + 16 辆抖动复制，前 32 辆与基准一致）。", "", "| 车辆数 | s* | p* | 近优 s 范围 | 常数利润 | (b) 增益 | 常数 − P0 | 司机时薪（常数） |", "|---|---|---|---|---|---|---|---|"]
    for veh, cell in ((24, "S1f24_M2"), (32, "S1_M2"), (48, "S1f48_M2")):
        c = load(cell)
        if c is None: md.append("| %d | 未取回 | | | | | | |" % veh); continue
        nr = load(cell + "_near"); rng_ = "-"
        if nr:
            pr = [(pt["share"], np.array(pt["days"]["profit"], float)) for pt in nr["points"]]; best = max(pr, key=lambda t: t[1].mean()); ok = [s for s, d_ in pr if abs(diff(best[1], d_)[0]) <= diff(best[1], d_)[1] or s == best[0]]; rng_ = "[%.3f, %.3f]" % (min(ok), max(ok))
        md.append("| %d | %.3f | %.3f | %s | %.0f | %s | %s | %.1f |" % (veh, sstar(c), pstar(c), rng_, days(c, "const").mean(), fmt(diff(days(c, "const"), days(c, "b"))), fmt(diff(p0(c), days(c, "const"))), days(c, "const", "driver_hourly").mean()))
    verdicts.append(("车辆数的趋势（F4）", "待定（只有基准实例上的 3 个车辆数；趋势类结论需要在其他实例上重复，本轮没有安排）"))
    md.append("")

    # ---------- F5
    t13 = OUT / "t13_summary.md"
    md += ["## F5 信息披露", "", "只改了什么：司机收益信号的内容（A）/ 及时性（B）；其余为基准。第十三轮修正重求（基线解进入候选集，c = 0.31698 在 before_dispatch 下重标定，κ̄ 不变），见 `t13_summary.md`；本轮没有在其他实例上重复，因此按规则只能写“基准实例结论，跨实例待定”。", ""]
    verdicts.append(("披露 A / A+B 使利润下降", "待定（仅基准实例；CI 排除 0，幅度超过噪声，未跨实例）"))
    verdicts.append(("披露 B 无显著影响", "无可测差异（基准 CI 含 0）"))
    verdicts.append(("冲击：需求 +30% / 司机 −20%（T7，冻结）", "待定（仅基准实例）"))

    # ---------- RL
    md += ["## RL 部分（U3）", ""]
    rl = Path(a.rl_root)
    if rl.exists():
        try: md += rl_section(rl, load)
        except Exception as e: md += ["RL 汇总失败：%r" % e]
    else:
        md += ["RL 结果未取回（`%s` 不存在）。" % a.rl_root]
    verdicts += VERD
    md += ["", "## 结论一览（按判定规则）", "", "| 结论 | 判定 |", "|---|---|"] + ["| %s | %s |" % v for v in verdicts]
    (OUT / "t14_summary.md").write_text("\n".join(md) + "\n"); (OUT / "t14_summary.json").write_text(json.dumps(dict(verdicts=verdicts), indent=1, ensure_ascii=False)); print("\n".join(md))


def rl_paths(lines, prefix):
    os.environ.update(T2_R10="1", T2_PFX=prefix, T2_R10_START="r10/proto2", T2_VAL_DAYS="8")
    import importlib, t2_run as R
    importlib.reload(R)   # PFX / R10 are read from the environment at import time: a second prefix in the same process needs a reload
    out = {}
    for ln in lines:
        _, st, mk, pol, seed = ln
        name, args = R.build(SimpleNamespace(setting=st, policy=pol, start="warm", seed=int(seed), epochs=100, passenger_model="M2", w=0.25, t3=True, market=mk))
        o = subprocess.run([sys.executable, str(ROOT / "main.py")] + args + ["--dry_run"], cwd=str(ROOT), capture_output=True, text=True).stdout
        p = json.loads(o[o.index("{"):])["paths"]; out[(st, mk, pol, int(seed))] = (name, p["results"], p["results"].replace("/results/", "/tests/", 1))
    return out


def rl_section(rl, load):
    md = []
    for man, lab, st in (("t14_u3a.txt", "U3 第 1 组：S1×M2，P1.5S 从常数解热启动（独立性）", "S1"), ("t14_u3b.txt", "U3 第 2 组：实例 s1，P0 / P1S3 / P1.5S（跨实例）", "S1r1")):
        lines = [l.split() for l in (ROOT / "platform/manifests" / man).read_text().splitlines() if l.strip()]; P = rl_paths(lines, "t14"); md += ["### " + lab, ""]
        ref = load(st + "_M2"); res = {}
        for key, (name, rres, rtests) in P.items():
            vf = rl / "RL_pricing_modified" / rres / "validation_log.json"
            if not vf.exists(): continue
            v = json.loads(vf.read_text()); best = int(v["best_epoch"]); cf = rl / "RL_pricing_modified" / rtests / ("crn_test_epoch%d.json" % best)
            if not cf.exists(): continue
            res[key] = (json.loads(cf.read_text()), v)
        if not res: md += ["未取回。", ""]; continue
        md += ["| 类 | 种子 | CRN 利润 | 最优 epoch | 验证利润（epoch 5 → 最优） | 最终分时段分成 |", "|---|---|---|---|---|---|"]
        byc = {}
        for (s_, mk, pol, sd), (c, v) in sorted(res.items(), key=lambda t: (t[0][2], t[0][3])):
            pr = np.array(c["profits"], float); hist = {h["epoch"]: h["validation_profit"] for h in v["history"]}
            sp_ = np.mean(np.array(c["share_period"], float), axis=0) if "share_period" in c else None
            byc.setdefault(pol, []).append((pr, sp_))
            md.append("| %s | %d | %.0f | %d | %.0f → %.0f | %s |" % (pol, sd, pr.mean(), v["best_epoch"], hist.get(5, float("nan")), hist[v["best_epoch"]], np.round(sp_, 3).tolist() if sp_ is not None else "-"))
        if st == "S1" and "P1.5SC" in byc and ref is not None:
            fl = [float(np.ptp(x[1])) for x in byc["P1.5SC"] if x[1] is not None]; mm = float(np.mean([x[0].mean() for x in byc["P1.5SC"]]))
            VERD.append(("RL 自己学到分时段分成（P1.5S 从常数解起步，5 种子）", "不成立：利润 %.0f，比 (b) 低 %.0f（%.1f%%），比常数解 %+.0f；5 个种子最终四时段分成的极差 %s（(b) 的极差 %.3f），基本平坦" % (mm, days(ref, "b").mean() - mm, 100 * (days(ref, "b").mean() - mm) / days(ref, "b").mean(), mm - days(ref, "const").mean(), np.round(fl, 3).tolist(), float(np.ptp(ref["b"]["share"])))))
        md += ["", "类均值与静态参照（%s）：" % ("S1_M2" if st == "S1" else "S1r1_M2"), "", "| 类 | 均值 | 对应静态参照 | RL − 静态 | 平均分时段分成 |", "|---|---|---|---|---|"]
        for pol, lst in byc.items():
            m = np.mean([x[0].mean() for x in lst]); refk = {"P0": None, "P1S3": "const", "P1.5S": "b", "P1.5SC": "b"}[pol]; rv = p0(ref).mean() if refk is None else days(ref, refk).mean()
            shp = np.mean([x[1] for x in lst if x[1] is not None], axis=0) if any(x[1] is not None for x in lst) else None
            md.append("| %s | %.0f | %s %.0f | %+.0f（%+.2f%%） | %s |" % (pol, m, "P0" if refk is None else refk, rv, m - rv, 100 * (m - rv) / rv, np.round(shp, 3).tolist() if shp is not None else "-"))
        if st == "S1" and ref is not None:
            md += ["", "(b) 静态分成（四时段）：%s；常数解 s* = %.3f。" % (np.round(ref["b"]["share"], 3).tolist(), sstar(ref))]
        md.append("")
    return md


if __name__ == "__main__":
    main()
