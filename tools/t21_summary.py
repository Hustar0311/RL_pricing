#!/usr/bin/env python
"""Round 21 summary (platform/plans/R21_PLAN.md): the quantities of t20 sections 2-4 with the re-searched (b) solutions; verdict rules of round 20 unchanged.
  python tools/t21_summary.py   -> artifacts/v2_runs/r11/t21_summary.{md,json}
A cell without a <cell>_rs.json keeps its round-20 (b) and is marked."""
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import t20_summary as T  # noqa

V, OUT, MD = T.V, T.OUT, T.MD
RS = V / "r21/proto2"
INST, ci, G, noise, table, e = T.INST, T.ci, T.G, T.noise, T.effect_table, T.e
NAMES = {
    "Q0": ["S1_M2_q0.0_kfix"] + ["S1r%d_M2_q0.0" % r for r in (1, 2, 3)],
    "K0Q0": ["S1_M2_q0.0_dk0.0_kfix"] + ["S1r%d_M2_q0.0_dk0.0" % r for r in (1, 2, 3)],
    "Q1": ["S1_M2", "S1r1_M2", "S1r2_M2", "S1r3_M2"],
    "K0Q1": ["S1_M2_q1.0_dk0.0_kfix"] + ["S1r%d_M2_q1.0_dk0.0" % r for r in (1, 2, 3)],
}
LABEL = {"Q0": "Δκ=3.7, q=0", "K0Q0": "Δκ=0, q=0", "Q1": "Δκ=3.7, q=1", "K0Q1": "Δκ=0, q=1"}


def rs(name):
    f = RS / (name + "_rs.json")
    return json.loads(f.read_text()) if f.exists() else None


def cells(g):
    """(old cells, new cells, all four re-searched)."""
    old = [T.load(n) for n in NAMES[g]]
    new = [rs(n) for n in NAMES[g]]
    return old, [b or a for a, b in zip(old, new)], all(new)


def check():
    MD.extend(["## 1. 重搜结果与核对", "", "搜索日 = 24 个合并搜索日的平均利润（元）。核对规则：D ≥ max(B, C)（容差 0；B、C 本身在候选集里，不满足即为程序错误）。“所选解来源”为 start 名称时表示 5 次搜索都没有超过该起点。", "",
               "| 组 | 实例 | 旧 (b) | B | C | 新 D | 5 次搜索最好值 | 所选解来源 | D ≥ max(B, C) | G 旧 → 新（测试日） |", "|---|---|---|---|---|---|---|---|---|---|"])
    info = {}
    for g in NAMES:
        for i, n in enumerate(NAMES[g]):
            new = rs(n)
            if not new:
                continue
            old = T.load(n); k = new["check"]
            MD.append("| %s | %s | %.0f | %.0f | %.0f | %.0f | %.0f | %s | %s | %+.0f → %+.0f |" % (LABEL[g], INST[i], k["b_old"], k["B"], k["C"], k["D"], k["best_search"], new["b_selected_kind"],
                                                                                                  "是" if k["ok"] else "**否**", G(old).mean(), G(new).mean()))
            info[n] = dict(check=k, selected=new["b_selected_kind"], G_old=float(G(old).mean()), G_new=float(G(new).mean()))
    bad = [n for n, x in info.items() if not x["check"]["ok"]]
    seeded = [n for n, x in info.items() if max(x["check"]["B"], x["check"]["C"]) > x["check"]["best_search"]]
    MD.extend(["", "- 不满足 D ≥ max(B, C) 的格：%s。" % ("、".join(bad) if bad else "无"),
               "- 5 次搜索的最好值仍低于 B 或 C 的格（靠起点本身保住）：%s。" % ("、".join(seeded) if seeded else "无"),
               "- 源格 (b) 在本轮机器上复现：%d/%d；B、C 在搜索日上与分解结果一致：%d/%d。" % (sum(x["check"]["source_reproduced"] for x in info.values()), len(info),
                                                                              sum(x["check"]["B_matches_decomp"] and x["check"]["C_matches_decomp"] for x in info.values()), len(info)), ""])
    return info


def q_and_inertia(out):
    A, note = {}, {}
    for key, g in (((3.7, 0), "Q0"), ((3.7, 1), "Q1"), ((0, 0), "K0Q0"), ((0, 1), "K0Q1")):
        old, new, full = cells(g)
        A[key] = new; note[key] = "" if full else "（沿用第二十轮）"
    old0 = cells("Q0")[0]; q25 = [T.load("S1_M2_q0.25_kfix")] + [T.load("S1r%d_M2_q0.25" % r) for r in (1, 2, 3)]
    MD.extend(["## 2. 退出摩擦 q（第二十轮第 2 节的受影响量）", "", "q 曲线的单调性本轮不重判（q ≥ 0.25 的格没有重搜）。", ""])
    st = table("量", [("G(0) 旧", [ci(G(c)) for c in old0], [noise(c) for c in old0]), ("G(0) 新", [ci(G(c)) for c in A[(3.7, 0)]], [noise(c) for c in A[(3.7, 0)]]),
                      ("G(0) − G(0.25) 旧", [ci(G(a) - G(b)) for a, b in zip(old0, q25)], [max(noise(a), noise(b)) for a, b in zip(old0, q25)]),
                      ("G(0) − G(0.25) 新", [ci(G(a) - G(b)) for a, b in zip(A[(3.7, 0)], q25)], [max(noise(a), noise(b)) for a, b in zip(A[(3.7, 0)], q25)])])
    out["q"] = st
    MD.extend(["## 3. 惯性 × 退出摩擦（2 × 2，κ̄ 固定 1.6032）", ""])
    out["G"] = table("G(Δκ, q)", [("G(%g, %d)%s" % (k + (note[k],)), [ci(G(c)) for c in A[k]], [noise(c) for c in A[k]]) for k in A])
    mx = lambda keys, i: max(noise(A[k][i]) for k in keys)
    rows = [("惯性主效应, q = 0", [ci(G(A[(3.7, 0)][i]) - G(A[(0, 0)][i])) for i in range(4)], [mx([(3.7, 0), (0, 0)], i) for i in range(4)]),
            ("惯性主效应, q = 1", [ci(G(A[(3.7, 1)][i]) - G(A[(0, 1)][i])) for i in range(4)], [mx([(3.7, 1), (0, 1)], i) for i in range(4)]),
            ("交互 I", [ci((G(A[(3.7, 0)][i]) - G(A[(3.7, 1)][i])) - (G(A[(0, 0)][i]) - G(A[(0, 1)][i]))) for i in range(4)], [mx(list(A), i) for i in range(4)])]
    eff = table("效应", rows); I = eff["交互 I"]
    v = ("惯性放大退出摩擦对分时价值的影响。" if I["n_sig"] >= 3 and I["sign"] > 0 else
         "惯性缩小退出摩擦对分时价值的影响（I 稳定为负）。" if I["n_sig"] >= 3 else "在当前参数下，未检测到惯性与退出摩擦的交互。")
    MD.extend(["**判定**（I 同号且 CI 不含 0 的实例 %d/4，其中超过搜索噪声 %d/4）：%s" % (I["n_sig"], I["n_robust"], v), ""])
    out["inertia"] = dict(effects=eff, verdict=v)


def decomposition(out):
    MD.extend(["## 4. 价格 / 分成分解（D 换成本轮的 (b)；A、B、C 为第二十轮结果）", ""])
    keys = [("B_minus_A", "B − A"), ("C_minus_A", "C − A"), ("D_minus_B", "D − B"), ("D_minus_C", "D − C"), ("interaction", "D − B − C + A"), ("V_price", "V_价格"), ("V_share", "V_分成"), ("V_diff", "V_分成 − V_价格"), ("D_minus_A", "D − A")]
    f = dict(B_minus_A=lambda p: p["B"] - p["A"], C_minus_A=lambda p: p["C"] - p["A"], D_minus_B=lambda p: p["D"] - p["B"], D_minus_C=lambda p: p["D"] - p["C"],
             interaction=lambda p: p["D"] - p["B"] - p["C"] + p["A"], V_price=lambda p: (p["B"] - p["A"] + p["D"] - p["C"]) / 2, V_share=lambda p: (p["C"] - p["A"] + p["D"] - p["B"]) / 2,
             V_diff=lambda p: p["C"] - p["B"], D_minus_A=lambda p: p["D"] - p["A"])
    daily = {}
    for label, g in (("基准 (q = 1)", "Q1"), ("q = 0", "Q0")):
        X = [json.loads((T.DEC / (n + "_decomp.json")).read_text()) for n in NAMES[g]]
        old, new, full = cells(g)
        MD.extend(["### %s%s" % (label, "" if full else "（D 沿用第二十轮，本轮没有重搜）"), ""])
        P, nz = [], []
        for i, (x, c) in enumerate(zip(X, new)):
            rsc = c if rs(NAMES[g][i]) else None
            A = np.array(rsc["const"]["days"]["profit"] if rsc else x["A"]["days"]["profit"], float)
            D = np.array(rsc["b"]["days"]["profit"] if rsc else x["D"]["days"]["profit"], float)
            if rsc:   # B and C were simulated again as start solutions: paired differences come from the same run
                st = {s["kind"]: np.array(s["days"]["profit"], float) for s in rsc["b_starts"]}; B, C = st["B"], st["C"]
            else:
                B, C = np.array(x["modes"]["B"]["days"]["profit"], float), np.array(x["modes"]["C"]["days"]["profit"], float)
            P.append(dict(A=A, B=B, C=C, D=D))
            rg = [float(max(v) - min(v)) for v in ([k["test_profit"] for k in x["modes"][m]["candidates"] if k["kind"] == "search"] for m in "BC")]
            nz.append(max(rg + [noise(c)]))
        st = table("指标", [(lab, [ci(f[k](p)) for p in P], nz) for k, lab in keys])
        d = st["V_分成 − V_价格"]
        v = ("分时价值主要来自%s。" % ("分成" if d["sign"] > 0 else "价格")) if d["n_sig"] >= 3 else "V_分成 − V_价格 不稳定（同号且 CI 不含 0 的实例 %d/4），不写“主要来自某一项”。" % d["n_sig"]
        MD.extend(["- **判定**：%s（超过搜索噪声的实例 %d/4。）" % (v, d["n_robust"]),
                   "- 测试日上 D 低于 B：%d/4；D 低于 C：%d/4（只看均值）。" % (sum((p["D"] - p["B"]).mean() < 0 for p in P), sum((p["D"] - p["C"]).mean() < 0 for p in P)), ""])
        out[label] = dict(table=st, verdict=v); daily[label] = ([p["D"] - p["B"] for p in P], nz)
    a, b = daily["基准 (q = 1)"], daily["q = 0"]
    MD.extend(["### 退出摩擦是否放大分成分时的价值", ""])
    out["amplification"] = table("指标", [("(D − B)[q=0] − (D − B)[基准]", [ci(y - x) for x, y in zip(a[0], b[0])], [max(m, n) for m, n in zip(a[1], b[1])])])


def main():
    MD.clear()
    MD.extend(["# 第二十一轮汇总：q = 0 及 2 × 2 格的 (b) 重搜", "",
               "生成：`tools/t21_summary.py`。协议修订与判定规则见 `platform/plans/R21_PLAN.md`。区间是实例内测试日配对差的 95% t 区间，4 个实例不合并；“≥3/4 同号”不等于统计显著性。搜索噪声 = max(常数解 3 次搜索的测试利润极差, (b) 各次搜索的测试利润极差)；重搜格的 5 次搜索起点不同。", ""])
    out = dict(check=check())
    q_and_inertia(out); decomposition(out)
    local = V / "r21/local_checks.md"
    if local.exists():
        MD.extend(local.read_text().splitlines())
        MD.extend(["", "- 弹性随分成升高而下降：**在 nyc30_sb 基线上成立**（相邻分成点逐段单调下降；三个区间 0.33 → 0.16 → 0.07）。三个区间的价格不完全相同，不是固定价格下的同一条曲线；nyc242_sb 的区间是另一个场景，不参与这一比较。",
                   "- θ_d × 0.5 并重标定 κ̄ 后，同一分成区间（0.05–0.20）的弹性反而下降（中点口径 0.39 → 0.29，对数口径 0.34 → 0.26；第二十轮写的 0.37 是 0.05–0.225 区间），所以这项检验没有把供给弹性推向数据中的 0.468。"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "t21_summary.md").write_text("\n".join(MD) + "\n"); (OUT / "t21_summary.json").write_text(json.dumps(out, indent=1, default=float))
    print("\n".join(MD))


if __name__ == "__main__":
    main()
