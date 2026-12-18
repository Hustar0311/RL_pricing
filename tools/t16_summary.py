#!/usr/bin/env python
"""Round 16 summary.  python tools/t16_summary.py [--dir ../artifacts/v2_runs/r10/proto2] [--rl-root ../artifacts/platform_retrieved/t16] [--ctrl-root ../artifacts/platform_retrieved/t15]
-> artifacts/v2_runs/r11/t16_summary.md.  Question: is the failure of P1.5S to learn period-dependent shares (round 15) due to the time input (learned per-minute embedding) or to RL itself?
Verdict (same as round 15 plus a drawdown condition): 'learns' = >= 2 of 3 seeds of one variant with profit >= constant static + 550 AND share range >= 0.05 AND validation drawdown from the best point <= 5 %."""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import t14_summary as T  # noqa
from t14_summary import days, ROOT, W, OUT  # noqa

B_SHAPE = np.array([0.24, 0.347, 0.337, 0.228])
VARS = [("P1.5SClr03", "旧时钟（逐分钟可学嵌入）", "t15", "t15_a.txt"), ("P1.5SC_sincos", "sincos（固定）", "t16", "t16_a.txt"), ("P1.5SC_onehot4", "onehot4（固定）", "t16", "t16_a.txt")]


def collect(root, manifest, prefix, pols):
    res = {}
    if not root.exists(): return res
    lines = [l.split() for l in (ROOT / "platform/manifests" / manifest).read_text().splitlines() if l.strip() and l.split()[3] in pols]
    for key, (name, rres, rtests) in T.rl_paths(lines, prefix).items():
        vf = root / "RL_pricing_modified" / rres / "validation_log.json"
        if not vf.exists(): continue
        v = json.loads(vf.read_text()); best = int(v["best_epoch"]); cf = root / "RL_pricing_modified" / rtests / ("crn_test_epoch%d.json" % best)
        if cf.exists(): res[key] = (json.loads(cf.read_text()), v)
    return res


def corr(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float("nan") if np.ptp(x) < 1e-9 else float(np.corrcoef(x, y)[0, 1])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=str(W / "artifacts/v2_runs/r10/proto2"))
    ap.add_argument("--rl-root", default=str(W / "artifacts/platform_retrieved/t16")); ap.add_argument("--ctrl-root", default=str(W / "artifacts/platform_retrieved/t15")); a = ap.parse_args()
    T.D = Path(a.dir)
    ref = T.load("S1_M2"); const_m = days(ref, "const").mean(); b_m = days(ref, "b").mean(); b_shape = np.round(ref["b"]["share"], 3).tolist(); assert np.allclose(b_shape, B_SHAPE, atol=1e-3), b_shape
    md = ["# 第十六轮汇总：时钟输入变体（S1×M2，P1.5S 从常数解起步，分成学习率 ×0.3）", "",
          "**背景与更正**：第十五轮判定“学不动”后，我把原因猜成“时钟输入被除以 256、幅度只有 0.004”。本轮开工时核对发现这是错的：所有 RL 运行带 `-pe 0`，时间输入是**可学习的逐分钟嵌入** `Embedding(1440, 128)`（N(0,1) 初始化，检查点里实测标准差 1.0），"
          "不是 sin/cos ÷ 256（那是 `-pe > 0` 的分支）。所以现状不是“时钟太弱”，而是“每一分钟一个独立的自由行，相邻分钟不共享、不平滑”。本轮检验的是：把它换成固定的低维日内时钟特征（sincos：sin/cos(2πt/1440)，幅度 1；onehot4：4 个 6 小时时段 one-hot，与 (b) 的时段一致）"
          "再经一个线性层进入第一层后，能不能学出分时段分成。其余（学习率 ×0.3、残差界 ±0.2、常数解热启动、种子 1–3）与 `P1.5SClr03` 相同。", "",
          "常数静态（20 个测试日）%.0f，(b) 静态 %.0f（+%.0f），(b) 的四时段分成 %s（极差 %.3f）。" % (const_m, b_m, b_m - const_m, b_shape, float(np.ptp(B_SHAPE))), "",
          "| 时钟 | 种子 | CRN 利润 | 利润 − 常数静态 | 最优 epoch | 最终四时段分成 | 分成极差 | 与 (b) 形状相关系数 | 验证最大回撤 | 三条件 |", "|---|---|---|---|---|---|---|---|---|---|"]
    rows = {}; curves = []
    for pol, lab, pfx, man in VARS:
        root = Path(a.ctrl_root if pfx == "t15" else a.rl_root)
        res = collect(root, man, pfx, (pol,))
        for (s_, mk, p_, sd), (c, v) in sorted(res.items(), key=lambda t: t[0][3]):
            pr = np.array(c["profits"], float); sp_ = np.mean(np.array(c["share_period"], float), axis=0); hist = sorted((h["epoch"], h["validation_profit"]) for h in v["history"])
            run, dd = -1e18, 0.0
            for _, x in hist: run = max(run, x); dd = max(dd, (run - x) / run)
            gain = float(pr.mean() - const_m); rg = float(np.ptp(sp_)); ok = gain >= 550 and rg >= 0.05 and dd <= 0.05
            rows.setdefault(pol, []).append(dict(seed=sd, gain=gain, rg=rg, dd=dd, ok=ok, cr=corr(sp_, B_SHAPE), best=int(v["best_epoch"]), profit=float(pr.mean())))
            cr = rows[pol][-1]["cr"]
            md.append("| %s | %d | %.0f | %+.0f | %d | %s | %.3f | %s | %.1f%% | %s |" % (lab, sd, pr.mean(), gain, v["best_epoch"], np.round(sp_, 3).tolist(), rg, "—（平坦）" if cr != cr else "%.2f" % cr, 100 * dd, "是" if ok else "否"))
            curves.append("%s 种子 %d：" % (lab, sd) + " ".join("%d:%.0f" % (e, x) for e, x in hist))
    if not any(p != "P1.5SClr03" for p in rows): md += ["", "t16 尚未取回。", ""]
    md += ["", "验证利润曲线（每 5 个 epoch，8 个验证日）：", "", "```"] + curves + ["```", "", "### 与旧时钟的对照（3 个种子均值）", "", "| 时钟 | 利润 − 常数静态 | 分成极差 | 验证最大回撤 | 满足三条件的种子数 |", "|---|---|---|---|---|"]
    for pol, lab, *_ in VARS:
        l = rows.get(pol)
        if l: md.append("| %s | %+.0f | %.3f | %.1f%% | %d/%d |" % (lab, np.mean([r["gain"] for r in l]), np.mean([r["rg"] for r in l]), 100 * np.mean([r["dd"] for r in l]), sum(r["ok"] for r in l), len(l)))
    new = {p: sum(r["ok"] for r in l) for p, l in rows.items() if p != "P1.5SClr03"}
    if not new: verdict = "待定（t16 未取回）"
    elif any(n >= 2 for n in new.values()): verdict = "学得动（%s）" % "，".join("%s %d/3 个种子满足三条件" % (p, n) for p, n in new.items())
    else:
        shape = {p: sum(1 for r in l if r["rg"] >= 0.05) for p, l in rows.items() if p != "P1.5SClr03"}
        verdict = "学不动（两个固定时钟变体都没有 ≥ 2 个种子同时满足三条件；满足个数 %s；分成极差 ≥ 0.05 的种子数 %s）" % (new, shape)
    md += ["", "**判定**：" + verdict, "", "### 对报告的影响", ""]
    if verdict.startswith("学得动"):
        md += ["- P1.5/P2 的 RL 结论应写成“**时钟输入的参数化限制**”：原来的逐分钟独立嵌入学不出分时段分成，固定的低维日内时钟可以。第十五轮“学不动”只对旧的时间输入成立。",
               "- 下一步（另写计划，等确认）：用效果更好的时钟变体，从 (b) 热启动，`P1.5S_<变体>` 3 个种子，看能否超过 (b)（+1,110）。NYC 的 RL 配置应带上这个时钟输入。"]
    elif verdict.startswith("学不动"):
        md += ["- P1.5/P2 的 RL 结论写成“**学不动**，且不是时间输入的原因”：学习率（×0.1/×0.3/×1）、残差界、时间输入的参数化（逐分钟嵌入 / sincos / onehot4）三项都已排除；剩下的候选是探索噪声与优化本身（每 30 分钟才更新一次分成、critic 对四时段分成差异的信号太小）。",
               "- RL 的分时段分成增量只在从 (b) 起步时出现；NYC 上不应期待 RL 自己发现分时段分成，RL 的价值限于价格侧调整，分成取静态搜索结果。"]
    else:
        md += ["- 待定（t16 未取回）。"]
    (OUT / "t16_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8"); print("\n".join(md))


if __name__ == "__main__":
    main()
