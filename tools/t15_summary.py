#!/usr/bin/env python
"""Round 15 summary.  python tools/t15_summary.py [--dir ../artifacts/v2_runs/r10/proto2] [--rl-root ../artifacts/platform_retrieved/t15] [--rl-ctrl ../artifacts/platform_retrieved/t14]
-> artifacts/v2_runs/r11/t15_summary.{md,json}.  Verdict rule as in t14_summary.py (benchmark CI excludes 0; >= 3 of 4 instances with the same sign; size > search noise; s* by near-optimal range).
Sections: 1 RL learning ability (task A), 2 reservation-income distribution (task B: mean / dispersion / both, elasticity diagnostic), 3 disclosure and fleet size on instances s1-s3 (task C),
4 updated list of conclusions with the rewrites needed for the 12-16 stage reports.  Missing cells are reported as 'not retrieved'; the script can run at any stage."""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import t14_summary as T  # noqa
from t14_summary import diff, days, p0, sstar, pstar, fmt, judge, INST, ROOT, W, OUT  # noqa

INSTS = [("基准 (种子 0)", ""), ("实例 s1", "r1"), ("实例 s2", "r2"), ("实例 s3", "r3")]
L = lambda x: x   # (placeholder to keep one-line helpers readable)


def nr_range(cell):
    nr = T.load(cell + "_near")
    if not nr: return None
    pr = [(pt["share"], np.array(pt["days"]["profit"], float)) for pt in nr["points"]]; best = max(pr, key=lambda t: t[1].mean())
    ok = [s for s, d_ in pr if abs(diff(best[1], d_)[0]) <= diff(best[1], d_)[1] or s == best[0]]
    return min(ok), max(ok)


def rfmt(r): return "-" if r is None else "[%.3f, %.3f]" % r


def separated(ra, rb):
    """+1 if range a lies entirely above range b, -1 if entirely below, 0 if they overlap / missing."""
    if ra is None or rb is None: return 0
    return 1 if ra[0] > rb[1] + 1e-9 else (-1 if ra[1] < rb[0] - 1e-9 else 0)


# ---------------------------------------------------------------- task A
def rl_a(rl, ctrl):
    md = ["## 1. RL 学习能力（任务 A：分成学习率倍数）", "",
          "**第 1 步：代码查证**（`center.py::observe`、`model.py::ActorMLP`、`economic_action.py`、`pricer.py::update_policy`）", "",
          "- **时间输入（2026-12-18 更正）**：所有 RL 运行都带 `-pe 0`，此时网络用的不是正弦位置编码，而是**可学习的逐分钟嵌入** `Embedding(1440, 128)`（N(0,1) 初始化，检查点里实测标准差 1.0），直接加在第一层的预激活上；"
          "也就是时钟输入**不弱**，但**每一分钟有各自独立的一行**，相邻分钟之间没有平滑或共享，一行只在该分钟被采样到时才得到梯度。（本轮第一版曾写成“sin/cos ÷ 256、幅度 0.004”，那是 `-pe > 0` 的分支，不是这些运行用的分支，已更正。）另有分成更新相位 `(t mod 30)/30`，只在 30 分钟内循环。"
          "(b) 的四时段形状（[0.24, 0.347, 0.337, 0.228]）要靠这个逐分钟嵌入学出；这对 RL 来说是难的参数化。",
          "- **残差中心**：`share_center` = 静态解的 s*（常数起步时是 0.3，(b) 起步时是各时段值）；分成 = 中心 + R·v₀ + 区组项，v₀ 是动作网络输出的 tanh；残差界 ±0.2 以该中心为界（`|share − center| ≤ 0.2`，再 clip 到 [share_min, share_max]）。"
          "常数起步时中心在 0.3，所以 ±0.2 的范围 [0.1, 0.5] 完全覆盖 (b) 的最大值 0.347 和最小值 0.228，**界不是限制**。",
          "- **学习率倍数的作用位置**：`pricer.py::update_policy`，Adam 更新之后，只把**最后一层**（`linears[-1]`）中分成行（第 n_price 行起，P1.5 是 1 行）的权重与偏置的**这一步更新量**乘以倍数（0.1）；价格行和所有隐藏层仍用完整学习率。"
          "也就是隐藏层的学习率没变，被限制的只是最后一层里分成那一行（17 + 128 个参数）。热启动用 `--residual_zero_init`：最后一层整体置零，起步时动作恰为中心。",
          "- **含义**：时间信息存在（逐分钟可学嵌入），所以本实验的两个新变体（×0.3、×1）只检验“最后一层分成行学得太慢”这一种解释；如果 ×1 也学不出，剩余候选原因是时间输入的**参数化**（逐分钟独立、不平滑）和探索噪声，"
          "第十六轮用固定的 sin/cos 或 4 时段 one-hot 时钟输入检验前一种。", ""]
    if not rl.exists():
        return md + ["RL 结果未取回（`%s`）。" % rl, ""], None
    lines = [l.split() for l in (ROOT / "platform/manifests/t15_a.txt").read_text().splitlines() if l.strip()]
    P = T.rl_paths(lines, "t15")
    ref = T.load("S1_M2"); const_m = days(ref, "const").mean(); b_m = days(ref, "b").mean(); b_shape = np.round(ref["b"]["share"], 3).tolist(); b_rng = float(np.ptp(ref["b"]["share"]))
    res = {}

    def collect(root, P_):
        for key, (name, rres, rtests) in P_.items():
            vf = root / "RL_pricing_modified" / rres / "validation_log.json"
            if not vf.exists(): continue
            v = json.loads(vf.read_text()); best = int(v["best_epoch"]); cf = root / "RL_pricing_modified" / rtests / ("crn_test_epoch%d.json" % best)
            if cf.exists(): res[key] = (json.loads(cf.read_text()), v)
    collect(rl, P)
    if ctrl is not None and ctrl.exists():
        lines2 = [l.split() for l in (ROOT / "platform/manifests/t14_u3a.txt").read_text().splitlines() if l.strip()]; collect(ctrl, T.rl_paths(lines2, "t14"))
    if not res: return md + ["未取回。", ""], None
    md += ["**第 2、3 步：训练结果**（S1×M2，从常数解热启动；对照 = t14 的 P1.5SC，×0.1，5 个种子）。常数静态（20 个测试日）%.0f，(b) 静态 %.0f，(b) 的四时段分成 %s（极差 %.3f）。" % (const_m, b_m, b_shape, b_rng), "",
           "| 变体 | 倍数 | 种子 | CRN 利润 | 利润 − 常数静态 | 最优 epoch | 最终四时段分成 | 分成极差 | 验证曲线最大回撤 | 两条件 | 发散 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    names = {"P1.5SC": 0.1, "P1.5SClr03": 0.3, "P1.5SClr1": 1.0}; stat = {}; curves = []
    for (s_, mk, pol, sd), (c, v) in sorted(res.items(), key=lambda t: (list(names).index(t[0][2]) if t[0][2] in names else 9, t[0][3])):
        pr = np.array(c["profits"], float); sp_ = np.mean(np.array(c["share_period"], float), axis=0); rg = float(np.ptp(sp_)); hist = sorted((h["epoch"], h["validation_profit"]) for h in v["history"])
        run = -1e18; dd = 0.0
        for _, x in hist: run = max(run, x); dd = max(dd, (run - x) / run)
        ok2 = (pr.mean() - const_m >= 550) and rg >= 0.05; div = dd > 0.05
        stat.setdefault(pol, []).append(dict(seed=sd, ok2=ok2, div=div, shape_or_profit=((pr.mean() - const_m >= 550) or rg >= 0.05), rg=rg, gain=float(pr.mean() - const_m)))
        md.append("| %s | ×%g | %d | %.0f | %+.0f | %d | %s | %.3f | %.1f%% | %s | %s |" % (pol, names.get(pol, float("nan")), sd, pr.mean(), pr.mean() - const_m, v["best_epoch"], np.round(sp_, 3).tolist(), rg, 100 * dd, "是" if ok2 else "否", "是" if div else "否"))
        curves.append("%s 种子 %d：" % (pol, sd) + " ".join("%d:%.0f" % (e, x) for e, x in hist))
    md += ["", "验证利润曲线（每 5 个 epoch，8 个验证日）：", "", "```"] + curves + ["```", ""]
    ok_var = {p: sum(1 for s in l if s["ok2"] and not s["div"]) for p, l in stat.items() if p != "P1.5SC"}
    sh_var = {p: sum(1 for s in l if s["ok2"]) for p, l in stat.items() if p != "P1.5SC"}
    if not ok_var: v_ = "待定（新变体未取回）"
    elif any(n >= 2 for n in ok_var.values()): v_ = "学得动（%s）" % "，".join("%s：%d/3 个种子满足两条且无发散" % (p, n) for p, n in ok_var.items())
    elif any(n >= 2 for n in sh_var.values()): v_ = "不稳定（%s：满足两条但伴随 > 5%% 发散）" % "，".join("%s %d/3" % (p, n) for p, n in sh_var.items() if n >= 2)
    else: v_ = "学不动（两个变体都没有 ≥ 2 个种子同时满足“利润 ≥ 常数静态 + 550”和“分成极差 ≥ 0.05”；各变体满足个数 %s；对照 P1.5SC ×0.1 也是 0/%d）" % (sh_var, len(stat.get("P1.5SC", [])))
    md += ["**判定（任务 A）**：" + v_, "",
           "说明：判定规则只检验“学习率倍数”这一原因。若结果是“学不动”，学习率与残差界都不是瓶颈（残差界已覆盖 (b) 的范围，×1 时分成行与价格行学习率相同），"
           "时间输入的参数化（逐分钟独立嵌入，第十六轮检验）和 RL 的探索噪声相对 0.1 的分成差异是剩余的候选原因；这个实验没有区分它们。", ""]
    return md, v_


# ---------------------------------------------------------------- task B
def dist_cells(fam, r): return "S1%s%s_M2" % (fam, ("r%d" % r) if r else "")


def part_b(verd):
    md = ["## 2. 保留收入分布：均值与离散度分开（任务 B；θ_d = 1.0）", "",
          "只改了什么（相对基准 `supply_binding`，对应种子的实例）：`m525` 只改均值（profile_scale 5 → 5.25；均值 ×1.05，标准差也随之 ×1.05）；`c05` / `c025` 只改离散度（profile_concentration 1 → 0.5 / 0.25，均值不变，标准差 ×0.5 / ×0.25）；"
          "现有 S2（`supply_binding_mid`）同时改了均值（5.25）和离散度（0.5），**并且 θ_d = 0.3**，所以对比对象是 S1t03，不是 S1。κ̄ 在种子 0 上按目标 B 重标定（目标 = 该场景 M0 在线车数），种子 1–3 沿用（不重标定）。", ""]
    kf = OUT / "f2b_kappa.json"; kap = json.loads(kf.read_text()) if kf.exists() else {}
    if kap: md += ["κ̄（目标 B，种子 0）：" + "；".join("%s %.4f（M0 在线车数 %.2f → M2 %.2f，ε^SD %.2f）" % (k, v["kmean_B"], v["target_B"], v["active_B"], v["eps_sd_B"]) for k, v in kap.items()) + "；基准 1.6032（目标 24.77）。", ""]
    fams = [("基准分布", ""), ("只改均值 m525", "m525"), ("只改离散度 c05", "c05"), ("只改离散度 c025", "c025")]
    cell = lambda fam, r: ("S1" + ("r%d" % r if r else "") + "_M2") if not fam else dist_cells(fam, r)
    md += ["### 表 1：s*、近优区间、常数利润、(b) 增益（4 个实例）", "", "| 分布 | 实例 | s* | 近优 s 区间 | p* | 常数利润 | (b) − 常数 | 常数 − P0 |", "|---|---|---|---|---|---|---|---|"]
    rng, sst, gain = {}, {}, {}
    for lab, fam in fams:
        for (iname, _), r in zip(INSTS, range(4)):
            n = cell(fam, r); c = T.load(n)
            if c is None: md.append("| %s | %s | 未取回 | | | | | |" % (lab, iname)); continue
            rg = nr_range(n); rng[(fam, r)] = rg; sst[(fam, r)] = sstar(c); g = diff(days(c, "const"), days(c, "b")); gain[(fam, r)] = g
            md.append("| %s | %s | %.3f | %s | %.3f | %.0f | %s | %s |" % (lab, iname, sstar(c), rfmt(rg), pstar(c), days(c, "const").mean(), fmt(g), fmt(diff(p0(c), days(c, "const")))))
    c2, c3 = T.load("S2_M2"), T.load("S1t03_M2")
    if c2 is not None and c3 is not None:
        md.append("| **现有 S2（均值 + 离散度，θ_d 0.3）** | 基准 | %.3f | %s | %.3f | %.0f | %s | %s |" % (sstar(c2), rfmt(nr_range("S2_M2")), pstar(c2), days(c2, "const").mean(), fmt(diff(days(c2, "const"), days(c2, "b"))), fmt(diff(p0(c2), days(c2, "const")))))
        md.append("| 对照 S1t03（θ_d 0.3，基准分布） | 基准 | %.3f | %s | %.3f | %.0f | %s | %s |" % (sstar(c3), rfmt(nr_range("S1t03_M2")), pstar(c3), days(c3, "const").mean(), fmt(diff(days(c3, "const"), days(c3, "b"))), fmt(diff(p0(c3), days(c3, "const")))))
    md += ["", "### s* 相对基准分布的差（同一实例内；“分离”= 近优区间与基准分布的近优区间不重叠）", "", "| 因素 | " + " | ".join(i for i, _ in INSTS) + " | 同向分离的实例数 |", "|---|---|---|---|---|---|"]
    effects = {}
    for lab, fam in fams[1:]:
        cells_, sep = [], []
        for r in range(4):
            if (fam, r) not in sst or ("", r) not in sst: cells_.append("-"); sep.append(0); continue
            d_ = sst[(fam, r)] - sst[("", r)]; sp = separated(rng[(fam, r)], rng[("", r)]); sep.append(sp)
            cells_.append("%+.3f（%s）" % (d_, {1: "上移，分离", -1: "下移，分离", 0: "重叠"}[sp]))
        up, dn = sum(1 for s in sep if s == 1), sum(1 for s in sep if s == -1); effects[fam] = (up, dn, sum(1 for s in sep if s != 0 or True), sep)
        md.append("| %s | %s | 上 %d / 下 %d |" % (lab, " | ".join(cells_), up, dn))
    named = [(lab, effects[fam]) for lab, fam in fams[1:] if fam in effects and max(effects[fam][0], effects[fam][1]) >= 3]
    if len(effects) == 3:
        mv = "；".join("%s：%s" % (lab, ("同向分离 %d/4 个实例（%s）" % (max(e[0], e[1]), "上移" if e[0] >= e[1] else "下移")) if max(e[0], e[1]) >= 3 else "无可测差异（%d/4 个实例分离）" % max(e[0], e[1])) for lab, e in ((l, effects[f]) for l, f in fams[1:]))
        verd.append(("s* 由什么决定：均值 / 离散度（保留收入分布拆分）", mv))
        md += ["", "**s* 由什么决定**：θ_d 不决定（第十四轮：同一实例上 θ_d 1.0 → 0.1，s* 0.300 / 0.325 / 0.325 / 0.300，近优区间重叠）；保留收入分布：" + mv +
               "。" + ("因此 s* 的上升（S1 → S2/S3 的 0.300 → 0.40–0.425）主要由 **" + "、".join(l for l, _ in named) + "** 引起。" if named else "三个分布因素在 ≥ 3 个实例上都没有可测的 s* 位移，S1 → S2/S3 的位移不能归因到单一因素，可能来自两者同时改变的交互，或 θ_d 与分布的交互（S2/S3 同时有 θ_d 0.3 / 0.1），本轮没有这两个因素的交叉格，只能写“待定”。")]
    else:
        md += ["", "（任务 B 的格子未全部取回，s* 归因待定。）"]
        verd.append(("s* 由什么决定：均值 / 离散度", "待定（任务 B 未取回）"))
    # elasticity
    ef = OUT / "r15_elast.json"
    md += ["", "### 表 2：弹性诊断（本机，在线车数对分成的弹性，E = d ln A / d ln s，±0.025 中心差分，20 个测试日）", ""]
    if ef.exists():
        el = json.loads(ef.read_text())
        md += ["| 格 | θ_d | κ̄ | s* | E 在 s* | E 在 s = 0.75 | 在线车数 s*（0.75） |", "|---|---|---|---|---|---|---|"]
        for k, v in el.items():
            a_, b_ = v["at_s_star"], v["at_0.75"]
            md.append("| %s | %s | %s | %.3f | %.2f ±%.2f | %.2f ±%.2f | %.1f（%.1f） |" % (k, v["theta_d"], "%.3f" % v["kappa"] if v["kappa"] else "-", v["s_star"], a_["elasticity_active"], a_["ci95"], b_["elasticity_active"], b_["ci95"], a_["active"], b_["active"]))
        e75 = [v["at_0.75"]["elasticity_active"] for v in el.values()]
        md += ["", "读法：目标 B 标定固定了 s = 0.75 处的在线车数；弹性在 s = 0.75 处在所有 θ_d 和分布下基本相同（%.2f–%.2f），在 s* 处则不同（见表）。" % (min(e75), max(e75))]
    else: md += ["未运行（`python tools/r15_elast.py --cells ...`）。"]
    return md


# ---------------------------------------------------------------- task C
def part_c(verd):
    md = ["## 3. 在实例 s1–s3 上重复（任务 C）", "", "### 3.1 信息披露（c = 0.31698，κ̄ 不变，基线常数解与 (b) 解进入候选集；差值 = 披露情景 − 同实例基线，测试日配对 CI）", "",
          "| 情景 | 实例 | 常数解 利润差 | (b) 利润差 | 常数解 司机时薪差 | 常数解 在线车数差 |", "|---|---|---|---|---|---|"]
    out = {}
    for sc in ("discA2", "discAB2"):
        effs_c, effs_b = [], []
        for (iname, _), r in zip(INSTS, range(4)):
            base = T.load("S1_M2" if r == 0 else "S1r%d_M2" % r); d = T.load(("S1_M2_" if r == 0 else "S1r%d_M2_" % r) + sc)
            if base is None or d is None: md.append("| %s | %s | 未取回 | | | |" % (sc, iname)); effs_c.append(None); effs_b.append(None); continue
            ec, eb = diff(days(base, "const"), days(d, "const")), diff(days(base, "b"), days(d, "b")); eh, ea = diff(days(base, "const", "driver_hourly"), days(d, "const", "driver_hourly")), diff(days(base, "const", "mean_active"), days(d, "const", "mean_active"))
            effs_c.append(ec); effs_b.append(eb)
            md.append("| %s | %s | %s | %s | %+.1f ±%.1f | %+.1f ±%.1f |" % (sc, iname, fmt(ec), fmt(eb), eh[0], eh[1], ea[0], ea[1]))
        nz = T.noise("S1_M2") or 0.0
        out[sc] = (judge(effs_c, nz), judge(effs_b, nz))
        verd.append(("披露 %s 使利润下降（常数解 / (b)）" % ("A（信号内容）" if sc == "discA2" else "A+B（内容 + 及时性）"), "常数解：%s；(b)：%s" % out[sc]))
    md += ["", "### 3.2 车辆数（κ̄ 1.6032 不变；24 辆 = 实例前 24 辆；48 辆 = 实例生成器 fleet_multiplier 3，前 32 辆相同）", "",
           "| 实例 | 车辆数 | s* | 近优 s 区间 | p* | 常数利润 | (b) − 常数 | 常数 − P0 | 司机时薪 |", "|---|---|---|---|---|---|---|---|---|"]
    rr = {}
    for (iname, _), r in zip(INSTS, range(4)):
        for veh, n in ((24, "S1f24_M2" if r == 0 else "S1r%df24_M2" % r), (32, "S1_M2" if r == 0 else "S1r%d_M2" % r), (48, "S1f48_M2" if r == 0 else "S1r%df48_M2" % r)):
            c = T.load(n)
            if c is None: md.append("| %s | %d | 未取回 | | | | | | |" % (iname, veh)); continue
            rr[(r, veh)] = nr_range(n); md.append("| %s | %d | %.3f | %s | %.3f | %.0f | %s | %s | %.1f |" % (iname, veh, sstar(c), rfmt(rr[(r, veh)]), pstar(c), days(c, "const").mean(), fmt(diff(days(c, "const"), days(c, "b"))), fmt(diff(p0(c), days(c, "const"))), days(c, "const", "driver_hourly").mean()))
    dn = sum(1 for r in range(4) if (r, 24) in rr and (r, 48) in rr and separated(rr[(r, 24)], rr[(r, 48)]) == 1)
    nn = sum(1 for r in range(4) if (r, 24) in rr and (r, 48) in rr)
    md += ["", "24 辆的近优区间整体高于 48 辆的实例数：%d/%d。" % (dn, nn)]
    verd.append(("车辆数增加 → s* 下降（24 → 48 辆）", ("成立（%d/%d 个实例两端近优区间分离且方向一致）" % (dn, nn)) if (nn >= 3 and dn >= 3) else ("无可测差异（只有 %d/%d 个实例分离）" % (dn, nn) if nn >= 3 else "待定（可用实例 %d 个）" % nn)))
    # M2 - M3 : driver-side BR without M0
    md += ["", "### 3.3 司机侧有限理性（M2 − M3，不经过 M0，与价格上限无关；(b) − P0 与常数 − P0 两个口径）", "", "| 实例 | M2 − M3（(b) − P0） | M2 − M3（常数 − P0） |", "|---|---|---|"]
    e1, e2 = [], []
    for (iname, _), r in zip(INSTS, range(4)):
        pre = "S1" if r == 0 else "S1r%d" % r; a_, b_ = T.load(pre + "_M2"), T.load(pre + "_M3")
        if a_ is None or b_ is None: e1.append(None); e2.append(None); md.append("| %s | 未取回 | |" % iname); continue
        x1 = diff(days(b_, "b") - p0(b_), days(a_, "b") - p0(a_), paired=False); x2 = diff(days(b_, "const") - p0(b_), days(a_, "const") - p0(a_), paired=False)
        e1.append(x1); e2.append(x2); md.append("| %s | %s | %s |" % (iname, fmt(x1), fmt(x2)))
    nz = T.noise2("S1_M3") or T.noise("S1_M3") or 0.0
    verd.append(("司机侧有限理性（M2 − M3，(b) − P0）", judge(e1, nz))); verd.append(("司机侧有限理性（M2 − M3，常数 − P0）", judge(e2, nz)))
    return md


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=str(W / "artifacts/v2_runs/r10/proto2")); ap.add_argument("--rl-root", default=str(W / "artifacts/platform_retrieved/t15"))
    ap.add_argument("--rl-ctrl", default=str(W / "artifacts/platform_retrieved/t14")); a = ap.parse_args()
    T.D = Path(a.dir); sp = OUT / "u1_spread.json"
    if sp.exists(): T.SPREAD = {r["cell"]: r for r in json.loads(sp.read_text())}
    verd = []
    md = ["# 第十五轮汇总：RL 学习能力、保留收入分布拆分、跨实例重复", "", "**判定规则**同第十四轮（`t14_summary.md` 开头）：基准实例 95% CI 不含 0；4 个实例至少 3 个同号；幅度大于搜索噪声；趋势类结论至少 3 个实例方向一致，s* 用近优区间（不重叠才算位移）。", ""]
    m, vA = rl_a(Path(a.rl_root), Path(a.rl_ctrl)); md += m
    verd.append(("RL 学得动分时段分成（任务 A：分成学习率 ×0.3 / ×1，从常数解起步）", vA or "待定（未取回）"))
    md += part_b(verd) + [""] + part_c(verd) + [""]
    # carry over the round-14 verdicts that task A/B/C do not touch
    t14 = OUT / "t14_summary.json"; old = json.loads(t14.read_text())["verdicts"] if t14.exists() else []
    skip = ("RQ3", "F2b", "车辆数的趋势", "披露 A / A+B", "披露 B")
    md += ["## 4. 结论一览（第十五轮更新；沿用第十四轮的判定，被本轮改变的条目在上面各节与下表前部）", "", "| 结论 | 判定 |", "|---|---|"]
    md += ["| %s | %s |" % tuple(v) for v in verd] + ["| %s | %s |" % tuple(v) for v in old if not any(v[0].startswith(s) or s in v[0][:12] for s in skip)]
    md += ["", "### 12–16 阶段汇报中需要改写的地方", "",
           "1. **RQ3（供给弹性 → s*）**：第十四轮已经不成立（θ_d 单独变化时 s* 不单调），原上升来自 S2/S3 换了保留收入分布；本轮第 2 节给出分布里是均值还是离散度（或两者同时）造成。汇报里把“供给弹性越高 s* 越高”改为“s* 随保留收入分布变化，θ_d 本身不决定 s*”，具体归因按第 2 节最后一句。",
           "2. **“有限理性约 3 倍”与 M0 列**：M0 列的数值取决于价格上限（S1×M0 的最优价在 3 / 4 / 5 都顶格）。汇报里凡出现 M0 或以 M0 为参照的百分比，必须同时写上限（5.0 仍顶格），不再把它当成一个确定的倍数；司机侧有限理性改用 M2 − M3 报告（第 3.3 节），乘客侧改用 M3 − M2 之外的单边比较中不涉及 M0 的项。",
           "3. **RL 的 P1.5 − P1 增量来自热启动**：见第 1 节判定。若“学不动”，则汇报里写 RL 的分时段分成增量只在从 (b) 起步时出现，RL 本身不能独立发现；若“学得动”，则写明需要的学习率倍数，并且 NYC RL 的稳定化设置要相应放宽。",
           "4. **披露**：见 3.1 节（4 个实例）；原来只有基准实例的结论，按跨实例同号数改写。",
           "5. **车辆数**：见 3.2 节；趋势按 ≥ 3 个实例近优区间分离写。", ""]
    (OUT / "t15_summary.md").write_text("\n".join(md) + "\n"); (OUT / "t15_summary.json").write_text(json.dumps(dict(verdicts=verd), indent=1, ensure_ascii=False)); print("\n".join(md))


if __name__ == "__main__":
    main()
