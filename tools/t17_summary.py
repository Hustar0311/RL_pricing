#!/usr/bin/env python
"""Round 17 summary (NYC step 1).  python tools/t17_summary.py [--static-dir ../artifacts/v2_runs/r10/proto2_nyc] [--rl-root ../artifacts/platform_retrieved/t17]
-> artifacts/v2_runs/r11/t17_summary.md.
 1 static references: nyc242_sb (sb_M2), nyc30_sb (sb30_M2): P0 (s = 0.75), constant (p, s), four-period (b); original NYC-242 (orig_M0): price only.  Test = 10 CRN days (seeds 201-210), paired 95% CI.
   two-sided vs one-sided = constant (p, s) - P0 and (b) - P0 four-period price.  Verdict rule as in t14_summary: the paired CI excludes 0 and the size exceeds the search noise (U1: spread of the 3 search seeds' candidates).
 2 RL on nyc30_sb (P0 vs P1S3, seeds 1-3, 100 epochs): per-seed CRN profit, best epoch, validation curve, P1 - P0, RL - static of the same class, zone-level price spread, three-party split.
 Step-2 rule (user): RL P0 >= static P0 + 1% and >= 2 of 3 seeds with a paired CI excluding 0  ->  recommend RL P0 / P1S3 on nyc242_sb (2 seeds each); otherwise static only."""
import argparse, json, os, sys, tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import t14_summary as T  # noqa
import t15_summary as T15  # noqa
import r14_u1 as U  # noqa
from t14_summary import diff, days, p0, ROOT, W, OUT  # noqa

CELLS = [("sb_M2", "nyc242_sb（主场景，有内部最优分成）"), ("sb30_M2", "nyc30_sb（30 区）"), ("orig_M0", "nyc242 原场景（只定价，s = 0.75）")]
METRICS = [("profit", "利润"), ("driver_income", "司机总收入"), ("driver_hourly", "司机时薪"), ("orders", "订单"), ("consumer_surplus", "乘客剩余"), ("mean_active", "平均在线车数")]


def row(c, name, k, base=None):
    cells = []
    for m, _ in METRICS:
        x = np.array(c[k]["days"][m], float); cells.append("%.0f" % x.mean() if m != "driver_hourly" else "%.1f" % x.mean())
    return "| %s | %s |" % (name, " | ".join(cells))


def spread_of(static_dir):
    """U1 spread of the cells in static_dir without touching the round-14 output files."""
    old = U.OUT
    with tempfile.TemporaryDirectory() as td:
        U.OUT = Path(td)
        try:
            import io, contextlib
            with contextlib.redirect_stdout(io.StringIO()): U.spread(SimpleNamespace(dir=str(static_dir)))
            return {r["cell"]: r for r in json.loads((Path(td) / "u1_spread.json").read_text())}
        finally:
            U.OUT = old


def static_part(sd):
    T.D = sd; sp = spread_of(sd) if sd.exists() else {}
    md = ["## 1. 静态参照（协议 v2，before_dispatch，q = 1，M2；10 个 CRN 测试日 201–210）", ""]; res = {}
    for cell, label in CELLS:
        c = T.load(cell)
        md += ["### %s（`%s`）" % (label, cell), ""]
        if c is None: md += ["未取回。", ""]; continue
        P0k = "P0_price4" if c["P0_choice"] == "price4" else "P0_const"; ks = [(P0k, "P0（%s）" % ("四时段价" if P0k == "P0_price4" else "常数价")), ("P0_const", "P0 常数价"), ("P0_price4", "P0 四时段价")]
        if cell == "orig_M0":
            md += ["| 方案 | " + " | ".join(n for _, n in METRICS) + " |", "|---|" + "---|" * len(METRICS)]
            md += [row(c, "P0 常数价 p = %.3f" % float(np.ravel(c["P0_const"]["price"])[0]), "P0_const"), row(c, "P0 四时段价 " + str(np.round(c["P0_price4"]["price"], 3).tolist()), "P0_price4")]
            d = diff(days(c, "P0_const"), days(c, "P0_price4")); md += ["", "四时段价 − 常数价：%s（选用 %s）。分成固定 0.75，不搜分成；原场景车辆过剩，分成没有内部最优（第五轮诊断）。" % (T.fmt(d), c["P0_choice"]), ""]; continue
        md += ["| 方案 | " + " | ".join(n for _, n in METRICS) + " |", "|---|" + "---|" * len(METRICS),
               row(c, "P0（s = 0.75，%s）" % ("四时段价" if c["P0_choice"] == "price4" else "常数价"), P0k), row(c, "常数 (p*, s*) = (%.3f, %.3f)" % (T.pstar(c), T.sstar(c)), "const"),
               row(c, "(b) 四时段 p %s s %s" % (np.round(c["b"]["price"], 3).tolist(), np.round(c["b"]["share"], 3).tolist()), "b"), ""]
        P0d = p0(c); cd, bd = days(c, "const"), days(c, "b"); sr = sp.get(cell, {}); nz = max(sr.get("const_range", 0), sr.get("b_range", 0)) if sr else float("nan")
        eff = {"P1 − P0（常数 (p, s) − P0，双边 vs 单边）": diff(P0d, cd), "(b) − P0（四时段双边 − 四时段单边）": diff(P0d, bd), "(b) − 常数": diff(cd, bd)}
        md += ["| 比较 | 利润差（95% CI） | 相对 P0 | 判定 |", "|---|---|---|---|"]
        for k, (m, h) in eff.items():
            ok = abs(m) > h and abs(m) > nz
            md.append("| %s | %s | %+.1f%% | %s |" % (k, T.fmt((m, h)), 100 * m / P0d.mean(), ("成立" if ok else "无可测差异") + "（搜索噪声 %.0f）" % nz if nz == nz else "成立" if abs(m) > h else "无可测差异"))
        md += ["", "三方分配相对 P0：" + "；".join("%s %s" % (n, T.fmt(diff(np.array(c[P0k]["days"][m], float), np.array(c["const"]["days"][m], float)))) for m, n in METRICS if m != "profit") + "（常数 (p*, s*) − P0，配对 95% CI）。", ""]
        rg = T15.nr_range(cell); md += ["常数解近优 s 区间（p 固定为 p*，s* ± 0.1，步长 0.025）：%s（s* = %.3f）。" % (T15.rfmt(rg), T.sstar(c)), ""]
        res[cell] = dict(P1_P0=eff["P1 − P0（常数 (p, s) − P0，双边 vs 单边）"], b_P0=eff["(b) − P0（四时段双边 − 四时段单边）"], p0_mean=float(P0d.mean()))
    return md, res


def rl_paths(lines):
    os.environ.update(T2_R10="1", T2_PFX="t17", T2_R10_START="r10/proto2_nyc", T2_VAL_DAYS="8", T2_VAL_EVERY="5", T2_CKPT_EVERY="5")
    import importlib, t2_run as R, subprocess
    importlib.reload(R)   # PFX / R10 / start dir are read from the environment at import time
    out = {}
    for _, st, mk, pol, seed in lines:
        name, args = R.build(SimpleNamespace(setting=st, policy=pol, start="warm", seed=int(seed), epochs=100, passenger_model="M2", w=0.25, t3=True, market=mk))
        o = subprocess.run([sys.executable, str(ROOT / "main.py")] + args + ["--dry_run"], cwd=str(ROOT), capture_output=True, text=True).stdout
        p = json.loads(o[o.index("{"):])["paths"]; out[(pol, int(seed))] = (p["results"], p["results"].replace("/results/", "/tests/", 1))
    return out


def rl_part(root, sres):
    md = ["## 2. nyc30_sb 上的 RL：只调价（P0）对价格 + 一个全城分成（P1S3）", ""]
    if not root.exists(): return md + ["RL 结果未取回（`%s`）。" % root, ""], None
    lines = [l.split() for k in (1, 2, 3) for l in (ROOT / ("platform/manifests/t17_c_s%d.txt" % k)).read_text().splitlines() if l.strip()]
    try: paths = rl_paths(lines)
    except Exception as e: return md + ["（无法生成运行路径：%s；静态起点文件需要先复制到 `artifacts/v2_runs/r10/proto2_nyc/`）" % e, ""], None
    c = T.load("sb30_M2")
    if c is None: return md + ["静态 `sb30_M2` 未取回，无法对照。", ""], None
    P0d, cd = p0(c), days(c, "const"); run = {}; curves = []
    for (pol, sd), (rres, rtests) in sorted(paths.items(), key=lambda t: (t[0][0], t[0][1])):
        vf = root / "RL_pricing_modified" / rres / "validation_log.json"
        if not vf.exists(): continue
        v = json.loads(vf.read_text()); best = int(v["best_epoch"]); cf = root / "RL_pricing_modified" / rtests / ("crn_test_epoch%d.json" % best)
        if not cf.exists(): continue
        run[(pol, sd)] = (json.loads(cf.read_text()), v); curves.append("%s 种子 %d：" % (pol, sd) + " ".join("%d:%.0f" % (h["epoch"], h["validation_profit"]) for h in sorted(v["history"], key=lambda h: h["epoch"])))
    if not run: return md + ["未取回。", ""], None
    md += ["静态参照（10 个测试日）：P0 %.0f，常数 (p*, s*) %.0f（+%.0f）。" % (P0d.mean(), cd.mean(), (cd - P0d).mean()), "",
           "| 策略 | 种子 | CRN 利润 | 最优 epoch | RL − 同类静态（95% CI） | 相对静态 | 最终四段价格均值 | 最终四段分成 |", "|---|---|---|---|---|---|---|---|"]
    verdict = {}
    for (pol, sd), (cr, v) in run.items():
        pr = np.array(cr["profits"], float); ref = P0d if pol == "P0" else cd; d = diff(ref, pr)
        verdict.setdefault(pol, []).append((d, 100 * d[0] / ref.mean()))
        md.append("| %s | %d | %.0f | %d | %s | %+.2f%% | %s | %s |" % (pol, sd, pr.mean(), v["best_epoch"], T.fmt(d), 100 * d[0] / ref.mean(), np.round(np.mean(cr["price_period"], 0), 3).tolist(), np.round(np.mean(cr["share_period"], 0), 3).tolist()))
    md += ["", "验证利润曲线（每 5 个 epoch，8 个验证日）：", "", "```"] + curves + ["```", ""]
    md += ["### P1 − P0（同种子配对，RL 与静态两个口径）", "", "| 种子 | RL P1S3 − RL P0（95% CI） | 静态 常数 − P0（95% CI） |", "|---|---|---|"]
    for sd in (1, 2, 3):
        if ("P0", sd) in run and ("P1S3", sd) in run:
            a, b = np.array(run[("P0", sd)][0]["profits"], float), np.array(run[("P1S3", sd)][0]["profits"], float); md.append("| %d | %s | %s |" % (sd, T.fmt(diff(a, b)), T.fmt(diff(P0d, cd))))
    md += ["", "### RL 学到的区间价格差异（最优 epoch，10 个测试日平均；价格取各区在 4 个时段的均值）", "", "| 策略 | 种子 | 各时段区间价格标准差 | 价格最高 5 区（区号:价） | 价格最低 5 区 | 静态价格 |", "|---|---|---|---|---|---|"]
    stat_p = np.round(c["P0_price4"]["price"] if c["P0_choice"] == "price4" else c["P0_const"]["price"], 3).tolist(); stat_c = np.round(np.ravel(c["const"]["price"]), 3).tolist()
    for (pol, sd), (cr, v) in run.items():
        if "price_zone_period" not in cr: md.append("| %s | %d | 无区级价格 | | | |" % (pol, sd)); continue
        z = np.mean(np.array(cr["price_zone_period"], float), axis=0)   # (4, N)
        zm = z.mean(0); o = np.argsort(zm)
        md.append("| %s | %d | %s | %s | %s | %s |" % (pol, sd, np.round(z.std(1), 3).tolist(), ", ".join("%d:%.2f" % (i, zm[i]) for i in o[::-1][:5]), ", ".join("%d:%.2f" % (i, zm[i]) for i in o[:5]), stat_p if pol == "P0" else stat_c))
    md += ["", "### 三方分配（RL 3 个种子均值 vs 同类静态）", "", "| 策略 | " + " | ".join(n for _, n in METRICS if _ != "mean_active") + " |", "|---|" + "---|" * (len(METRICS) - 1)]
    for pol, ref in (("P0", "P0_price4" if c["P0_choice"] == "price4" else "P0_const"), ("P1S3", "const")):
        rs = [r[0] for (p_, s_), r in run.items() if p_ == pol]
        if rs:
            md.append("| RL %s | %s |" % (pol, " | ".join(("%.0f" if m != "driver_hourly" else "%.1f") % np.mean([np.mean(r[m]) for r in rs if m in r]) if all(m in r for r in rs) else "—" for m, _ in METRICS if m != "mean_active")))
            md.append("| 静态 %s | %s |" % (pol, " | ".join(("%.0f" if m != "driver_hourly" else "%.1f") % days(c, ref, m).mean() for m, _ in METRICS if m != "mean_active")))
    ok = [(d[0] / P0d.mean() >= 0.01, abs(d[0]) > d[1]) for d, _ in verdict.get("P0", [])]
    gain = float(np.mean([g for _, g in verdict.get("P0", [(None, float("nan"))])])) if verdict.get("P0") else float("nan")
    n_ok = sum(1 for a_, b_ in ok if b_ and a_)
    rec = "建议第二步在 nyc242_sb 上跑 RL P0 / P1S3（各 2 个种子，约 30 元）" if (gain >= 1.0 and sum(1 for (d, _) in verdict.get("P0", []) if d[0] > d[1]) >= 2) else "建议第二步只用静态口径"
    md += ["", "**第二步判定**：RL P0 相对静态 P0 平均 %+.2f%%；3 个种子中配对 CI 不含 0 且为正的有 %d 个。规则：≥ 1%% 且 ≥ 2 个种子 → %s。" % (gain, sum(1 for (d, _) in verdict.get("P0", []) if d[0] > d[1]), rec), ""]
    return md, rec


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--static-dir", default=str(W / "artifacts/v2_runs/r10/proto2_nyc")); ap.add_argument("--rl-root", default=str(W / "artifacts/platform_retrieved/t17")); a = ap.parse_args()
    md = ["# 第十七轮汇总：NYC 第一步（静态搜索、nyc30_sb 上只调价对固定分成的 RL）", "", "判定规则同第十四轮：配对 95% CI 不含 0，且幅度大于搜索噪声（U1 候选间差异）。κ̄ 沿用 `sd_v2e_w025_bdB`（第九轮核对：before_dispatch 下 nyc30_sb 在线车数偏差 +0.01%，nyc242_sb +0.06%，< 1%，未重标定）。", ""]
    s_md, sres = static_part(Path(a.static_dir)); md += s_md
    r_md, rec = rl_part(Path(a.rl_root), sres); md += r_md
    (OUT / "t17_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8"); print("\n".join(md))


if __name__ == "__main__":
    main()
