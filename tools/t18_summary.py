#!/usr/bin/env python
"""Round 18 summary.  python tools/t18_summary.py [--rl-root ../artifacts/platform_retrieved/t18a] [--floor ../artifacts/v2_runs/r18/sb30_floor.json]
-> artifacts/v2_runs/r11/t18_summary.md
 A  nyc30_sb RL diagnostics (seed 1, P0 and P1S3, 30 epochs): D0 epoch-0 validation, D1 + noise x 0.25, D2 + actor lr x 0.3.  Validation curve (epochs 0,2,..,10,15,..,30), best epoch,
    CRN profit of the best epoch vs the static solution of the same class (paired 95% CI), learned four-period prices and shares.
 B  static sensitivity to a share floor: constant and four-period price at fixed s in {0.30, 0.325, 0.35, 0.50, 0.525, 0.55}; retained two-sided value = (profit(s) - P0) / (constant (p*, s*) - P0)."""
import argparse, json, os, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import t14_summary as T  # noqa
from t14_summary import diff, days, p0, ROOT, W, OUT  # noqa

GROUPS = [("D0", "d18a", "--validate_at_start --val_early_every 2 --val_early_until 10", "只加第 0 轮验证"),
          ("D1", "d18b", "--validate_at_start --val_early_every 2 --val_early_until 10 --explore_noise_scale 0.25", "D0 + 探索噪声 ×0.25"),
          ("D2", "d18c", "--validate_at_start --val_early_every 2 --val_early_until 10 --explore_noise_scale 0.25 -alr 0.000003", "D1 + actor 学习率 ×0.3")]
METRICS = [("profit", "利润"), ("driver_income", "司机总收入"), ("driver_hourly", "司机时薪"), ("orders", "订单"), ("consumer_surplus", "乘客剩余"), ("mean_active", "平均在线车数")]


def run_paths(pfx, extra, pol):
    import importlib
    os.environ.update(T2_R10="1", T2_PFX=pfx, T2_R10_START="r10/proto2_nyc", T2_EPOCHS="30", T2_VAL_DAYS="8", T2_VAL_EVERY="5", T2_CKPT_EVERY="1", T2_EXTRA=extra)
    import t2_run as R, subprocess
    importlib.reload(R)
    name, args = R.build(SimpleNamespace(setting="N30", policy=pol, start="warm", seed=1, epochs=30, passenger_model="M2", w=0.25, t3=True, market="M2"))
    o = subprocess.run([sys.executable, str(ROOT / "main.py")] + args + ["--dry_run"], cwd=str(ROOT), capture_output=True, text=True).stdout
    p = json.loads(o[o.index("{"):])["paths"]
    return p["results"], p["results"].replace("/results/", "/tests/", 1)


def part_a(root, c):
    md = ["## A. nyc30_sb 上 RL 偏离静态起点的诊断（种子 1，30 轮）", ""]
    if not root.exists() or c is None:
        return md + ["未取回（`%s`）。" % root, ""]
    P0d, cd = p0(c), days(c, "const")
    ref = {"P0": ("静态 P0", P0d), "P1S3": ("静态常数解", cd)}
    rows, curves, notes = [], [], []
    for g, pfx, extra, label in GROUPS:
        for pol in ("P0", "P1S3"):
            try: rres, rtests = run_paths(pfx, extra, pol)
            except Exception as e: notes.append("%s %s 路径无法生成：%s" % (g, pol, e)); continue
            vf = root / "RL_pricing_modified" / rres / "validation_log.json"
            if not vf.exists(): notes.append("%s %s 未取回" % (g, pol)); continue
            v = json.loads(vf.read_text()); hist = sorted(v["history"], key=lambda h: h["epoch"]); best = int(v["best_epoch"])
            v0 = next((h["validation_profit"] for h in hist if h["epoch"] == 0), None)
            curves.append("%s %s：" % (g, pol) + " ".join("%d:%.0f" % (h["epoch"], h["validation_profit"]) for h in hist))
            cf = root / "RL_pricing_modified" / rtests / ("crn_test_epoch%d.json" % best)
            if not cf.exists(): notes.append("%s %s 最优 epoch %d 的 CRN 文件缺失" % (g, pol, best)); continue
            cr = json.loads(cf.read_text()); pr = np.array(cr["profits"], float); rname, rd = ref[pol]; d = diff(rd, pr); pct = 100 * d[0] / rd.mean()
            cover = abs(d[0]) <= d[1]
            rows.append("| %s（%s） | %s | %d | %s | %.0f | %s | %+.2f%%（%s） | %s | %s |" % (g, label, pol, best, ("%.0f" % v0) if v0 is not None else "—", pr.mean(), T.fmt(d), pct, "CI 覆盖 0" if cover else ("显著低" if d[0] < 0 else "显著高"),
                        np.round(np.mean(cr["price_period"], 0), 3).tolist(), np.round(np.mean(cr["share_period"], 0), 3).tolist()))
    md += ["| 组 | 策略 | 最优 epoch | 第 0 轮验证利润 | 最优点 CRN 利润 | RL − 静态同类解（95% CI） | 相对静态 | 四时段价格 | 四时段分成 |", "|---|---|---|---|---|---|---|---|---|"] + rows
    md += ["", "静态参照（10 个测试日）：P0 %.0f，常数 (p*, s*) %.0f。" % (P0d.mean(), cd.mean()), "", "验证利润曲线（8 个验证日；第 0 轮为热启动策略本身）：", "", "```"] + curves + ["```", ""]
    md += notes + [""] if notes else []
    best0 = [r for r in rows if "| 0 |" in r]
    md += ["**读法**：最优 epoch = 0 表示训练过程中没有任何一次验证超过起点策略（“训练从静态起点出发不能改进，且会偏离”）；D1/D2 若最优点相对静态在 ±1% 内且 CI 覆盖 0，则偏离主要来自探索噪声 / 更新幅度。", ""]
    return md


def part_b(path, c):
    md = ["## B. nyc30_sb 分成下限的静态敏感性（协议 v2，价格搜索，10 个 CRN 测试日）", ""]
    if not path.exists() or c is None:
        return md + ["未取回（`%s`）。" % path, ""]
    r = json.loads(path.read_text()); P0d, cd, bd = p0(c), days(c, "const"), days(c, "b")
    base = P0d.mean(); gap = cd.mean() - base
    md += ["参照：P0（s = 0.75，四时段价）%.0f；常数解 (p*, s*) = (%.3f, %.3f) %.0f；(b) %.0f。分成固定在下列取值，只搜价格；“保留的双边价值” = (利润 − P0) / (常数解 − P0)（常数解 − P0 = %.0f）。" % (base, c["const"]["price"][0], c["const"]["share"][0], cd.mean(), bd.mean(), gap), "",
           "| 分成 s | 方案 | 价格 | 利润 | 司机总收入 | 司机时薪 | 订单 | 乘客剩余 | 在线车数 | 保留的双边价值 | 相对 P0（95% CI） |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for key in sorted(r["by_share"], key=float):
        e = r["by_share"][key]
        for kind, lab in (("const", "常数价"), ("price4", "四时段价")):
            if e[kind] is None: continue
            dd = e[kind]["days"]; pr = np.array(dd["profit"], float)
            price = ("%.3f" % e[kind]["price"]) if kind == "const" else str(np.round(e[kind]["price"], 3).tolist())
            md.append("| %.3f | %s%s | %s | %.0f | %.0f | %.1f | %.0f | %.0f | %.0f | %.1f%% | %s |" % (float(key), lab, "（选用）" if e["choice"] == kind else "", price, pr.mean(), np.mean(dd["driver_income"]), np.mean(dd["driver_hourly"]),
                        np.mean(dd["orders"]), np.mean(dd["consumer_surplus"]), np.mean(dd["mean_active"]), 100 * (pr.mean() - base) / gap, T.fmt(diff(P0d[:len(pr)], pr))))
    md += ["", "**约束最优核对**（s ≥ s_min）：每个下限取 s_min、s_min + 0.025、s_min + 0.05 三点，按常数价的利润比较（四时段价只在 s_min 上搜）；利润随 s 单调下降则约束最优就在 s_min：", ""]
    for fl in r["floors"]:
        pts = [(float(k), np.mean(r["by_share"][k]["const"]["days"]["profit"])) for k in sorted(r["by_share"], key=float) if fl - 1e-9 <= float(k) <= fl + 0.05 + 1e-9]
        mono = all(pts[i][1] >= pts[i + 1][1] for i in range(len(pts) - 1))
        md.append("- s_min = %.2f：%s；%s。" % (fl, "，".join("s = %.3f → %.0f" % p for p in pts), "单调下降，约束最优在 s_min" if mono else "不单调，约束最优不在 s_min"))
    return md + [""]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rl-root", default=str(W / "artifacts/platform_retrieved/t18a")); ap.add_argument("--floor", default=str(W / "artifacts/v2_runs/r18/sb30_floor.json"))
    ap.add_argument("--static-dir", default=str(W / "artifacts/v2_runs/r10/proto2_nyc")); a = ap.parse_args()
    T.D = Path(a.static_dir); c = T.load("sb30_M2")
    md = ["# 第十八轮汇总：NYC 收尾诊断", "", "设置同第十七轮：nyc30_sb，协议 v2，before_dispatch，q = 1，M2，预设 `sd_v2e_w025_bdB`；RL 热启动与第十七轮相同。", ""]
    md += part_a(Path(a.rl_root), c) + part_b(Path(a.floor), c)
    (OUT / "t18_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8"); print("\n".join(md))


if __name__ == "__main__":
    main()
