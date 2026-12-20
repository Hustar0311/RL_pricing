#!/usr/bin/env python
"""Round 19 summary.  python tools/t19_summary.py [--rl-root ../artifacts/platform_retrieved/t19]
-> artifacts/v2_runs/r11/t19_summary.md
nyc242_sb, D2 setting (epoch-0 validation, exploration noise x 0.25, actor lr 3e-6), seed 1, 30 epochs, P0 and P1S3.
Main criterion (fixed before the results): CRN profit (10 test days, seeds 201-210) of the EPOCH-30 policy vs the static solution of the same class, paired 95% CI;
both policies within -2% -> "RL holds the static solution on 242 zones"; either below -2% -> report the shortfall as is (no further runs)."""
import argparse, json, os, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import t14_summary as T  # noqa
from t14_summary import diff, days, p0, ROOT, W, OUT  # noqa

EXTRA = "--validate_at_start --explore_noise_scale 0.25 -alr 0.000003 --checkpoint_light"
RUNS = [("d19a", "P0"), ("d19b", "P1S3"), ("d19c", "P1S3")]   # d19c = d19b with kappa_lr 0.00009 (0.0003 x 0.3)
LABEL = {"d19a": "P0", "d19b": "P1S3（kappa_lr 3e-4）", "d19c": "P1S3（kappa_lr 9e-5）"}
THRESH = -2.0


def paths(setting, pfx, extra, pol, start):
    import importlib, subprocess
    os.environ["T2_KAPPA_LR"] = "0.00009" if pfx == "d19c" else "0.0003"
    os.environ.update(T2_R10="1", T2_PFX=pfx, T2_R10_START=start, T2_EPOCHS="30", T2_VAL_DAYS="8", T2_VAL_EVERY="5", T2_CKPT_EVERY="5" if setting == "N242" else "1", T2_EXTRA=extra)
    import t2_run as R
    importlib.reload(R)
    name, args = R.build(SimpleNamespace(setting=setting, policy=pol, start="warm", seed=1, epochs=30, passenger_model="M2", w=0.25, t3=True, market="M2"))
    o = subprocess.run([sys.executable, str(ROOT / "main.py")] + args + ["--dry_run"], cwd=str(ROOT), capture_output=True, text=True).stdout
    p = json.loads(o[o.index("{"):])["paths"]
    return p["results"], p["results"].replace("/results/", "/tests/", 1)


def curve(root, rres):
    f = root / "RL_pricing_modified" / rres / "validation_log.json"
    if not f.exists(): return None
    v = json.loads(f.read_text()); return sorted(v["history"], key=lambda h: h["epoch"]), int(v["best_epoch"])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rl-root", default=str(W / "artifacts/platform_retrieved/t19"))
    ap.add_argument("--r18-root", default=str(W / "artifacts/platform_retrieved/t18a")); ap.add_argument("--static-dir", default=str(W / "artifacts/v2_runs/r10/proto2_nyc")); a = ap.parse_args()
    root, r18 = Path(a.rl_root), Path(a.r18_root)
    T.D = Path(a.static_dir); c = T.load("sb_M2")
    md = ["# 第十九轮汇总：nyc242_sb 上 RL 能否守住静态解", "", "设置：nyc242_sb，协议 v2，M2，`sd_v2e_w025_bdB`，before_dispatch，q = 1，2880 分钟日；D2 = 第 0 轮验证 + 探索噪声 ×0.25 + actor 学习率 3e-6（×0.3）；种子 1，30 轮；验证 8 个日，第 0、5、…、30 轮；检查点为只含权重的轻量版（不含回放，不能续训）。", "",
          "**判据（事先写定）**：第 30 轮策略在 10 个 CRN 测试日上相对同类静态解的利润差；两个策略都在 −2% 以内 → “242 区上用保守更新的 RL 能守住静态解”；任一低于 −2% → 照实报告偏离，不追加运行。", ""]
    if not root.exists() or c is None:
        md += ["未取回（`%s`）。" % root]
    else:
        P0d, cd = p0(c), days(c, "const"); ref = {"P0": ("静态 P0", P0d), "P1S3": ("静态常数解", cd)}
        rows, curves, notes, zone, res = [], [], [], [], {}
        for pfx, pol in RUNS:
            try: rres, rtests = paths("N242", pfx, EXTRA, pol, "r10/proto2_nyc")
            except Exception as e: notes.append("%s 路径无法生成：%s" % (pol, e)); continue
            cv = curve(root, rres)
            if cv is None: notes.append("%s 未取回" % pol); continue
            hist, best = cv; v0 = hist[0]["validation_profit"]
            curves.append("%s：" % LABEL[pfx] + " ".join("%d:%.0f(%+.1f%%)" % (h["epoch"], h["validation_profit"], 100 * (h["validation_profit"] / v0 - 1)) for h in hist))
            for ep in sorted({30, best}):
                cf = root / "RL_pricing_modified" / rtests / ("crn_test_epoch%d.json" % ep)
                if not cf.exists(): notes.append("%s 第 %d 轮 CRN 文件缺失" % (pol, ep)); continue
                cr = json.loads(cf.read_text()); pr = np.array(cr["profits"], float); rname, rd = ref[pol]; d = diff(rd, pr); pct = 100 * d[0] / rd.mean()
                tag = "主判据" if ep == 30 else "验证最优 epoch"
                rows.append("| %s | %s（第 %d 轮） | %.0f | %.0f | %s | %+.2f%% | %s | %s | %s |" % (LABEL[pfx], tag, ep, rd.mean(), pr.mean(), T.fmt(d), pct, "CI 覆盖 0" if abs(d[0]) <= d[1] else ("显著低" if d[0] < 0 else "显著高"),
                            np.round(np.mean(cr["price_period"], 0), 3).tolist(), np.round(np.mean(cr["share_period"], 0), 3).tolist()))
                if ep == 30:
                    res[pfx] = pct
                    if "price_zone_period" in cr:
                        z = np.mean(np.array(cr["price_zone_period"], float), axis=0); zone.append("| %s | %s | %.3f |" % (LABEL[pfx], np.round(z.std(1), 3).tolist(), z.std()))
        md += ["## 主结果", "", "| 策略 | 评估点 | 静态同类解利润 | RL 利润 | RL − 静态（95% CI） | 相对静态 | 是否显著 | 四时段价格 | 四时段分成 |", "|---|---|---|---|---|---|---|---|---|"] + rows + [""]
        if "d19a" in res and "d19b" in res:
            ok = all(res[k] > THRESH for k in ("d19a", "d19b"))
            md += ["**判定（原设计，d19a + d19b）**：" + ("两个策略第 30 轮都在 −2%% 以内（P0 %+.2f%%，P1S3 %+.2f%%）→ 242 区上用保守更新的 RL 能守住静态解。" % (res["d19a"], res["d19b"]) if ok else
                    "至少一个策略第 30 轮低于 −2%%（P0 %+.2f%%，P1S3 %+.2f%%）→ 242 区上即使保守更新也会偏离，不追加运行。" % (res["d19a"], res["d19b"])), ""]
        if "d19c" in res:
            md += ["**d19c（P1S3，kappa_lr ×0.3 = 9e-5，其余同 d19b）**：第 30 轮 %+.2f%%（%s −2%%）；d19b 为 %+.2f%%。" % (res["d19c"], "在" if res["d19c"] > THRESH else "低于", res.get("d19b", float("nan"))), ""]
        # share and validation profit at each validation point, d19b vs d19c
        tab = {}
        for pfx in ("d19b", "d19c"):
            try: rres, _ = paths("N242", pfx, EXTRA, "P1S3", "r10/proto2_nyc")
            except Exception: continue
            cv = curve(root, rres); tl = root / "RL_pricing_modified" / rres / "train_log_30.csv"
            if cv is None or not tl.exists(): continue
            import csv
            kap = {int(r_["epoch"]) + 1: float(r_["kappa"]) for r_ in csv.DictReader(open(tl))}
            kap[0] = 0.15
            tab[pfx] = ({h["epoch"]: h["validation_profit"] for h in cv[0]}, kap)
        if tab:
            md += ["## P1S3：每个验证点的分成与验证利润（d19b：kappa_lr 3e-4；d19c：9e-5）", "", "分成取训练日志里该 epoch 结束时的 `kappa`（第 0 轮为起点 0.15）。", "",
                   "| epoch | " + " | ".join("%s 分成 | %s 验证利润（相对第 0 轮）" % (k, k) for k in tab) + " |", "|---|" + "---|---|" * len(tab)]
            for e in range(0, 31, 5):
                md.append("| %d | " % e + " | ".join(("%.4f | %.0f（%+.1f%%）" % (v[1].get(e, float("nan")), v[0][e], 100 * (v[0][e] / v[0][0] - 1))) if e in v[0] else "— | —" for v in tab.values()) + " |")
            md.append("")
        md += ["## 验证利润曲线（8 个验证日，括号内为相对第 0 轮）", "", "```"] + curves + ["```", ""]
        if zone:
            md += ["## 区间价格差异（第 30 轮策略，10 个测试日平均）", "", "| 策略 | 各时段区间价格标准差 | 全体标准差 |", "|---|---|---|"] + zone + [""]
        # comparison with nyc30_sb D2 (round 18)
        cmp_ = []
        for pol in ("P0", "P1S3"):
            try:
                r30, _ = paths("N30", "d18c", "--validate_at_start --val_early_every 2 --val_early_until 10 --explore_noise_scale 0.25 -alr 0.000003", pol, "r10/proto2_nyc")
            except Exception: continue
            c30 = curve(r18, r30); c242 = None
            try: r242, _ = paths("N242", {"P0": "d19a", "P1S3": "d19b"}[pol], EXTRA, pol, "r10/proto2_nyc"); c242 = curve(root, r242)
            except Exception: pass
            if c30 and c242:
                f = lambda h: {x["epoch"]: x["validation_profit"] / h[0][0]["validation_profit"] - 1 for x in h[0]}
                a30, a242 = f(c30), f(c242)
                cmp_.append("| %s | %s | %s |" % (pol, " / ".join("%+.1f%%" % (100 * a30[e]) if e in a30 else "—" for e in (10, 30)), " / ".join("%+.1f%%" % (100 * a242[e]) if e in a242 else "—" for e in (10, 30))))
        if cmp_: md += ["## 与 nyc30_sb D2（第十八轮）的对照：验证利润相对第 0 轮，第 10 轮 / 第 30 轮", "", "| 策略 | nyc30_sb | nyc242_sb |", "|---|---|---|"] + cmp_ + [""]
        md += notes + [""] if notes else []
    (OUT / "t19_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8"); print("\n".join(md))


if __name__ == "__main__":
    main()
