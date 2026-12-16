#!/usr/bin/env python
"""Round 11 follow-up 2 (t13): (1) disclosure re-solve with baseline candidates and recalibrated c, (2) price-cap sensitivity and the static interaction table.
  python tools/t13_summary.py [--dir ../artifacts/v2_runs/r10/proto2]  -> artifacts/v2_runs/r11/t13_summary.{md,json}"""
import argparse, json
from pathlib import Path
import numpy as np
W = Path(__file__).resolve().parents[2]; OUT = W / "artifacts/v2_runs/r11"
KS = [("profit", "平台利润"), ("driver_hourly", "司机时薪"), ("driver_income", "司机总收入"), ("mean_active", "在线车数"), ("consumer_surplus", "乘客剩余"), ("orders", "订单")]
MK = ["M0", "T3c", "M3", "M2"]


def load(d, name):
    f = d / (name + ".json"); return json.loads(f.read_text()) if f.exists() else None


def p0(c): return c["P0_price4" if c["P0_choice"] == "price4" else "P0_const"]


def pm(x, y):   # paired mean diff and 95% half width
    d = np.array(y, float) - np.array(x, float); return float(d.mean()), float(1.96 * d.std(ddof=1) / np.sqrt(len(d)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=str(W / "artifacts/v2_runs/r10/proto2")); a = ap.parse_args(); d = Path(a.dir)
    md = ["## t13：披露 A 重求（候选集含基线解、c 在 before_dispatch 下重标定）与价格上限敏感性", ""]; js = {}
    base = load(d, "S1_M2")
    md += ["### 1. 披露重求（S1×M2；c = 0.31698，κ̄ 不变；差值 = 情景 − 基线，配对 95% CI）", ""]
    for nm, lab in (("const", "常数解"), ("b", "(b)")):
        md += ["**%s**" % lab, "", "| 情景 | 价格 / 分成 | " + " | ".join(n for _, n in KS) + " |", "|---|---|" + "---|" * len(KS), "| 基线 | %s / %s | %s |" % (np.round(base[nm]["price"], 3).tolist(), np.round(base[nm]["share"], 3).tolist(), " | ".join("%.1f" % np.mean(base[nm]["days"][k]) for k, _ in KS))]
        for sc in ("discA2", "discAB2", "discB2"):
            c = load(d, "S1_M2_" + sc)
            if c is None: md.append("| %s | 未取回 | |" % sc); continue
            x = c[nm]; cells = []
            for k, _ in KS:
                m, h = pm(base[nm]["days"][k], x["days"][k]); cells.append("%.1f (%+.1f ±%.1f)" % (np.mean(x["days"][k]), m, h)); js.setdefault("disc", {}).setdefault(sc, {}).setdefault(nm, {})[k] = (float(np.mean(x["days"][k])), m, h)
            md.append("| %s | %s / %s | %s |" % (sc, np.round(x["price"], 3).tolist(), np.round(x["share"], 3).tolist(), " | ".join(cells)))
        md.append("")
    md += ["搜索样本上的保底检查（(b) 候选 3 = 基线 (b) 原样；选中的候选的搜索日利润 ≥ 基线）：", "", "| 情景 | 选中候选 | 选中候选的搜索日利润 | 基线 (b) 的搜索日利润 |", "|---|---|---|---|"]
    for sc in ("discA2", "discAB2", "discB2"):
        c = load(d, "S1_M2_" + sc)
        if c is None: continue
        bs = {x["seed"]: x for x in c["b_search"]}; md.append("| %s | %d | %.0f | %.0f |" % (sc, c["b_search_selected_seed"], bs[c["b_search_selected_seed"]]["search_profit_pooled"], bs[3]["search_profit_pooled"]))
    md += ["", "### 2. 价格上限敏感性：S0/S1 × {M0, T3c, M3, M2}，上限 3.0（协议 v2）/ 4.0 / 5.0", "",
           "| 设定 | 市场 | 上限 | 常数 (p*, s*) | 常数利润 | (b) 价格 | (b) 利润 | P0 利润（价格） | 上限处的 P0 / 常数 |", "|---|---|---|---|---|---|---|---|---|"]
    cells = {}
    for st in ("S0", "S1"):
        for mk in MK:
            for cap, tag in ((3, ""), (4, "_pmax4"), (5, "_pmax5")):
                c = load(d, "%s_%s%s" % (st, mk, tag))
                if c is None: continue
                cells[(st, mk, cap)] = c; pr = np.ravel(c["const"]["price"])[0]; q0 = p0(c)
                md.append("| %s | %s | %d | (%.3f, %.3f) | %.0f | %s | %.0f | %.0f (%s) | %s / %s |" % (st, mk, cap, pr, np.ravel(c["const"]["share"])[0], np.mean(c["const"]["days"]["profit"]), np.round(c["b"]["price"], 2).tolist(), np.mean(c["b"]["days"]["profit"]),
                          np.mean(q0["days"]["profit"]), np.round(q0["price"], 2).tolist(), "是" if max(q0["price"]) >= cap - 1e-9 else "否", "是" if pr >= cap - 1e-9 else "否"))
    md += ["", "静态交互表（(b) − P0 相对 M0；effect(m) = [(b)−P0]_m − [(b)−P0]_M0；各市场天独立，CI = 1.96·√(Σ方差/20)）：", "", "| 设定 | 上限 | 只开乘客侧 M3 | 只开司机侧 T3c | 两者之和 | 两侧都开 M2 | 双侧 − 和 |", "|---|---|---|---|---|---|---|"]
    for st in ("S0", "S1"):
        for cap in (3, 4, 5):
            if not all((st, mk, cap) in cells for mk in MK): continue
            D = {mk: np.array(cells[(st, mk, cap)]["b"]["days"]["profit"], float) - np.array(p0(cells[(st, mk, cap)])["days"]["profit"], float) for mk in MK}
            v = {mk: D[mk].var(ddof=1) / len(D[mk]) for mk in MK}; mu = {mk: D[mk].mean() for mk in MK}
            e3, et, e2 = mu["M3"] - mu["M0"], mu["T3c"] - mu["M0"], mu["M2"] - mu["M0"]
            h = lambda *ks, c=(): 1.96 * np.sqrt(sum(v[k] for k in ks))
            f = lambda m, hh: "%+.0f ±%.0f" % (m, hh)
            hs = 1.96 * np.sqrt(v["M3"] + v["T3c"] + 2 * v["M0"]); hi = 1.96 * np.sqrt(sum(v.values()))
            js.setdefault("interaction", {})["%s_%d" % (st, cap)] = dict(M3=e3, T3c=et, sum=e3 + et, M2=e2, inter=e2 - e3 - et)
            md.append("| %s | %d | %s | %s | %s | %s | %s |" % (st, cap, f(e3, h("M3", "M0")), f(et, h("T3c", "M0")), f(e3 + et, hs), f(e2, h("M2", "M0")), f(e2 - e3 - et, hi)))
    (OUT / "t13_summary.md").write_text("\n".join(md) + "\n"); (OUT / "t13_summary.json").write_text(json.dumps(js, indent=1, default=float)); print("\n".join(md))


if __name__ == "__main__":
    main()
