#!/usr/bin/env python
"""Round 10 final tables from protocol-v2 cells (artifacts/v2_runs/r10/proto2): new vs old (b) gain, allocation robustness, RL gap to the new references.
  python tools/r10_final.py  ->  artifacts/v2_runs/r10/proto2_summary.{md,json}"""
import json
from pathlib import Path
import numpy as np
W = Path(__file__).resolve().parents[2] / "artifacts/v2_runs/r10"
P = W / "proto2"
METRICS = [("profit", "利润"), ("driver_income", "司机总收入"), ("driver_hourly", "司机时薪"), ("orders", "订单"), ("consumer_surplus", "乘客剩余")]


def old_file(cell):
    s, m = cell.split("_")[:2]
    rest = cell[len(s) + len(m) + 2:] if len(cell) > len(s) + len(m) + 1 else ""
    if rest == "":
        return W / "static_B" / ("%s_%s.json" % (s, m)) if (s, m) != ("S1", "M2") else W / "q3" / "S1_M2_M2_q1.0_dk3.7.json"
    if m == "M0":
        return W / "q3" / ("S1_M0_M0%s.json" % rest)
    return W / "q3" / ("S1_M2_M2%s.json" % rest)


def mean(x):
    return float(np.mean(x))


def main():
    cells = sorted(f for f in P.glob("*.json") if not any(t in f.name for t in ("_start_", "_constgrid", "_cs")))
    js, md = {}, []
    md += ["### 新旧参照的 (b) 增益（协议 v2 对旧协议）", "", "| 格 | 新常数 (p*, s*) | 新 (b) 增益 %（选中，95% CI） | 新 3 种子范围 % | 旧常数 | 旧 (b) 增益 % | 旧 3 种子范围 % | 常数利润 新/旧 | 常数的 3 种子测试利润范围（新） |", "|---|---|---|---|---|---|---|---|---|"]
    for f in cells:
        d = json.loads(f.read_text()); cell = d["cell"]; o = None
        of = old_file(cell)
        if of.exists():
            o = json.loads(of.read_text())
        cp = (d["const"]["price"][0], d["const"]["share"][0]); cpm = mean(d["const"]["days"]["profit"])
        md.append("| %s | (%.3f, %.3f) | %+.2f ±%.2f | %+.2f 到 %+.2f | %s | %s | %s | %.0f / %s | %.0f–%.0f |" % (
            cell, cp[0], cp[1], d["b_gain_pct"][0], d["b_gain_pct"][1], d["b_gain_range_pct"][0], d["b_gain_range_pct"][1],
            "-" if o is None else "(%.3f, %.2f)" % (o["const"]["price"][0], o["const"]["share"][0]), "-" if o is None else "%+.2f ±%.2f" % tuple(o["b_gain_pct"]),
            "-" if (o is None or "b_gain_range_pct" not in o) else "%+.2f 到 %+.2f" % tuple(o["b_gain_range_pct"]),
            cpm, "-" if o is None else "%.0f" % mean(o["const"]["days"]["profit"]), *d["const_range_test_profit"]))
        js[cell] = dict(gain=d["b_gain_pct"], range=d["b_gain_range_pct"], const=cp, old=None if o is None else dict(gain=o["b_gain_pct"], const=[o["const"]["price"][0], o["const"]["share"][0]]))
    md += ["", "### 分配结论的稳健性：3 个搜索种子的 (b) 解 × 利润在最优常数解 1% 以内的常数网格点", "",
           "（常数点集 = 细网格上 24 个搜索日合并平均利润不低于网格最大值 99% 的点；Δ = (b) − 常数，20 个测试日的平均；“一致”= 所有组合同号，否则标“不确定”）", "",
           "| 格 | 近优常数点数 | " + " | ".join("%s（最小…最大）" % n for _, n in METRICS) + " |", "|---|---|" + "---|" * len(METRICS)]
    for f in cells:
        d = json.loads(f.read_text()); cell = d["cell"]; gf = P / (cell + "_constgrid.json")
        if not gf.exists() or not all("days" in c for c in d["b_search"]):
            continue
        g = json.loads(gf.read_text()); pm = np.array(g["search_pooled_mean"]); near = [i for i in range(len(pm)) if pm[i] >= 0.99 * pm.max()]
        row, rob = [], {}
        for key, name in METRICS:
            vals = np.array([[mean(np.array(c["days"][key]) - np.array(g["points"][k]["days"][key])) for k in near] for c in d["b_search"]])
            lo, hi = float(vals.min()), float(vals.max())
            sign = "+" if lo > 0 else ("−" if hi < 0 else "不确定")
            rob[key] = dict(min=lo, max=hi, direction=sign)
            row.append("%+.0f…%+.0f %s" % (lo, hi, "" if sign == "不确定" else "（一致 %s）" % sign) if key != "driver_hourly" else "%+.1f…%+.1f %s" % (lo, hi, "" if sign == "不确定" else "（一致 %s）" % sign))
        md.append("| %s | %d | %s |" % (cell, len(near), " | ".join(r + ("（不确定）" if "一致" not in r else "") for r in row)))
        js[cell]["robust"] = dict(n_near=len(near), metrics=rob)
    (W / "proto2_summary.json").write_text(json.dumps(js, indent=1)); (W / "proto2_summary.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main()
