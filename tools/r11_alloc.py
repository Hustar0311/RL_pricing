#!/usr/bin/env python
"""Round 11: allocation table of the static solutions (P0 = best constant price at s = 0.75, constant (p*, s*), (b) 4-period) in the six grid cells
S0/S1 x M0/M1/M2 (protocol v2, 20 CRN test days, before_dispatch, target-B kappa): platform profit, driver income, driver hourly pay, orders, online vehicles, passenger surplus.
  python tools/r11_alloc.py   -> artifacts/v2_runs/r11/alloc_table.{md,json}.  Local, no simulation (reads artifacts/v2_runs/r10/proto2/<cell>.json).
Differences are against the constant solution, day-paired, 95% CI = 1.96 sd / sqrt(20).  Passenger surplus = scaled consumer_surplus of evaluation.py (M0: proxy only)."""
import json
from pathlib import Path
import numpy as np
W = Path(__file__).resolve().parents[2]; P = W / "artifacts/v2_runs/r10/proto2"; OUT = W / "artifacts/v2_runs/r11"; OUT.mkdir(parents=True, exist_ok=True)
K = [("profit", "平台利润"), ("driver_income", "司机总收入"), ("driver_hourly", "司机时薪"), ("orders", "订单"), ("mean_active", "在线车数"), ("consumer_surplus", "乘客剩余")]
md = ["## 静态解的分配表（协议 v2，20 个 CRN 测试日；差值 = 解 − 常数解，括号为配对 95% CI）", "", "乘客剩余在 M0 下只是代理指标（没有进入机制，见 `evaluation.py`）。P0 的价格是 s = 0.75 下的最优常数价；P0 四时段价是另一行。", ""]
js = {}
for st in ("S0", "S1"):
    for mk in ("M0", "M1", "M2"):
        d = json.loads((P / ("%s_%s.json" % (st, mk))).read_text()); c = d["const"]["days"]; js[st + "_" + mk] = {}
        md += ["### %s × %s" % (st, mk), "", "| 解 | 价格 / 分成 | " + " | ".join(n for _, n in K) + " |", "|---|---|" + "---|" * len(K)]
        for name, key in (("P0（常数价，s = 0.75）", "P0_const"), ("P0（四时段价，s = 0.75）", "P0_price4"), ("常数 (p*, s*)", "const"), ("(b) 四时段", "b")):
            x = d[key]; days = x["days"]
            ps = "%s / %s" % (np.round(np.atleast_1d(x["price"]), 3).tolist(), np.round(np.atleast_1d(x["share"]), 3).tolist())
            cells, rec = [], {}
            for k, _ in K:
                v = np.array(days[k], float); diff = v - np.array(c[k], float); half = 1.96 * diff.std(ddof=1) / np.sqrt(len(v))
                rec[k] = dict(mean=float(v.mean()), diff=float(diff.mean()), ci=float(half))
                cells.append("%.1f" % v.mean() if key == "const" else "%.1f（%+.1f ±%.1f）" % (v.mean(), diff.mean(), half))
            js[st + "_" + mk][key] = dict(price=np.atleast_1d(x["price"]).tolist(), share=np.atleast_1d(x["share"]).tolist(), **rec)
            md.append("| %s | %s | %s |" % (name, ps, " | ".join(cells)))
        md.append("")
(OUT / "alloc_table.md").write_text("\n".join(md) + "\n"); (OUT / "alloc_table.json").write_text(json.dumps(js, indent=1)); print("\n".join(md))
