#!/usr/bin/env python
"""Round 10: exit-friction table.  Per cell (b) gain (selected search seed, paired 95% CI, range over the 3 search seeds) and, for the constant solution and (b) side by side,
driver hourly pay, total driver income, passenger orders and passenger surplus (evaluation.summarize consumer_surplus, logit log-sum, served-weighted), platform profit, online vehicles.
Writes artifacts/v2_runs/r10/q_table.{md,json}."""
import json
from pathlib import Path
import numpy as np
W = Path(__file__).resolve().parents[2] / "artifacts/v2_runs/r10"


def cs_of(f, k, d):
    g = f.with_name(f.stem + "_cs.json")
    if "consumer_surplus" in d[k]["days"]:
        return d[k]["days"]["consumer_surplus"]
    return json.loads(g.read_text())[k]["consumer_surplus"] if g.exists() else None


def paired(a, b):
    x = np.array(b, float) - np.array(a, float); return float(x.mean()), float(1.96 * x.std(ddof=1) / np.sqrt(len(x)))


cells = [("M2", dk, q) for dk in (3.7, 0.0) for q in (0.0, 0.25, 0.5, 0.75, 0.9, 0.999, 1.0)] + [("M0", None, q) for q in (0.0, 0.5, 1.0)]
rows, md = [], []
md.append("| 市场 | Δκ | q | (b) 增益 %(选中种子, 95% CI) | 3 个种子范围 % | 常数 (p*, s*) | 利润 常数→(b) | 司机时薪 常数→(b) | 司机总收入 常数→(b) | 订单 常数→(b) | 乘客剩余 常数→(b) | 在线车辆 常数→(b) |")
md.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
for mk, dk, q in cells:
    if mk == "M2":
        f = W / "q3" / ("S1_M2_M2_q%s_dk%s.json" % (q, dk))
    elif q == 1.0:
        f = W / "static_B" / "S1_M0.json"
    else:
        f = W / "q3" / ("S1_M0_M0_q%s.json" % q)
    if not f.exists():
        continue
    d = json.loads(f.read_text()); c, b = d["const"]["days"], d["b"]["days"]
    cs_c, cs_b = cs_of(f, "const", d), cs_of(f, "b", d)
    m = lambda x: float(np.mean(x))
    r = dict(market=mk, dk=dk, q=q, gain=d["b_gain_pct"], rng=d["b_gain_range_pct"], const_ps=[d["const"]["price"][0], d["const"]["share"][0]],
             profit=[m(c["profit"]), m(b["profit"])], hourly=[m(c["driver_hourly"]), m(b["driver_hourly"])], income=[m(c["driver_income"]), m(b["driver_income"])],
             orders=[m(c["orders"]), m(b["orders"])], active=[m(c["mean_active"]), m(b["mean_active"])],
             cs=None if cs_c is None else [m(cs_c), m(cs_b)], d_cs=None if cs_c is None else paired(cs_c, cs_b),
             d_income=paired(c["driver_income"], b["driver_income"]), d_hourly=paired(c["driver_hourly"], b["driver_hourly"]), d_orders=paired(c["orders"], b["orders"]), d_profit=paired(c["profit"], b["profit"]))
    rows.append(r)
    pr = lambda v, f_="%.0f": (f_ + "→" + f_) % tuple(v)
    md.append("| %s | %s | %s | %+.2f ±%.2f | %+.2f 到 %+.2f | (%.3f, %.2f) | %s | %s | %s | %s | %s | %s |" % (
        mk, "-" if dk is None else dk, q, r["gain"][0], r["gain"][1], r["rng"][0], r["rng"][1], r["const_ps"][0], r["const_ps"][1], pr(r["profit"]), pr(r["hourly"], "%.1f"), pr(r["income"]),
        pr(r["orders"]), "-" if r["cs"] is None else pr(r["cs"]), pr(r["active"], "%.2f")))
md += ["", "配对差（(b) − 常数，20 个测试日，95% CI）：", "", "| 市场 | Δκ | q | Δ利润 | Δ司机总收入 | Δ司机时薪 | Δ订单 | Δ乘客剩余 |", "|---|---|---|---|---|---|---|---|"]
for r in rows:
    f = lambda t, fmt="%+.0f": "-" if t is None else (fmt + " ±" + fmt.replace("+", "")) % tuple(t)
    md.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (r["market"], "-" if r["dk"] is None else r["dk"], r["q"], f(r["d_profit"]), f(r["d_income"]), f(r["d_hourly"], "%+.2f"), f(r["d_orders"]), f(r["d_cs"])))
(W / "q_table.json").write_text(json.dumps(rows, indent=1)); (W / "q_table.md").write_text("\n".join(md) + "\n"); print("\n".join(md))
