#!/usr/bin/env python
"""Round 20 section 0: per-cell registry and the reservation-income-dispersion welfare table (local, JSON files only, no simulation).
  python tools/r20_registry.py    -> artifacts/v2_runs/r20/cell_registry.csv  and  artifacts/v2_runs/r20/dispersion_welfare.md
Registry: every protocol-v2 cell (has const / b / P0) in r10/proto2 and r10/proto2_nyc.  Online vehicles = mean over the 10 / 20 CRN test days.  near interval = the near-scan shares whose paired
profit difference to the best scanned share has a 95% CI containing 0 (+ the best itself).  elasticity = arc elasticity of mean online vehicles w.r.t. the share between the two ends of the near
scan (p fixed at p*): (A_hi - A_lo)/mean(A) divided by (s_hi - s_lo)/mean(s); empty if the cell has no near scan."""
import csv, json, re
from pathlib import Path
import numpy as np
W = Path(__file__).resolve().parents[2]; V = W / "artifacts/v2_runs"; OUT = V / "r20"
BASE_KAPPA = 1.6032


def ci(d): d = np.asarray(d, float); return float(d.mean()), float(1.96 * d.std(ddof=1) / np.sqrt(len(d)))


def near_of(f):
    if not f.exists(): return None, None
    pts = json.loads(f.read_text())["points"]
    pr = [np.array(p["days"]["profit"], float) for p in pts]; best = max(range(len(pts)), key=lambda i: pr[i].mean())
    ok = [pts[i]["share"] for i in range(len(pts)) if i == best or abs((pr[best] - pr[i]).mean()) <= ci(pr[best] - pr[i])[1]]
    lo, hi = min(pts, key=lambda p: p["share"]), max(pts, key=lambda p: p["share"])
    a0, a1 = np.mean(lo["days"]["mean_active"]), np.mean(hi["days"]["mean_active"])
    el = ((a1 - a0) / ((a0 + a1) / 2)) / ((hi["share"] - lo["share"]) / ((hi["share"] + lo["share"]) / 2))
    return (min(ok), max(ok)), float(el)


def kappa_source(name, cfg, factor_text):
    kap = cfg.get("driver_kappa_mean")
    if kap is None: return "无（阈值规则，不用 κ̄）"
    if name.startswith(("sb_M2", "sb30_M2", "orig")): return "预设值（sd_v2e_w025_bdB，NYC 条目）"
    m = re.match(r"S1r(\d)t01", name)
    if m: return "沿用基准实例 θ_d=0.1 格的值"
    if re.match(r"S1t0[135]_", name): return "本格重标定（目标 B，预设 f2）"
    if re.match(r"S1(m525|c05|c025)_", name): return "本格重标定（目标 B，seed 0；见 f2b_kappa.json）"
    if re.match(r"S1(m525|c05|c025)r\d_", name): return "沿用同分布 seed 0 格的值"
    if re.search(r"_kfix", name) or re.match(r"S1r\d_M2_q[0-9.]+(_dk0\.0)?$", name): return "κ̄ 固定 1.6032（纯单因素）"
    if re.match(r"S1r\d_M2_t0[35]", name): return "沿用 S1 上按目标 B 标定的值（θ_d 0.3: 3.9148；0.5: 2.7）"
    if re.match(r"S1r\d", name): return "沿用基准 S1 的值（1.6032）" if abs(kap - BASE_KAPPA) < 1e-4 else "本格另行给定"
    if re.match(r"S1f(24|48)", name): return "沿用基准 S1 的值（车队规模不重标定）"
    if "_q" in name and "_dk" in name:
        return "本格重标定（该 q / Δκ 下目标 B，r10_q*）" + ("；起点 1.6032 已在 1% 容差内" if abs(kap - BASE_KAPPA) < 1e-4 else "")
    if re.match(r"S[023]_", name): return "预设值（R10 对该场景按目标 B 标定）"
    return "预设值（S1 按目标 B 标定 1.6032）" if abs(kap - BASE_KAPPA) < 1e-4 else "本格另行给定"


def registry():
    rows = []
    for d in (V / "r10/proto2", V / "r10/proto2_nyc", V / "r20/proto2", V / "r20/proto2_nyc"):
        for f in sorted(d.glob("*.json")):
            n = f.name[:-5]
            if any(x in n for x in ("_start_", "constgrid", "_near", "_cache", "_decomp")): continue
            c = json.loads(f.read_text())
            if "const" not in c or "b" not in c: continue
            cfg = c["config"]; act = lambda k: float(np.mean(c[k]["days"]["mean_active"]))
            p0 = "P0_price4" if c.get("P0_choice") == "price4" else "P0_const"
            nf = d / (n + "_near.json")
            iv, el = near_of(nf if nf.exists() else V / "r20/proto2" / nf.name)   # round 20 scanned older cells
            rows.append(dict(cell=n, dir=d.parent.name + "/" + d.name, kappa_mean=cfg.get("driver_kappa_mean"), kappa_source=kappa_source(n, cfg, ""), theta_d=cfg.get("beta_driver") if cfg.get("driver_kappa_mean") is not None else None,
                             q=c.get("q", cfg.get("driver_dropoff_decision_prob", 1.0)), kappa_delta=cfg.get("driver_kappa_delta"),
                             active_P0=act(p0) if p0 in c else None, active_const=act("const"), active_b=act("b"), s_star=float(np.ravel(c["const"]["share"])[0]),
                             near_lo=iv[0] if iv else None, near_hi=iv[1] if iv else None, active_share_arc_elasticity=el))
    OUT.mkdir(parents=True, exist_ok=True)
    fmt = lambda v: "" if v is None else (round(v, 4) if isinstance(v, float) else v)
    with open(OUT / "cell_registry.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows({k: fmt(v) for k, v in r.items()} for r in rows)
    print("cell_registry.csv:", len(rows), "cells")


def welfare():
    load = lambda n: json.loads((V / "r10/proto2" / (n + ".json")).read_text())
    insts = ["", "r1", "r2", "r3"]
    keys = [("profit", "平台利润"), ("driver_income", "司机总收入"), ("driver_hourly", "司机时薪"), ("consumer_surplus", "乘客剩余"), ("mean_active", "在线车数")]
    L = ["# 保留收入离散度 / 均值对 (b) 解福利的影响（相对基准，已有格，无新模拟）", "",
         "基准 = 同一实例的 `S1[_r]_M2`（保留收入集中度 1.0、均值系数 5.0）。每格为 (b) 解在 20 个 CRN 测试日（201–220）上与基准 (b) 解的配对差（均值 ± 95% CI 半宽）。"
         "集中度 0.5 / 0.25 只改离散度；均值系数 5.25 只改均值。κ̄：各分布在 seed 0 上按目标 B 重标定，实例 1–3 沿用。", ""]
    for fam, label in (("c05", "离散度 × 0.5"), ("c025", "离散度 × 0.25"), ("m525", "均值系数 5.25")):
        L += ["## " + label, "", "| 指标 | 基准种子 0 | 实例 s1 | 实例 s2 | 实例 s3 | 4 实例均值 ± 标准差 | 同号 |", "|---|---|---|---|---|---|---|"]
        shares = []
        cells = [(load("S1%s_M2" % r), load("S1%s%s_M2" % (fam, r))) for r in insts]
        for k, lab in keys:
            eff = [ci(np.array(t["b"]["days"][k], float) - np.array(b["b"]["days"][k], float)) for b, t in cells]
            means = [e[0] for e in eff]
            fm = (lambda x: "%+.2f" % x) if k in ("driver_hourly", "mean_active") else (lambda x: "%+.0f" % x)
            L.append("| %s | %s | %s ± %s | %d/4 |" % (lab, " | ".join("%s ± %s" % (fm(m), fm(h).lstrip("+")) for m, h in eff), fm(np.mean(means)), fm(np.std(means, ddof=1)).lstrip("+"), max(sum(m > 0 for m in means), sum(m < 0 for m in means))))
        L.append("| s*（常数解）基准 → 本格 | %s | | |" % " | ".join("%.3f → %.3f" % (np.ravel(b["const"]["share"])[0], np.ravel(t["const"]["share"])[0]) for b, t in cells))
        L.append("")
    (OUT / "dispersion_welfare.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    registry(); welfare()
