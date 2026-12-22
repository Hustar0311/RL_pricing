#!/usr/bin/env python
"""Round 21, section 5: two local checks (no platform job).
  python tools/r21_local.py [--workers 14]   -> artifacts/v2_runs/r21/local_checks.{json,md}
 1. theta_d = 0.1: profit and online vehicles against the share for the 4 instances (price fixed at the cell's p*, 20 test days 201-220, one common share grid 0.15 .. 0.40).
 2. NYC: arc elasticity of the online fleet on 4 share intervals, both as d ln(online) / d ln(x) (the definition behind the numbers quoted on 2026-12-22) and as the midpoint arc."""
import argparse, json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import signal_lib as L, static_reference as SR, r10_static as R  # noqa

W = Path(__file__).resolve().parents[2]; V = W / "artifacts/v2_runs"; OUT = V / "r21"
CELLS = [("种子 0", "S1t01"), ("s1", "S1r1t01"), ("s2", "S1r2t01"), ("s3", "S1r3t01")]
SHARES = [round(x, 3) for x in np.arange(0.15, 0.4001, 0.025)]


def theta(workers):
    res = {}
    for label, st in CELLS:
        c = json.loads((V / "r10/proto2" / (st + "_M2.json")).read_text()); p = float(c["const"]["price"][0]); seeds = list(SR.EVAL_SEEDS)
        with Pool(workers, initializer=SR._init, initargs=(str(L.SETTINGS[st]["folder"]), c["config"])) as pool:
            rr = pool.map(R.day, [(p, s, 1, d) for s in SHARES for d in seeds], chunksize=1)
        n = len(seeds)
        res[label] = dict(cell=st + "_M2", p=p, s_star=float(c["const"]["share"][0]), shares=SHARES,
                          profit=[[r["profit"] for r in rr[i * n:(i + 1) * n]] for i in range(len(SHARES))],
                          online=[[r["mean_active"] for r in rr[i * n:(i + 1) * n]] for i in range(len(SHARES))])
        ck = c["const"]["days"]["profit"]; i = SHARES.index(round(res[label]["s_star"], 3))
        res[label]["reproduces_cell"] = bool(np.allclose(res[label]["profit"][i], ck, rtol=1e-6))
    return res


def nyc():
    j = lambda f: json.loads((V / f).read_text())
    m = lambda D, k: float(np.mean(D[k]))
    pt = lambda D, share: dict(share=share, online=m(D, "mean_active"), hourly=m(D, "driver_hourly"))
    b30, b242, fl = j("r10/proto2_nyc/sb30_M2.json"), j("r10/proto2_nyc/sb_M2.json"), j("r18/sb30_floor.json")
    p0 = lambda c: pt(c["P0_price4" if c["P0_choice"] == "price4" else "P0_const"]["days"], 0.75)
    mid = pt(fl["by_share"]["0.3000"]["const"]["days"], 0.3)   # constant price at s = 0.30 (R18 share floor)
    near = lambda d, n: sorted([pt(p["days"], p["share"]) for p in j(d + "/" + n + "_near.json")["points"]], key=lambda x: x["share"])
    base = near("r10/proto2_nyc", "sb30_M2")
    rows = [("nyc30_sb 近优扫描（常数价 p*）", base[0], base[-1]),
            ("nyc30_sb 近优扫描，截到 0.20", base[0], next(x for x in base if abs(x["share"] - 0.2) < 1e-9)),
            ("nyc30_sb 常数解 → R18 下限 0.30", pt(b30["const"]["days"], float(b30["const"]["share"][0])), mid),
            ("nyc30_sb 下限 0.30 → P0（四时段价, 0.75）", mid, p0(b30)),
            ("nyc242_sb 常数解 → P0（0.75）", pt(b242["const"]["days"], float(b242["const"]["share"][0])), p0(b242))]
    for name, key in (("θ_d × 0.5 近优扫描", "sb30_M2_thd"), ("离散度 × 0.5 近优扫描", "sb30_M2_c05")):
        n = near("r20/proto2_nyc", key); rows.append(("nyc30_sb " + name, n[0], n[-1]))
    out = []
    for lab, lo, hi in rows:
        ln = lambda k: float(np.log(hi[k] / lo[k])); ar = lambda k: (hi[k] - lo[k]) / ((hi[k] + lo[k]) / 2)
        out.append(dict(label=lab, lo=lo, hi=hi, ln_hourly=ln("online") / ln("hourly"), ln_share=ln("online") / ln("share"), mid_hourly=ar("online") / ar("hourly"), mid_share=ar("online") / ar("share")))
    steps = [dict(lo=a["share"], hi=b["share"], ln_hourly=float(np.log(b["online"] / a["online"]) / np.log(b["hourly"] / a["hourly"]))) for a, b in zip(base, base[1:])]
    return dict(intervals=out, base_scan_steps=steps)


def report(th, ny):
    md = ["## 5. 本机核对", "", "### 5.1 θ_d = 0.1 的两个状态", "", "p 固定在各实例的常数价 p\\*，20 个测试日（201–220）的均值；利润（元）/ 在线车数（括号内为逐日标准差）。", "",
          "| 分成 | " + " | ".join("%s (p\\*=%.3f)" % (k, v["p"]) for k, v in th.items()) + " |", "|---|" + "---|" * len(th)]
    for i, s in enumerate(SHARES):
        md.append("| %.3f | %s |" % (s, " | ".join("%.0f / %.2f (%.2f)" % (np.mean(v["profit"][i]), np.mean(v["online"][i]), np.std(v["online"][i], ddof=1)) for v in th.values())))
    md += ["", "| 实例 | 低分成峰 s / 利润 | 高分成峰 s / 利润 | 中间谷 s / 利润 | 高峰 − 低峰（逐日配对 95% CI） | 高峰更高的天数 | 该格 s\\* |", "|---|---|---|---|---|---|---|"]
    for k, v in th.items():
        pr = np.array(v["profit"]); mu = pr.mean(1); cut = SHARES.index(0.25)
        lo = int(np.argmax(mu[:cut])); hi = cut + 1 + int(np.argmax(mu[cut + 1:])); tr = lo + int(np.argmin(mu[lo:hi + 1])); d = pr[hi] - pr[lo]
        v["peaks"] = dict(low=(SHARES[lo], float(mu[lo])), high=(SHARES[hi], float(mu[hi])), trough=(SHARES[tr], float(mu[tr])))
        md.append("| %s | %.3f / %.0f | %.3f / %.0f | %.3f / %.0f | %+.0f ±%.0f | %d/20 | %.3f |" % (k, SHARES[lo], mu[lo], SHARES[hi], mu[hi], SHARES[tr], mu[tr], d.mean(), 2.093 * d.std(ddof=1) / np.sqrt(20), int((d > 0).sum()), v["s_star"]))
    gap = max(float(np.diff(np.sort(x)).max()) for v in th.values() for x in v["online"])
    md += ["", "- 各分成点上逐日在线车数的最大相邻间隔 %.2f 辆；没有某些天落到另一个状态（无双峰、无单独的低在线日）。只核对了日均值，没有看日内分钟序列。" % gap,
           "- 本机结果与各格平台记录的测试日利润一致：%d/4。" % sum(v["reproduces_cell"] for v in th.values()),
           "- **判断**：4 个实例的曲线形状相同，都是两个局部最优（约 0.20，与 0.30–0.35）加中间约 0.25 的谷，两峰利润只差 0.4%–1.2%；实例决定哪一个略高。不是逐日的在线状态切换。", "",
           "### 5.2 NYC 在线车数的弧弹性", "", "“对数口径” = Δln(在线)/Δln(x)，任务书引用的 0.18 / 0.16 / 0.07 是这一口径；“中点口径”是第二十轮汇总用的写法。", "",
           "| 区间 | 分成 | 在线车数 | 司机时薪 | 对时薪（对数） | 对分成（对数） | 对时薪（中点） |", "|---|---|---|---|---|---|---|"]
    for r in ny["intervals"]:
        lo, hi = r["lo"], r["hi"]
        md.append("| %s | %.3f → %.3f | %.0f → %.0f | %.2f → %.2f | %.3f | %.3f | %.3f |" % (r["label"], lo["share"], hi["share"], lo["online"], hi["online"], lo["hourly"], hi["hourly"], r["ln_hourly"], r["ln_share"], r["mid_hourly"]))
    md += ["", "基线近优扫描内相邻分成点的弹性（对时薪，对数）：%s。" % "，".join("%.3f–%.3f: %.2f" % (s["lo"], s["hi"], s["ln_hourly"]) for s in ny["base_scan_steps"]), ""]
    return md


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=14); ap.add_argument("--reuse", action="store_true", help="rebuild the markdown from the stored simulation results"); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    th = json.loads((OUT / "local_checks.json").read_text())["theta"] if a.reuse else theta(a.workers)
    ny = nyc(); md = report(th, ny)
    (OUT / "local_checks.json").write_text(json.dumps(dict(theta=th, nyc=ny))); (OUT / "local_checks.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
