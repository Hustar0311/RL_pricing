#!/usr/bin/env python
"""Round 15 task C3 (optional, local): frozen-policy shocks on instance s1 (S1r1 x M2): the 9 t14 policies (P0, P1S3, P1.5S x seeds 1-3, retrieved in artifacts/platform_retrieved/t14b) and
the instance's static constant / (b) solutions, scored on the 20 CRN test days under demand +30% in minutes 240-480 and 20% of the fleet forced offline from minute 240 (as T7, tools/r11_t7.py).
  python tools/r15_shock.py [--workers 12] [--budget_min 30]     (stops starting new work after the budget; reports what is missing)
Writes artifacts/v2_runs/r11/r15_shock.{json,md}."""
import argparse, json, os, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]; W = ROOT.parent; OUT = W / "artifacts/v2_runs/r11"; RET = W / "artifacts/platform_retrieved/t14b/RL_pricing_modified"
SH = {"demand130": ["--eval_demand_shock", "1.3"], "drivers80": ["--eval_driver_shock", "0.2"]}
POL = ["P0", "P1S3", "P1.5S"]; T0 = time.time(); BUDGET = 30 * 60


def paths():
    os.environ.update(T2_R10="1", T2_PFX="t14", T2_R10_START="r10/proto2", T2_VAL_DAYS="8")
    import t2_run as R
    from types import SimpleNamespace
    out = {}
    for pol in POL:
        for sd in (1, 2, 3):
            name, args = R.build(SimpleNamespace(setting="S1r1", policy=pol, start="warm", seed=sd, epochs=100, passenger_model="M2", w=0.25, t3=True, market="M2"))
            o = subprocess.run([sys.executable, str(ROOT / "main.py")] + args + ["--dry_run"], cwd=str(ROOT), capture_output=True, text=True).stdout
            p = json.loads(o[o.index("{"):])["paths"]; out[(pol, sd)] = (p["models"], p["results"], p["results"].replace("/results/", "/tests/", 1))
    return out


def copy(P):
    for (pol, sd), (models, results, tests) in P.items():
        for rel in (models + "/policy_best.pt", results + "/validation_log.json"):
            dst = ROOT / rel; dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists() and (RET / rel).exists(): shutil.copy(RET / rel, dst)
        for f in (RET / tests).glob("crn_test_epoch*.json"):
            dst = ROOT / tests / f.name; dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists(): shutil.copy(f, dst)


def one(job):
    pol, sd, sc = job
    if time.time() - T0 > BUDGET: return job, 99, "budget"
    env = dict(os.environ, T2_R10="1", T2_PFX="t14", T2_R10_START="r10/proto2", T2_OMP="1", OMP_NUM_THREADS="1", TMPDIR=str(W / "tmp"))
    rc = subprocess.run([sys.executable, str(ROOT / "tools/t2_crn.py"), "--setting", "S1r1", "--policy", pol, "--start", "warm", "--seed", str(sd), "--t3", "--market", "M2", "--w", "0.25",
                         "--extra", " ".join(["--eval_tag", sc] + SH[sc])], cwd=str(ROOT), env=env, capture_output=True, text=True)
    return job, rc.returncode, rc.stderr[-200:]


def day(a):
    import static_reference as SR, evaluation as ev
    price, share, periods, seed, scen = a
    scenario, cfg = SR._STATE["scenario"], SR._STATE["config"]; n = scenario[0].shape[0]; kw = {}
    if scen == "demand130": kw["demand_scale"] = lambda t: 1.3 if 240 <= t < 480 else 1.0
    if scen == "drivers80": kw["driver_shock"] = (240, 0.2)
    rec, nveh, _ = ev.run_policy(scenario, ev.StaticPolicy(n, price, share, periods), seed, cfg, minutes=SR.MINUTES, **kw)
    s = ev.summarize(rec, nveh)
    return {k: float(s[k]) for k in ("profit", "driver_hourly", "mean_active", "orders")}


def static(workers):
    import signal_lib as L, r10_static as R10, static_reference as SR
    base = json.loads((W / "artifacts/v2_runs/r10/proto2/S1r1_M2.json").read_text()); kw = R10.kw_of("S1r1", "M2"); folder = str(L.SETTINGS["S1r1"]["folder"]); res = {}
    with Pool(workers, initializer=SR._init, initargs=(folder, kw)) as pool:
        for sc in ("base", "demand130", "drivers80"):
            for name in ("const", "b"):
                pr, sh = np.atleast_1d(base[name]["price"]).astype(float), np.atleast_1d(base[name]["share"]).astype(float); per = len(pr)
                ds = pool.map(day, [(pr if per > 1 else float(pr[0]), sh if per > 1 else float(sh[0]), per, s, sc) for s in range(201, 221)])
                res.setdefault(sc, {})[name] = {k: [d[k] for d in ds] for k in ds[0]}
    return res


def main():
    global BUDGET
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=12); ap.add_argument("--budget_min", type=float, default=30); a = ap.parse_args(); BUDGET = a.budget_min * 60
    P = paths(); copy(P); st = static(a.workers)
    jobs = [(pol, sd, sc) for sc in SH for pol in POL for sd in (1, 2, 3)]
    with ThreadPoolExecutor(a.workers) as ex: r = list(ex.map(one, jobs))
    bad = [x for x in r if x[1]]; print("scoring runs", len(r), "failed/skipped", len(bad), bad[:3], flush=True)
    rl = {}
    for (pol, sd), (models, results, tests) in P.items():
        best = int(json.loads((ROOT / results / "validation_log.json").read_text())["best_epoch"])
        for sc in ("base",) + tuple(SH):
            f = ROOT / tests / ("crn_test_epoch%d%s.json" % (best, "" if sc == "base" else "_" + sc))
            if f.exists(): rl[(pol, sd, sc)] = json.loads(f.read_text())
    md = ["## C3：实例 s1 上冻结策略的冲击（需求 +30%（240–480 分钟）/ 司机 −20%（240 分钟起）；20 个 CRN 测试日；变化 = 冲击 − 基线，配对 95% CI）", "", "| 对象 | 冲击 | 基线利润 | 利润变化 | 基线司机时薪 | 时薪变化 |", "|---|---|---|---|---|---|"]
    js = {}
    for sc in SH:
        for nm, lab in (("const", "静态常数"), ("b", "静态 (b)")):
            b, x = np.array(st["base"][nm]["profit"]), np.array(st[sc][nm]["profit"]); d = x - b; hb, hx = np.array(st["base"][nm]["driver_hourly"]), np.array(st[sc][nm]["driver_hourly"]); dh = hx - hb
            md.append("| %s | %s | %.0f | %+.0f ±%.0f | %.1f | %+.1f ±%.1f |" % (lab, sc, b.mean(), d.mean(), 1.96 * d.std(ddof=1) / np.sqrt(len(d)), hb.mean(), dh.mean(), 1.96 * dh.std(ddof=1) / np.sqrt(len(dh)))); js[(lab, sc)] = (float(b.mean()), float(d.mean()))
        for pol in POL:
            ds, dhs, bs, hs = [], [], [], []
            for sd in (1, 2, 3):
                if (pol, sd, sc) in rl and (pol, sd, "base") in rl:
                    ds.append(np.array(rl[(pol, sd, sc)]["profits"], float) - np.array(rl[(pol, sd, "base")]["profits"], float)); bs.append(np.mean(rl[(pol, sd, "base")]["profits"]))
                    dhs.append(np.array(rl[(pol, sd, sc)]["driver_hourly"], float) - np.array(rl[(pol, sd, "base")]["driver_hourly"], float)); hs.append(np.mean(rl[(pol, sd, "base")]["driver_hourly"]))
            if not ds: md.append("| RL %s | %s | 未完成 | | | |" % (pol, sc)); continue
            d, dh = np.mean(ds, axis=0), np.mean(dhs, axis=0)
            md.append("| RL %s（%d 个种子均值） | %s | %.0f | %+.0f ±%.0f | %.1f | %+.1f ±%.1f |" % (pol, len(ds), sc, np.mean(bs), d.mean(), 1.96 * d.std(ddof=1) / np.sqrt(len(d)), np.mean(hs), dh.mean(), 1.96 * dh.std(ddof=1) / np.sqrt(len(dh))))
    md += ["", "运行 %.0f 分钟；未完成的评估：%d。" % ((time.time() - T0) / 60, len(bad))]
    (OUT / "r15_shock.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main()
