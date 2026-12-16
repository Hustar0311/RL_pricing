#!/usr/bin/env python
"""Round 11 T7: frozen-policy shocks and two information-disclosure counterfactuals on S1 x M2 (no training).
  python tools/r11_t7.py --stage copy|rl|static|summary|all [--workers 12]
Scenarios (scoring environment only; the policies / static solutions stay frozen):
  base       the training environment
  discA      content: driver income signal = ONLINE drivers' actual hourly pay (driver_earnings_signal=online, driver_signal_scale = c of round 3: S1 0.3068), instead of 'available' (fare per available vehicle)
  discB      timeliness: drivers see the current income at once (income_window = 1 minute) instead of the 30-minute average
  discAB     both
  demand130  demand x 1.3 in minutes 240-480 of the day          drivers80  20 % of the fleet forced offline from minute 240
Objects: static constant (p*, s*) and (b) of proto-v2 cell S1_M2 (re-scored), and the 25 retrieved S1 x M2 policies (P0, P1S3, P1.5S, P2S, P2KS x 5 seeds), 20 CRN test days (201-220).
The re-SOLVED static constant and (b) under discA / discB / discAB are separate cells (tools/r10_proto.py --setting S1 --market M2 --tag _discA --override ...), see platform plan.
Writes artifacts/v2_runs/r11/t7_{rl,static}.json and t7_summary.md."""
import argparse, json, os, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]; W = ROOT.parent
OUT = W / "artifacts/v2_runs/r11"; RET = W / "artifacts/platform_retrieved/t11/RL_pricing_modified"
C_S1 = 0.30679240346603515
OV = lambda **k: [x for kk, v in k.items() for x in ("--eval_override", "%s=%s" % (kk, v))]
SCEN = {"base": [], "discA": OV(driver_earnings_signal="online", driver_signal_scale=C_S1), "discB": OV(income_window=1),
        "discAB": OV(driver_earnings_signal="online", driver_signal_scale=C_S1, income_window=1),
        "demand130": ["--eval_demand_shock", "1.3"], "drivers80": ["--eval_driver_shock", "0.2"]}
CLS = ["P0", "P1S3", "P1.5S", "P2S", "P2KS"]


def paths():
    out = {}
    for name, models, results, tests in json.loads((OUT / "t11_paths.json").read_text()):
        if name.startswith("t11_S1_M2_"): out[name] = (models, results, tests)
    return out


def stage_copy():
    n = 0
    for name, (models, results, tests) in paths().items():
        for rel in (models + "/policy_best.pt", results + "/validation_log.json"):
            dst = ROOT / rel; dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists(): shutil.copy(RET / rel, dst); n += 1
        for f in (RET / tests).glob("crn_test_epoch*.json"):
            dst = ROOT / tests / f.name; dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists(): shutil.copy(f, dst)
    print("copied", n, "files")


def one_rl(job):
    pol, seed, scen = job
    env = dict(os.environ, T2_R10="1", T2_PFX="t11", T2_R10_START="r10/proto2", T2_OMP="1", OMP_NUM_THREADS="1", TMPDIR=str(W / "tmp"))
    extra = ["--eval_tag", scen] + SCEN[scen]
    rc = subprocess.run([sys.executable, str(ROOT / "tools/t2_crn.py"), "--setting", "S1", "--policy", pol, "--start", "warm", "--seed", str(seed), "--t3", "--market", "M2", "--w", "0.25", "--extra", " ".join(extra)],
                        cwd=str(ROOT), env=env, capture_output=True, text=True)
    return pol, seed, scen, rc.returncode, rc.stderr[-300:]


def stage_rl(workers):
    jobs = [(p, s, sc) for sc in SCEN if sc != "base" for p in CLS for s in range(1, 6)]
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(one_rl, jobs))
    bad = [r for r in res if r[3]]
    print("rl scoring runs:", len(res), "failed:", len(bad)); [print(b) for b in bad[:5]]


def load_rl():
    P = paths(); out = {}
    for pol in CLS:
        for s in range(1, 6):
            models, results, tests = P["t11_S1_M2_%s_seed%d" % (pol, s)]
            best = int(json.loads((ROOT / results / "validation_log.json").read_text())["best_epoch"])
            for sc in SCEN:
                f = ROOT / tests / ("crn_test_epoch%d%s.json" % (best, "" if sc == "base" else "_" + sc))
                if f.exists(): out[(pol, s, sc)] = json.loads(f.read_text())
    return out


def _init(folder, kw):
    import static_reference as SR
    SR._init(folder, kw)


def day(a):
    import static_reference as SR, evaluation as ev
    price, share, periods, seed, scen = a
    scenario, cfg = SR._STATE["scenario"], SR._STATE["config"]
    n = scenario[0].shape[0]; kw = {}
    if scen == "demand130": kw["demand_scale"] = lambda t: 1.3 if 240 <= t < 480 else 1.0
    if scen == "drivers80": kw["driver_shock"] = (240, 0.2)
    rec, nveh, _ = ev.run_policy(scenario, ev.StaticPolicy(n, price, share, periods), seed, cfg, minutes=SR.MINUTES, **kw)
    s = ev.summarize(rec, nveh)
    return {k: float(s[k]) for k in ("profit", "orders", "driver_hourly", "mean_active", "driver_income", "mean_price", "mean_share")}


def stage_static(workers):
    import signal_lib as L, r10_static as R10
    base = json.loads((W / "artifacts/v2_runs/r10/proto2/S1_M2.json").read_text())
    kw0 = R10.kw_of("S1", "M2"); folder = str(L.SETTINGS["S1"]["folder"]); res = {}
    for sc in SCEN:
        kw = dict(kw0)
        if sc in ("discA", "discAB"): kw.update(driver_earnings_signal="online", driver_signal_scale=C_S1)
        if sc in ("discB", "discAB"): kw["income_window"] = 1
        with Pool(workers, initializer=_init, initargs=(folder, kw)) as pool:
            for name in ("const", "b"):
                pr, sh = np.atleast_1d(base[name]["price"]).astype(float), np.atleast_1d(base[name]["share"]).astype(float); per = len(pr)
                days = pool.map(day, [(pr if per > 1 else float(pr[0]), sh if per > 1 else float(sh[0]), per, s, sc) for s in range(201, 221)])
                res.setdefault(sc, {})[name] = {k: [d[k] for d in days] for k in days[0]}
        print("static", sc, "done", flush=True)
    (OUT / "t7_static.json").write_text(json.dumps(res))


def stage_summary():
    rng = np.random.default_rng(20261216)
    st = json.loads((OUT / "t7_static.json").read_text()); rl = load_rl()
    KS = [("profit", "利润"), ("driver_hourly", "司机时薪"), ("mean_active", "在线车数"), ("orders", "订单")]
    md = ["## T7：S1×M2 冻结策略与静态解在冲击和信息披露下的变化（20 个 CRN 测试日；变化 = 情景 − 基线，括号为 95% CI）", "",
          "- discA：司机收益信号由 available（每辆可接单车的车费）换成 online（在线司机真实时薪，尺度 c = 0.3068）；discB：司机立即看到当前收益（income_window = 1 分钟，原来 30 分钟平均）；discAB 两者同时。",
          "- 冻结：策略和静态解都不重新训练或求解。表里 RL 类是 5 个种子的均值，CI 为种子内日差的分层自助法。", ""]
    js = {}
    objs = [("静态常数", lambda sc, k: np.array([st[sc]["const"][k]])), ("静态 (b)", lambda sc, k: np.array([st[sc]["b"][k]]))]
    for sc in [x for x in SCEN if x != "base"]:
        md += ["### %s" % sc, "", "| 对象 | " + " | ".join("%s（基线 → 变化）" % n for _, n in KS) + " |", "|---|" + "---|" * len(KS)]
        js[sc] = {}
        for label, nm in (("静态常数", "const"), ("静态 (b)", "b")):
            cells = []
            for k, _ in KS:
                b, x = np.array(st["base"][nm][k]), np.array(st[sc][nm][k]); d = x - b
                h = 1.96 * d.std(ddof=1) / np.sqrt(len(d)); cells.append("%.1f → %+.1f ±%.1f" % (b.mean(), d.mean(), h)); js[sc].setdefault(label, {})[k] = (float(b.mean()), float(d.mean()), float(h))
            md.append("| %s | %s |" % (label, " | ".join(cells)))
        for pol in CLS:
            cells = []
            for k, _ in KS:
                diffs, bases = [], []
                for s in range(1, 6):
                    if (pol, s, sc) not in rl or (pol, s, "base") not in rl: continue
                    kk = "profits" if k == "profit" else k
                    b = np.array(rl[(pol, s, "base")][kk], float); x = np.array(rl[(pol, s, sc)][kk], float); diffs.append(x - b); bases.append(b.mean())
                if not diffs: cells.append("-"); continue
                B = 2000; bt = np.array([np.mean([diffs[i][rng.integers(0, len(diffs[i]), len(diffs[i]))].mean() for i in rng.integers(0, len(diffs), len(diffs))]) for _ in range(B)])
                lo, hi = np.percentile(bt, [2.5, 97.5]); m = float(np.mean([d.mean() for d in diffs]))
                cells.append("%.1f → %+.1f (%+.1f, %+.1f)" % (np.mean(bases), m, lo, hi)); js[sc].setdefault("RL " + pol, {})[k] = (float(np.mean(bases)), m, float(lo), float(hi))
            md.append("| RL %s | %s |" % (pol, " | ".join(cells)))
        md.append("")
    (OUT / "t7_summary.md").write_text("\n".join(md) + "\n"); (OUT / "t7_summary.json").write_text(json.dumps(js, indent=1)); print("\n".join(md))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", default="all"); ap.add_argument("--workers", type=int, default=12); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage in ("copy", "all"): stage_copy()
    if a.stage in ("rl", "all"): stage_rl(a.workers)
    if a.stage in ("static", "all"): stage_static(a.workers)
    if a.stage in ("summary", "all"): stage_summary()


if __name__ == "__main__":
    main()
