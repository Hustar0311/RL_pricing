#!/usr/bin/env python
"""Round 22: evaluate the original-paper setting on grid_small_dynamic/4/4 (plan: platform/plans/R22_PLAN.md).
  python tools/r22_eval.py --out ../artifacts/v2_runs/r22 [--workers 14]     -> r22_eval.json, t22_tables.md"""
import argparse, json, random, sys
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from center import Platform  # noqa
from runner import _prepare_demand_batch, _sample_poisson_counts  # noqa
from sim import Environment  # noqa

SEEDS = (106, 47, 94)
D = [tuple(range(101, 109)), tuple(range(111, 119)), tuple(range(121, 129))]
POOLED = D[0] + D[1] + D[2]
VAL, TEST = tuple(range(301, 309)), tuple(range(201, 221))
EPOCHS = tuple(range(5, 101, 5))
ARGS = SimpleNamespace(use_passenger_entry_br=False, use_bounded_rationality=False, pricing_mode=False)
T_975_19 = 2.093024
G = {}


def init():
    torch.set_num_threads(1)
    folder = ROOT / "grid_small_dynamic/4/4"
    G.update({k: np.load(folder / (k + ".npy")) for k in ("td", "tt", "vp", "dd_train", "dd_test")})


def controller_for(path):
    if path not in G:
        g = G
        c = Platform(g["td"], g["tt"], 16, actor_lr=1e-4, critic_lr=5e-3, device="cpu", writer=None, update_freq=1,
                     veh_num=len(g["vp"]), demand_mean=np.mean(g["dd_train"], axis=0), demand_std=np.std(g["dd_train"], axis=0),
                     wage_mean=np.mean(g["vp"], axis=0), wage_std=np.std(g["vp"], axis=0), searching="Gaussian",
                     policy_delay=0, position_encode=64, forget=True, T_train=1440)
        c.pricer.actor.load_state_dict(torch.load(path, weights_only=True)); c.pricer.actor.eval()
        G[path] = c
    return G[path]


def day(task):
    """task = (policy, day seed); policy = ("const", p) or ("rl", actor path)."""
    (kind, value), seed = task
    np.random.seed(seed); random.seed(seed); torch.manual_seed(seed)
    env = Environment(G["td"], G["tt"], G["vp"], 16)
    ctl = controller_for(value) if kind == "rl" else controller_for_matching()
    out = dict(profit=0.0, served=0.0, price=0.0, active=0.0)
    for rates, scored in ((G["dd_train"], False), (G["dd_test"], True)):
        for t in range(1440):
            _, schedule = ctl.batch_matching(np.sum(env.pass_count, axis=(0, 2)), env.veh_count)
            if kind == "rl":
                with torch.no_grad():
                    p = ctl.update_price(env.pass_count, env.veh_count, env.get_ongoing_veh(), env.avg_profit, env.zone_profit,
                                         env.pricing_multipliers[0:5, :], t, "test", od_permutation=True,
                                         last_pricing=env.pricing_multipliers[0, :])
            else:
                p = np.full(16, value)
            demand = _prepare_demand_batch(_sample_poisson_counts(rates[t:t + 1]), p, ARGS)[0]
            r = env.step(demand, schedule, p)
            if scored:
                out["profit"] += r[0] - r[1]; out["served"] += r[2]; out["price"] += float(np.mean(p)) / 1440; out["active"] += env.active_veh / 1440
    return {k: float(v) for k, v in out.items()}


def controller_for_matching():
    if "match" not in G:
        G["match"] = Platform(G["td"], G["tt"], 16, writer=None, veh_num=16, T_train=1440)
    return G["match"]


def run(pool, policies, days):
    flat = pool.map(day, [(p, d) for p in policies for d in days], chunksize=1)
    n = len(days)
    return [{k: np.array([x[k] for x in flat[i * n:(i + 1) * n]]) for k in flat[0]} for i in range(len(policies))]


def ci(d):
    return float(np.mean(d)), float(T_975_19 * np.std(d, ddof=1) / np.sqrt(len(d)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args(); out = Path(a.out).resolve()
    with Pool(a.workers, initializer=init) as pool:
        # R2: constant price at s = 0.75
        coarse = [1 / 3] + [round(float(x), 3) for x in np.arange(0.4, 3.0 + 1e-9, 0.1)]
        m = [r["profit"].mean() for r in run(pool, [("const", p) for p in coarse], D[0])]
        p0 = coarse[int(np.argmax(m))]
        fine = sorted({round(float(np.clip(p0 + k * 0.025, 1 / 3, 3.0)), 5) for k in range(-4, 5)})
        pr = np.array([r["profit"] for r in run(pool, [("const", p) for p in fine], POOLED)])
        cand = [int(np.argmax(pr[:, 8 * j:8 * j + 8].mean(1))) for j in range(3)]
        p_star = fine[max(cand, key=lambda i: pr[i].mean())]
        print("static coarse", p0, "candidates", [fine[i] for i in cand], "p*", p_star, flush=True)
        # R1 selection on validation days
        paths = {(s, e): str(out / "train" / ("s%d" % s) / "actors" / ("actor_%d.pt" % e)) for s in SEEDS for e in EPOCHS}
        val = run(pool, [("rl", paths[k]) for k in paths], VAL)
        val = {k: float(v["profit"].mean()) for k, v in zip(paths, val)}
        best = {s: max(EPOCHS, key=lambda e: val[(s, e)]) for s in SEEDS}
        print("selected epochs", best, flush=True)
        names = ["p1", "static"] + ["sel_%d" % s for s in SEEDS] + ["last_%d" % s for s in SEEDS]
        pols = [("const", 1.0), ("const", p_star)] + [("rl", paths[(s, best[s])]) for s in SEEDS] + [("rl", paths[(s, 100)]) for s in SEEDS]
        test = dict(zip(names, run(pool, pols, TEST)))
    for label, prefix in (("sel", "sel_"), ("last", "last_")):
        test[label] = {k: np.mean([test[prefix + str(s)][k] for s in SEEDS], axis=0) for k in test["p1"]}
    res = dict(p_star=p_star, static_coarse=dict(price=coarse, profit=[float(x) for x in m]), static_fine=dict(price=fine, pooled=[float(x) for x in pr.mean(1)]),
               static_candidates=[fine[i] for i in cand], best_epoch={str(k): v for k, v in best.items()},
               validation={"%d_%d" % k: v for k, v in val.items()}, test={n: {k: v.tolist() for k, v in t.items()} for n, t in test.items()})
    (out / "r22_eval.json").write_text(json.dumps(res, indent=1))

    def row(label, name):
        t = test[name]
        d1, h1 = ci(t["profit"] - test["p1"]["profit"]); d2, h2 = ci(t["profit"] - test["static"]["profit"])
        return "| %s | %.0f | %s | %s | %.3f | %.2f | %.0f |" % (label, t["profit"].mean(),
            "—" if name == "p1" else "%+.0f ± %.0f" % (d1, h1), "—" if name == "static" else "%+.0f ± %.0f" % (d2, h2),
            t["price"].mean(), t["active"].mean(), t["served"].mean())

    lines = ["| 项 | 利润 | 减 p = 1 | 减静态 | 均价 | 在线车数 | 服务单数 |", "|---|---|---|---|---|---|---|",
             row("R3 固定 p = 1", "p1"), row("R2 静态常数价 p* = %.3f" % p_star, "static"), row("R1 选中轮（3 种子均值）", "sel"), row("R1 第 100 轮（均值）", "last")]
    for s in SEEDS:
        lines += [row("种子 %d，第 %d 轮" % (s, best[s]), "sel_%d" % s), row("种子 %d，第 100 轮" % s, "last_%d" % s)]
    (out / "t22_tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
