#!/usr/bin/env python
"""Round 35: round 34 B under single-order random demand on the other markets, reaction times and grid sizes, and a check of
the frozen round-25 TD3 policies against static plans searched under the same demand.  Method and seeds:
artifacts/v2_runs/r35/R35_PLAN.md.  Search and evaluation functions are those of round 34.  Every part is resumable.

  --part cond --name g16|g64|g144|m1|m2|m3|w10|w60|g144_1     A: all-day plan, four-period plans, evaluation
  --part td3static                                            B: static plans in the round-25 configuration and their days
  --part td3eval --group g99|g999 --seed 1..5                 B: the frozen policy of one training run on the same days"""
import argparse
import glob
import json
import os
import runpy
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r29  # noqa: E402
import r33  # noqa: E402
import r34  # noqa: E402

ev = r29.ev
ROOT = r29.ROOT
RUNS = ROOT.parent / "artifacts" / "v2_runs"
SCENARIOS = ROOT.parent / "scenarios"
BEHAVIOURS = r34.BEHAVIOURS
COND_SEEDS = tuple(range(5201, 5217))
COND_EVAL = tuple(range(9001, 9101))
TD3_SEEDS = tuple(range(5301, 5317))
TD3_EVAL = tuple(range(9101, 9201))
# name: (market folder, driver window = short horizon, sides, search seeds, folder of the earlier plans)
CONDS = dict(g16=("r32_g16", 30, 2, 16, "r32/g16"), g64=("r32_g64", 30, 2, 8, "r32/g64"),
             g144=("r32_g144", 30, 2, 8, "r32/g144"), m1=("r30_m1", 30, 2, 16, "r30/m1"), m2=("r30_m2", 30, 2, 16, "r30/m2"),
             m3=("r30_m3", 30, 2, 16, "r30/m3"), w10=(None, 10, 2, 16, "r30/w10"), w60=(None, 60, 2, 16, "r30/w60"),
             g144_1=("r32_g144", 30, 1, 8, "r32/g144"))


# ---------------------------------------------------------------- A
def starts_of(b, sides, old):
    """All-day search starts: the earlier plan of the scenario and the round-34 single-order plan of the benchmark market."""
    earlier = json.loads((RUNS / old / "constant" / "{}_{}_0.json".format(b, sides)).read_text())
    base = r34.constant_of(RUNS / "r34", "single", b, sides)
    return [("old", earlier["price"], None if sides == 1 else earlier["share"]),
            ("base", base[0][0], None if sides == 1 else base[1][0])]


def evaluate(pool, path, jobs, batch, deadline):
    data = json.loads(path.read_text()) if path.exists() else {}
    todo = [j for j in jobs if str(j["seed"]) not in data.get(j["name"], {})]
    done = 0
    for i in range(0, len(todo), batch):
        if time.time() > deadline:
            break
        part = todo[i:i + batch]
        for job, result in zip(part, pool.map(r34.day_job, part, chunksize=1)):
            data.setdefault(job["name"], {})[str(job["seed"])] = result
        path.write_text(json.dumps(data))
        done += len(part)
        print(path.name, "done", done, "of", len(todo), flush=True)
    return len(todo) - done


def cond(a, folder):
    market, window, sides, n, old = CONDS[a.name]
    out = folder / a.name
    for sub in ("constant", "search", "scratch"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    r29.load_market(out / "scratch" / "market", str(SCENARIOS / market) if market else None)
    if window != 30:
        r29.OVERRIDE.update(chen_ratio_window=window, driver_decision_period=window)
    r34.SEARCH_SEEDS = COND_SEEDS[:n]                      # read by the round-34 search functions and by the pool workers
    deadline = time.time() + a.budget
    with Pool(a.workers) as pool:
        tasks = [(b,) + s for b in BEHAVIOURS for s in starts_of(b, sides, old)]
        with ThreadPoolExecutor(len(tasks)) as threads:
            list(threads.map(lambda t: r34.constant_search(pool, out, "single", t[0], sides, *t[1:]), tasks))
        searches = [(b, H) for H in (240, window) for b in BEHAVIOURS]
        with ThreadPoolExecutor(a.threads) as threads:
            done = list(threads.map(lambda s: r34.period_search(pool, out, "single", s[0], sides, s[1], "constant", deadline),
                                    searches))
        if not all(done):
            print("remaining", done.count(False), flush=True)
            return
        jobs = []
        for b in BEHAVIOURS:
            warm = r34.constant_of(out, "single", b, sides)
            specs = dict(constant=warm)
            for label, H in (("short", window), ("forward", 240)):
                path = out / "search" / "single_{}_{}_{}_constant.json".format(b, sides, H)
                specs[label] = json.loads(path.read_text())["final"]
            jobs += [dict(name="{}|{}".format(b, label), seed=s, kind="single", b=b, sides=sides, spec=dict(theta=theta),
                          warm=warm) for label, theta in specs.items() for s in COND_EVAL]
        print("remaining", evaluate(pool, out / "eval.json", jobs, a.batch, deadline), flush=True)


# ---------------------------------------------------------------- B: static plans in the round-25 configuration
def td3_config():
    """The market and environment arguments of the round-25 runs, without the Chen preset."""
    r29.changes = lambda behaviour, inertia, **extra: {}


def old_plans():
    r10 = RUNS / "r10" / "proto2"
    p1 = json.loads((r10 / "S1_M2_start_P1.json").read_text())
    b = json.loads((r10 / "S1_M2_start_b.json").read_text())
    return dict(old_constant=[[p1["p_star"]] * 4, [p1["s_star"]] * 4], old_four=[b["p_star"], b["s_star"]])


def td3static(a, folder):
    out = folder / "td3"
    for sub in ("constant", "search", "scratch"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    r29.load_market(out / "scratch" / "market")
    td3_config()
    r34.SEARCH_SEEDS = TD3_SEEDS
    deadline = time.time() + a.budget
    with Pool(a.workers) as pool:
        old = old_plans()["old_constant"]
        tasks = [(kind, start, p, s) for kind in r34.KINDS
                 for start, p, s in (("old", old[0][0], old[1][0]), ("base", 1.3, 0.31875))]
        with ThreadPoolExecutor(4) as threads:
            list(threads.map(lambda t: r34.constant_search(pool, out, t[0], "td3", 2, *t[1:]), tasks))
        searches = [(kind, start) for start in ("constant", "low") for kind in r34.KINDS]
        with ThreadPoolExecutor(a.threads) as threads:
            done = list(threads.map(lambda s: r34.period_search(pool, out, s[0], "td3", 2, 240, s[1], deadline), searches))
        if not all(done):
            print("remaining", done.count(False), flush=True)
            return
        jobs = []
        for kind in r34.KINDS:
            warm = r34.constant_of(out, kind, "td3", 2)
            specs = dict(old_plans(), constant=warm, four=r34.period_plan(out, kind, "td3", 2, 240)[0])
            jobs += [dict(name="{}|{}".format(kind, label), seed=s, kind=kind, b="td3", sides=2, spec=dict(theta=theta),
                          warm=warm) for label, theta in specs.items() for s in TD3_EVAL]
        print("remaining", evaluate(pool, out / "static.json", jobs, a.batch, deadline), flush=True)


# ---------------------------------------------------------------- B: the frozen policies
def probe(a, folder, env, controller, train_rates, test_rates, args):
    import torch
    from joint_checkpoint import load_checkpoint
    load_checkpoint(controller, env, args, a.epoch, training=False)
    controller.pricer.eval()
    zones = env.num_zone
    path = folder / "td3" / "policy_{}_{}.json".format(a.group, a.seed)
    data = json.loads(path.read_text()) if path.exists() else dict(epoch=a.best, days={})

    def day(seed, rates, warm_rates, warm_policy):
        np.random.seed(seed)
        cfg = SimpleNamespace(**vars(args))
        cfg.br_random_seed = seed
        world = ev.make_env(env.travel_distance, env.travel_time, env.veh_profiles, cfg)
        controller.held_share = None
        policy = ev.FrozenRLPolicy(controller, args.frequency, args.od_permutation)
        with torch.no_grad():
            records = ev.simulate(world, policy, rates, seed, ev.make_matcher(env.travel_time), warmup_rates=warm_rates,
                                  warmup_policy=warm_policy or ev.FrozenRLPolicy(controller, args.frequency, args.od_permutation))
        m = ev.summarize(records, len(env.veh_profiles))
        return dict(profit=m["profit"], price=m["mean_price"], share=m["mean_share"])

    if "load_check" not in data:       # the recorded test day 201 of this checkpoint, with its own warm-up, must come out again
        here = day(ev.TEST_SEEDS[0], np.asarray(test_rates[:1440]), np.asarray(train_rates[-1440:]), None)["profit"]
        data["load_check"] = dict(here=here, recorded=a.expect, rel_diff=abs(here / a.expect - 1.0))
        path.write_text(json.dumps(data))
        print("load check", data["load_check"], flush=True)
    assert data["load_check"]["rel_diff"] < 1e-6, data["load_check"]
    r34.r29.MARKET = dict(test_rates=test_rates, train_rates=train_rates)      # demand() reads only the rates
    deadline, left = time.time() + a.budget, 0
    for kind in r34.KINDS:
        warm = r34.constant_of(folder / "td3", kind, "td3", 2)
        first = ev.StaticPolicy(zones, warm[0], warm[1])
        done = data["days"].setdefault(kind, {})
        for seed in TD3_EVAL:
            if str(seed) in done:
                continue
            if time.time() > deadline:
                left += 1
                continue
            warm_rates, measured = r34.demand(kind, seed)
            done[str(seed)] = day(seed, measured[:1440], warm_rates, first)
            if len(done) % 10 == 0:
                path.write_text(json.dumps(data))
    path.write_text(json.dumps(data))
    print("remaining", left, flush=True)


def td3eval(a, folder):
    import torch
    extra = "--train_rng isolated --critic_target_tau 0.005 --log_update_stats --validate_at_start --keep_best_nonzero"
    os.environ.update(T2_R10="1", T2_R10_START="r10/proto2", T2_PFX="t25" + a.group, T2_VAL_DAYS="8",
                      T2_EXTRA=extra + (" --gamma 0.999" if a.group == "g999" else ""))
    import t2_run
    _, argv = t2_run.build(SimpleNamespace(setting="S1", policy="P1.5SC", start="warm", seed=a.seed, epochs=100,
                                           passenger_model="M2", w=0.25, t3=True, market="M2"))
    argv = ["test" if x == "train" else x for x in argv] + ["--crn_test", "--eval_checkpoint", "best"]
    tag = argv[argv.index("-n") + 1]
    runs = RUNS / "r25" / "retrieved" / "RL_pricing_modified"
    scenario = ".._scenarios_supply_binding"
    summary = json.loads((RUNS / "r25" / "r25_summary.json").read_text())
    a.best = next(r for r in summary if r["group"] == a.group and r["seed"] == a.seed)["selected"]
    a.epoch = a.best
    found = glob.glob(str(runs / "results" / scenario / "models" / "*_{}_BR_*".format(tag) / "*") + os.sep)
    assert len(found) == 1, (tag, found)
    source = Path(found[0])
    work = ROOT.parent / "tmp" / "r35" / "{}_{}".format(a.group, a.seed)
    cwd = work / "RL_pricing_modified"
    target = cwd / source.relative_to(runs)
    target.mkdir(parents=True, exist_ok=True)
    if not (work / "scenarios").exists():
        (work / "scenarios").symlink_to(SCENARIOS)
    shutil.copy(source / "policy_best.pt", target / "policy_best.pt")
    crn = glob.glob(str(runs / "results" / scenario / "tests" / "*_{}_BR_*".format(tag) / "*" /
                        "crn_test_epoch{}.json".format(a.best)))
    a.expect = json.loads(Path(crn[0]).read_text())["profits"][0]
    import joint_training
    joint_training.evaluate_joint = lambda *evaluation_args: probe(a, folder, *evaluation_args)
    torch.set_num_threads(1)
    os.chdir(cwd)
    sys.argv = [str(ROOT / "main.py")] + argv
    runpy.run_path(str(ROOT / "main.py"), run_name="__main__")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["cond", "td3static", "td3eval"])
    ap.add_argument("--name", choices=list(CONDS))
    ap.add_argument("--group", choices=["g99", "g999"])
    ap.add_argument("--seed", type=int)
    ap.add_argument("--dir", default=str(RUNS / "r35"))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--threads", type=int, default=4, help="four-period searches running at the same time")
    ap.add_argument("--batch", type=int, default=320, help="evaluation days between two saves")
    ap.add_argument("--budget", type=float, default=1100, help="seconds after which no new batch / iteration starts")
    a = ap.parse_args()
    folder = Path(a.dir).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    dict(cond=cond, td3static=td3static, td3eval=td3eval)[a.part](a, folder)


if __name__ == "__main__":
    main()
