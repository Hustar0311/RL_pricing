#!/usr/bin/env python
"""Round 26 step 1: what the trained critics say about raising the share, by 6-hour period of the day.

For one run and one checkpoint the frozen policy (no exploration) plays the validation days; at every share decision
minute (t % share_period == 0) the observation and the executed normalised action are recorded and both critics are
differentiated with respect to the action there.  With share = centre + R * (level + offset) (R = share range, inside the
residual clip)  dQ/dshare = (dQ/dlevel + dQ/doffset) / 2 / R.

The controller is built by main.py itself (test mode), only the final scoring call is replaced, so network layout,
contract check and observations are those of the run.

  python tools/r26_critic_check.py --group g999 --seed 3 --epoch 40 --runs <dir of the retrieved run tree> --work <scratch dir> --out <json>

--runs holds results/.._scenarios_supply_binding/{models,tests}; --weights optionally holds <tag>/weights_epoch<N>.pt."""
import argparse
import glob
import json
import os
import runpy
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

GAMMA_ARG = {"g99": "", "g999": " --gamma 0.999"}
EXTRA = "--train_rng isolated --critic_target_tau 0.005 --log_update_stats --validate_at_start --keep_best_nonzero"
SCENARIO = ".._scenarios_supply_binding"


def period_of(t):
    return int(t % 1440) * 4 // 1440


def summary(values, periods, days):
    """Per period: mean, standard error over states, standard error over day means, share of positive values."""
    values, periods, days = map(np.asarray, (values, periods, days))
    out = []
    for k in range(4):
        v, d = values[periods == k], days[periods == k]
        by_day = np.array([v[d == x].mean() for x in np.unique(d)])
        out.append(dict(n=int(v.size), mean=float(v.mean()), se=float(v.std(ddof=1) / np.sqrt(v.size)),
                        se_day=float(by_day.std(ddof=1) / np.sqrt(by_day.size)) if by_day.size > 1 else None,
                        positive=float((v > 0).mean())))
    return out


def probe(a, env, controller, train_rates, test_rates, args):
    import evaluation as ev
    from joint_checkpoint import load_checkpoint
    load_checkpoint(controller, env, args, a.epoch, training=False)
    pricer, spec = controller.pricer, controller.action_spec
    pricer.eval()
    n_price = spec.num_zone
    if spec.share_actor_dim != 2 or spec.share_policy != "P1.5":
        raise SystemExit("expected one share level and one group offset, got policy {} width {}".format(spec.share_policy, spec.share_actor_dim))
    val_days, test_days = ev.day_plan(len(test_rates))

    class Recorder(ev.FrozenRLPolicy):
        states = None

        def act(self, env, t):
            record = t % self.controller.share_period == 0
            if record:   # observe() only reads the environment
                state, state2d = self.controller.observe(env, self.od, t)
            action = super().act(env, t)
            if record:
                self.states.append((state, state2d, self.controller.prices.clone(), t))
            return action

    def day(seed, d, recorder):
        np.random.seed(seed)
        cfg = SimpleNamespace(**vars(args))
        cfg.br_random_seed = seed
        world = ev.make_env(env.travel_distance, env.travel_time, env.veh_profiles, cfg)
        controller.held_share = None
        policy = (Recorder if recorder is not None else ev.FrozenRLPolicy)(controller, args.frequency, args.od_permutation)
        if recorder is not None:
            policy.states = recorder
        warm = np.asarray(train_rates[-1440:]) if len(train_rates) >= 1440 else None
        rates = np.asarray(test_rates[d * 1440:(d + 1) * 1440])
        return ev.simulate(world, policy, rates, seed, ev.make_matcher(env.travel_time), warmup_rates=warm,
                           warmup_policy=ev.FrozenRLPolicy(controller, args.frequency, args.od_permutation))

    # loading check: test day 201 must reproduce the recorded CRN profit of this checkpoint
    check = None
    if a.expect_profit is not None:
        profit = float(ev.summarize(day(ev.TEST_SEEDS[0], test_days[0], None), len(env.veh_profiles))["profit"])
        check = dict(seed=ev.TEST_SEEDS[0], here=profit, recorded=a.expect_profit, rel_diff=abs(profit / a.expect_profit - 1.0))

    states, day_index = [], []
    for i, seed in enumerate(ev.validation_seeds(a.days)):
        before = len(states)
        day(seed, val_days[i % len(val_days)], states)
        day_index += [seed] * (len(states) - before)

    R = spec.share_max - spec.share_min
    critics = [dict(share=[], price=[], level=[], offset=[]) for _ in range(2)]
    shares, clipped = [], []
    for state, state2d, action, t in states:
        action = action.clone().requires_grad_(True)
        tt = torch.tensor([[t]])
        q = pricer.critic(state[None], state2d[None], action, tt)
        for c in range(2):
            grad, = torch.autograd.grad(q[c].sum(), action, retain_graph=c == 0)
            g = grad[0].numpy().astype(float)
            critics[c]["level"].append(g[n_price] / R)
            critics[c]["offset"].append(g[n_price + 1] / R)
            critics[c]["share"].append((g[n_price] + g[n_price + 1]) / 2.0 / R)
            critics[c]["price"].append(float(g[:n_price].mean()))
        v = action.detach()[0].numpy()
        delta = R * (v[n_price] + v[n_price + 1])
        clipped.append(abs(delta) >= spec.share_residual_clip > 0)
        shares.append(float(spec.decode(v[None], t).share.mean()))
    periods = [period_of(s[3]) for s in states]
    out = dict(group=a.group, seed=a.seed, epoch=a.epoch, n_states=len(states), days=list(ev.validation_seeds(a.days)),
               load_check=check, clipped_states=int(np.sum(clipped)),
               share_by_period=[float(np.mean([s for s, p in zip(shares, periods) if p == k])) for k in range(4)],
               critics=[dict(dq_dshare=summary(c["share"], periods, day_index), dq_dprice=summary(c["price"], periods, day_index),
                             dq_dlevel=summary(c["level"], periods, day_index), dq_doffset=summary(c["offset"], periods, day_index)) for c in critics])
    Path(a.out).write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, choices=list(GAMMA_ARG))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epoch", type=int, required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--days", type=int, default=5)
    ap.add_argument("--prefix", default="t25")
    ap.add_argument("--extra", default=None, help="T2_EXTRA of the run (default: the round 25 arguments of the group)")
    a = ap.parse_args()
    for key in ("out", "work", "runs", "weights"):
        if getattr(a, key):
            setattr(a, key, str(Path(getattr(a, key)).resolve()))

    os.environ.update(T2_R10="1", T2_R10_START="r10/proto2", T2_PFX=a.prefix + a.group, T2_VAL_DAYS="8",
                      T2_EXTRA=a.extra if a.extra is not None else EXTRA + GAMMA_ARG[a.group])
    import t2_run
    _, argv = t2_run.build(SimpleNamespace(setting="S1", policy="P1.5SC", start="warm", seed=a.seed, epochs=100,
                                           passenger_model="M2", w=0.25, t3=True, market="M2"))
    argv = ["test" if x == "train" else x for x in argv] + ["--crn_test", "--eval_checkpoint", "best"]
    tag = argv[argv.index("-n") + 1]

    # a scratch copy of the run folder: main.py writes under results/ relative to its working directory
    work = Path(a.work) / "{}{}_s{}_e{}".format(a.prefix, a.group, a.seed, a.epoch)
    cwd = work / "RL_pricing_modified"
    cwd.mkdir(parents=True, exist_ok=True)
    link = work / "scenarios"
    if not link.exists():
        link.symlink_to(ROOT.parent / "scenarios")
    found = glob.glob(os.path.join(a.runs, "results", SCENARIO, "models", "*_{}_BR_*".format(tag), "*") + os.sep)
    if len(found) != 1:
        raise SystemExit("expected one model folder for {}, found {}".format(tag, found))
    source = Path(found[0])
    rel = source.relative_to(a.runs)
    target = cwd / rel
    target.mkdir(parents=True, exist_ok=True)
    weights = Path(a.weights) / tag / "weights_epoch{}.pt".format(a.epoch) if a.weights else None
    if weights is not None and weights.exists():
        shutil.copy(weights, target / weights.name)
    else:
        shutil.copy(source / "policy_best.pt", target / "policy_best.pt")

    crn = glob.glob(os.path.join(a.runs, "results", SCENARIO, "tests", "*_{}_BR_*".format(tag), "*", "crn_test_epoch{}.json".format(a.epoch)))
    a.expect_profit = json.loads(Path(crn[0]).read_text())["profits"][0] if crn else None

    import joint_training
    joint_training.evaluate_joint = lambda *evaluation_args: probe(a, *evaluation_args)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    os.chdir(cwd)
    sys.argv = [str(ROOT / "main.py")] + argv
    runpy.run_path(str(ROOT / "main.py"), run_name="__main__")


if __name__ == "__main__":
    main()
