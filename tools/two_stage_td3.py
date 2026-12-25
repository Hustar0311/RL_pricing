#!/usr/bin/env python
"""Round 27 A2: the project's TD3 update on the delayed-return problem with a known answer.

One decision every 30 minutes: x in [0, 1] (actor output a in [-1, 1], x = (a + 1) / 2), pay 200 x at the decision
minute, receive 300 x 240 minutes later, reward 0 otherwise.  One transition per minute, 144,000 minutes.
The update is pricer.TD3.update_policy (share mode with no price dimension: the actor only gets gradient on decision
samples), batch 32, critic lr 1e-3, actor lr 1e-5, gradient clipping, delayed actor schedule n / ln(n + 1) with base gap
25, actor-target coefficient 0.001, the exploration noise of center.py (0.5 * 0.9^round, floor 0.1, 10-slot correlated).
Networks are small MLPs.

--state phase    the task's state: minutes since the last decision only.  The return of a decision arrives 8 decisions
                 later and the value bootstrapped at the next decision does not depend on the earlier action, so no
                 critic over this state can credit it: this is a control, not a solvable problem.
--state markov   phase plus the actions whose payment is still pending (8 slots): the problem is a Markov one.

  python tools/two_stage_td3.py --gamma 0.999 --tau 0.005 --scale 1.0 --seed 1 --state markov --out run.json"""
import argparse
import json
import math
import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch.optim import Adam

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from joint_replay import JointMemory  # noqa: E402
from pricer import TD3  # noqa: E402

PERIOD, DELAY, ROUND = 30, 240, 1440
PENDING = DELAY // PERIOD          # 8 decisions


class Actor(torch.nn.Module):
    def __init__(self, width, penalty=0.0):
        super().__init__()
        self.penalty = penalty                # loss term penalty * mean(z^2) on the pre-tanh output (actor update only)
        self.linears = torch.nn.ModuleList([torch.nn.Linear(width, 128), torch.nn.Linear(128, 128), torch.nn.Linear(128, 1)])

    def forward(self, state, state2d, t):
        h = torch.relu(self.linears[0](state))
        h = torch.relu(self.linears[1](h))
        z = self.linears[2](h)
        if self.penalty and z.requires_grad:   # only the actor update runs the actor with gradients
            value = z.detach()
            z.register_hook(lambda g: g + 2.0 * self.penalty * value / value.numel())
        return torch.tanh(z)


class Critic(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.q = torch.nn.ModuleList([torch.nn.Sequential(torch.nn.Linear(width + 1, 128), torch.nn.ReLU(), torch.nn.Linear(128, 128),
                                                          torch.nn.ReLU(), torch.nn.Linear(128, 1)) for _ in range(2)])

    def forward(self, state, state2d, action, t):
        x = torch.cat([state, action], 1)
        return self.q[0](x), self.q[1](x)


class Learner(TD3):
    def __init__(self, width, gamma, tau, scale, actor_lr=1e-5, policy_every=0, warmup_updates=0, penalty=0.0):
        self.actor, self.actor_target = Actor(width, penalty), Actor(width)
        self.critic, self.critic_target = Critic(width), Critic(width)
        last = self.actor.linears[-1]                 # start at x = 0.5
        last.weight.data.zero_()
        last.bias.data.zero_()
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.actor_lr, self.critic_lr = actor_lr, 1e-3
        self.actor_optim = Adam(self.actor.parameters(), lr=self.actor_lr)
        self.critic_optim = Adam(self.critic.parameters(), lr=self.critic_lr)
        self.joint = self.share = True
        self.share_period, self.num_price, self.share_actor_dim, self.kappa = PERIOD, 0, 1, None
        self.policy_delay, self.policy_freq, self.forget, self.writer = policy_every, max(warmup_updates, 1), False, None
        self.gamma, self.critic_target_tau, self.share_actor_lr_scale = gamma, tau, scale
        self.critic_updates = self.update_time = 0
        self.last_metrics = {}


def observation(phase, pending, state_kind):
    """pending: actions of earlier decisions whose payment has not arrived at the START of minute `phase`, oldest first."""
    values = [phase / PERIOD]
    if state_kind == "markov":
        slots = [(a + 1.0) / 2.0 for a in pending]
        values += slots + [0.0] * (PENDING - len(slots))
    return torch.tensor(values, dtype=torch.float32)


def run(gamma, tau, scale, seed, state_kind, rounds=100, batch=32, log=None, actor_lr=1e-5, policy_every=0, payoff="linear",
        warmup_rounds=0, penalty=0.0):
    torch.manual_seed(seed)
    import random
    random.seed(seed)
    width = 1 + (PENDING if state_kind == "markov" else 0)
    learner = Learner(width, gamma, tau, scale, actor_lr, policy_every, warmup_rounds * ROUND, penalty)
    update_freq = 1 if policy_every else 25     # policy_every > 0: one actor update every that many critic updates (standard TD3)
    memory = JointMemory(10 * ROUND, 1)
    noise_slots = torch.zeros(10)
    empty = torch.zeros(1)
    due = deque([0.0] * PENDING, maxlen=PENDING)     # actions (normalised) awaiting payment, oldest first; -1 = x 0
    due.extend([-1.0] * PENDING)                     # nothing is owed before the first decision
    held = None
    history = []
    zero_state = [observation(0, [-1.0] * PENDING, state_kind)]
    recent_states = deque(zero_state, maxlen=48)     # decision states of the last day, for the diagnostics
    for step in range(rounds * ROUND):
        phase = step % PERIOD
        epsilon = max(0.5 * 0.9 ** (step // ROUND), 0.1)
        state = observation(phase, due, state_kind)
        with torch.no_grad():
            mean = learner.actor(state[None], None, None)[0, 0]
        noise_slots[:-1] = noise_slots[1:].clone()
        noise_slots[-1] = torch.randn(()) * epsilon / math.sqrt(10)
        reward = 0.0
        if phase == 0:
            held = float((mean + noise_slots.sum()).clamp(-1, 1))
            recent_states.append(state)
            matured = due.popleft()                  # the decision taken 240 minutes ago pays now
            gain = 300.0 * (matured + 1.0) / 2.0
            if payoff == "interior":                   # round 27 A1 continuous case: nothing beyond x = 1/3
                gain = min(gain, 100.0)
            reward = gain - 200.0 * (held + 1.0) / 2.0
        action = torch.tensor([[held]], dtype=torch.float32)
        if (step + 1) % PERIOD == 0:
            due.append(held)
        next_state = observation((step + 1) % PERIOD, due, state_kind)
        memory.push(state, empty, action, next_state, empty, reward, step, step + 1)
        if len(memory) >= batch:
            learner.update_policy(batch, memory, learner.critic_updates, update_freq=update_freq)
        if (step + 1) % ROUND == 0:
            states = torch.stack(list(recent_states))
            with torch.no_grad():
                output = learner.actor(states, None, None)
            row = dict(round=(step + 1) // ROUND, x=float((output.mean() + 1) / 2), actor_updates=learner.update_time)
            probe = output.clone().requires_grad_(True)
            q1, q2 = learner.critic(states, None, probe, None)
            for name, q in (("dq_dx_1", q1), ("dq_dx_2", q2)):
                grad, = torch.autograd.grad(q.sum(), probe, retain_graph=name == "dq_dx_1")
                row[name] = float(grad.mean()) * 2.0      # d/dx = 2 d/da
            history.append(row)
            if log and row["round"] % 5 == 0:
                print(json.dumps(row), flush=True)
    return history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gamma", type=float, required=True)
    ap.add_argument("--tau", type=float, required=True)
    ap.add_argument("--scale", type=float, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--state", choices=["phase", "markov"], required=True)
    ap.add_argument("--rounds", type=int, default=100)
    ap.add_argument("--actor_lr", type=float, default=1e-5)
    ap.add_argument("--policy_every", type=int, default=0, help="0 = the delayed schedule used so far; 2 = standard TD3")
    ap.add_argument("--payoff", choices=["linear", "interior"], default="linear")
    ap.add_argument("--warmup_rounds", type=int, default=0, help="rounds in which only the critic is updated")
    ap.add_argument("--penalty", type=float, default=0.0, help="weight of mean(z^2) of the pre-tanh actor output")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    history = run(a.gamma, a.tau, a.scale, a.seed, a.state, a.rounds, log=True, actor_lr=a.actor_lr,
                  policy_every=a.policy_every, payoff=a.payoff, warmup_rounds=a.warmup_rounds, penalty=a.penalty)
    Path(a.out).write_text(json.dumps(dict(args=vars(a), history=history)))


if __name__ == "__main__":
    main()
