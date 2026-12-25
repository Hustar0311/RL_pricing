"""V2 evaluation toolkit: common-random-number day simulation, profit decomposition,
passenger surplus, driver metrics and policies for static references / shock studies.

A policy is any object with ``act(env, t) -> EconomicAction`` called once per minute.
All randomness of demand draws comes from a private ``RandomState(seed)`` so two policies
evaluated on the same seed see the same potential demand (common random numbers).
"""
import copy
import os
import types

import numpy as np

import chen

from economic_action import DELTA, EconomicAction
from sim import Environment

SLOT = 30  # service-rate / share time slot (minutes)


# --------------------------------------------------------------------------- policies
class StaticPolicy:
    """Constant (p, s), optionally different per period: ``price``/``share`` are scalars or (K,) arrays
    over equal-length periods of the day."""

    def __init__(self, num_zone, price, share=DELTA, periods=1, day_minutes=1440):
        self.n, self.day = num_zone, day_minutes
        self.price = np.atleast_1d(np.asarray(price, dtype=float))
        self.share = np.atleast_1d(np.asarray(share, dtype=float))
        self.periods = max(len(self.price), len(self.share), periods)

    def act(self, env, t):
        k = min(int((t % self.day) * self.periods // self.day), self.periods - 1)
        p = float(self.price[min(k, len(self.price) - 1)])
        s = float(self.share[min(k, len(self.share) - 1)])
        price, share = np.full(self.n, p), np.full(self.n, s)
        return EconomicAction(price, share * (price / DELTA), share)


class FunctionPolicy:
    """policy.act = fn(env, t) -> (price vector, share vector)."""

    def __init__(self, fn):
        self.fn = fn

    def act(self, env, t):
        price, share = self.fn(env, t)
        price, share = np.asarray(price, dtype=float), np.asarray(share, dtype=float)
        return EconomicAction(price, share * (price / DELTA), share)


class FrozenRLPolicy:
    """Trained controller in test mode (no exploration); honours the decision frequency and held shares."""

    def __init__(self, controller, frequency=1, od_permutation=True):
        self.controller, self.frequency, self.od = controller, frequency, od_permutation
        self.last = None

    def act(self, env, t):
        if self.last is None or t % self.frequency == 0:
            self.last = self.controller.update_action(env, t, "test", self.od)
        return self.last


# --------------------------------------------------------------------------- passenger surplus
def logistic(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))


def passenger_surplus_terms(env, rates_t, price, base_fare):
    """Per origin zone j: sum_k F0_jk * M_jk * (theta_p / beta) * ln(1 + exp(U_j / theta_p)).

    M1: beta = alpha_p, M~ = D-bar.  M2: beta = b, M~ = D-bar / sigma(c / theta).  M0 is reported with the
    anchored (M2) form as a proxy only."""
    if getattr(env, "behavior_model", "calibrated") == "chen":
        if env.chen["chen_value_dist"] != "lognormal":
            return np.full(env.num_zone, np.nan)   # only defined for the lognormal valuation
        rho = chen.congestion(np.sum(env.pass_count, axis=(0, 2)), env.veh_count)
        cost = np.atleast_1d(np.broadcast_to(price, (env.num_zone,)) + env.chen["chen_wait"] * rho ** 2)
        value = np.array([chen.expected_surplus(float(c), env.chen["chen_value_mu"], env.chen["chen_value_sigma"],
                                                env.chen["chen_beta_c"]) if np.isfinite(c) else 0.0 for c in cost])
        market = rates_t / float(logistic(env.anchor_c / env.beta_passenger))
        return (base_fare * market).sum(axis=1) * value
    theta = env.beta_passenger
    model = env.passenger_model if env.use_passenger_entry_br else "M0"
    congestion = np.sum(env.pass_count, axis=(0, 2)) / (env.veh_count + 1.0)
    if model == "M1":
        util = env.passenger_base_utility - env.passenger_price_sensitivity * price - env.passenger_wait_sensitivity * congestion ** 2
        beta, market = env.passenger_price_sensitivity, rates_t
    else:
        util = env.anchor_c + env.anchor_slope * (env.anchor_p0 - price) - env.passenger_wait_sensitivity * congestion ** 2
        beta, market = env.anchor_slope, rates_t / float(logistic(env.anchor_c / theta))
    value = (theta / beta) * np.logaddexp(0.0, util / theta)
    return (base_fare * market).sum(axis=1) * value


# --------------------------------------------------------------------------- simulation
def obs_bin_minutes(config):
    """Width of the arrival-time bins of busy vehicles in the observation: --obs_bin_minutes, else --frequency.
    Training, validation, --crn_test and evaluate_joint all use this value."""
    return int(getattr(config, "obs_bin_minutes", None) or getattr(config, "frequency", None) or 1)


def make_env(td, tt, vp, br_config):
    return Environment(td, tt, vp, td.shape[0], frequency=obs_bin_minutes(br_config), br_config=br_config)


def _round_fractional(rs, expected):
    expected = np.maximum(np.asarray(expected, dtype=float), 0.0)
    base = np.floor(expected)
    return (base + rs.binomial(1, np.clip(expected - base, 0.0, 1.0))).astype(int)


def simulate(env, policy, rates, seed, matcher, minutes=None, warmup_rates=None, warmup_policy=None,
             demand_scale=None, driver_shock=None, observer=None):
    """Run one evaluation day. Returns a list of per-minute dict records.

    demand_scale(t) -> multiplier on the potential demand; driver_shock = (t0, fraction): at t0 that fraction of
    the fleet (fixed by seed) is forced offline for the rest of the run."""
    minutes = len(rates) if minutes is None else minutes
    rs = np.random.RandomState(seed)
    base_fare = env.alpha0 + env.alpha1 * env.travel_distance + env.beta1 * env.travel_time
    n_veh = len(env.veh_profiles)
    removed = None
    if driver_shock is not None:
        order = np.random.RandomState(seed + 7919).permutation(n_veh)
        removed = set(order[: int(round(driver_shock[1] * n_veh))].tolist())
    if warmup_rates is not None:
        wp = warmup_policy or policy
        for t in range(len(warmup_rates)):
            a = wp.act(env, t)
            _, sched = matcher(np.sum(env.pass_count, axis=(0, 2)), env.veh_count)
            pot = _round_fractional(rs, warmup_rates[t])
            env.step(_entry(env, rs, pot, a.price), sched, a.price, a.compensation)
    records = []
    for t in range(minutes):
        if removed is not None and t >= driver_shock[0]:
            _force_offline(env, removed)
        a = policy.act(env, t)
        _, sched = matcher(np.sum(env.pass_count, axis=(0, 2)), env.veh_count)
        mu = rates[t] * (1.0 if demand_scale is None else demand_scale(t))
        pot = _round_fractional(rs, mu)
        actual = _entry(env, rs, pot, a.price)
        cs_zone = passenger_surplus_terms(env, np.asarray(mu), a.price, base_fare)
        res = env.step(actual, sched, a.price, a.compensation)
        st, au = env.get_last_step_stats(), env.get_last_step_audit()
        served_by_origin = np.bincount(au["service_passenger_origin"], minlength=env.num_zone)
        records.append(dict(
            t=t, fare=res[0], expense=res[1], served=res[2], left=res[3], profit=res[0] - res[1],
            driver_pay=au["driver_payment_total"], pickup=au["pickup_cost_total"],
            neg_margin_orders=au["negative_margin_order_count"], active=env.active_veh,
            idle=int(env.veh_count.sum()), busy=au["busy_vehicle_count"], potential=float(np.sum(pot)),
            entered=float(np.sum(actual)),
            switch_on=st["driver_switch_online_count"], switch_off=st["driver_switch_offline_count"],
            omega=env.avg_profit, reference=env.reference_income,
            price_zone=np.asarray(a.price, dtype=np.float32),   # round 17: per-zone price of the minute (only used by --crn_zone_detail)
            price_mean=float(a.price.mean()), share_mean=float(a.share.mean()) if a.share is not None else DELTA,
            pay_per_order=(au["driver_payment_total"] / res[2]) if res[2] > 0 else np.nan,
            fare_per_order=(res[0] / res[2]) if res[2] > 0 else np.nan,
            entered_by_origin=actual.sum(axis=1).astype(float), served_by_origin=served_by_origin.astype(float),
            cs_zone=cs_zone))
        if observer is not None:
            observer(env, t)
    return records


def _entry(env, rs, potential, price):
    if env.use_passenger_entry_br:
        return env.apply_passenger_bounded_rationality(potential, price)
    expected = potential * (1.0 / np.asarray(price))[:, None]  # M0: potential scaled by 1 / p
    return env.apply_passenger_bounded_rationality(_round_fractional(rs, expected), price)


def _force_offline(env, removed):
    for v in env.veh_list:
        if v.id in removed and v.state != 2:
            if v.state == 0:
                env.veh_count[v.loc] -= 1
                env.veh_queue[v.loc].remove(v)
                env.active_veh -= 1
            else:
                env.active_veh -= 1
            v.state = 2
        v.decision_pending = False
    for vid in removed:  # keep them offline: infinite reservation wage
        env.veh_list[vid].profile = 1e9


# --------------------------------------------------------------------------- metrics
def summarize(records, n_vehicles, days=1.0, slot=SLOT):
    """Aggregate per-minute records of one evaluation day."""
    g = lambda k: np.array([r[k] for r in records], dtype=float)
    fare, expense, pay, served = g("fare"), g("expense"), g("driver_pay"), g("served")
    entered_o = np.array([r["entered_by_origin"] for r in records])
    served_o = np.array([r["served_by_origin"] for r in records])
    cs_zone = np.array([r["cs_zone"] for r in records])
    T = len(records)
    cs_raw = float(cs_zone.sum())
    cs = 0.0
    for a in range(0, T, slot):
        sl = slice(a, min(a + slot, T))
        rate = np.divide(served_o[sl].sum(0), entered_o[sl].sum(0), out=np.zeros(entered_o.shape[1]),
                         where=entered_o[sl].sum(0) > 0)
        cs += float((rate * cs_zone[sl].sum(0)).sum())
    active = g("active")
    online_hours = active.sum() / 60.0
    # no-sale spell: longest run of minutes with demand but nobody served
    no_sale, run = 0, 0
    for r in records:
        run = run + 1 if (r["served"] == 0 and r["entered"] > 0) else 0
        no_sale = max(no_sale, run)
    low = active < 0.1 * n_vehicles
    switches = g("switch_on") + g("switch_off")
    return dict(
        profit=float((fare - expense).sum()), revenue=float(fare.sum()), orders=float(served.sum()),
        driver_income=float(pay.sum()), take_rate=float(1.0 - pay.sum() / max(fare.sum(), 1e-12)),
        non_pay_cost=float((expense - pay).sum()), driver_hourly=float(pay.sum() / max(online_hours, 1e-12)),
        negative_margin_orders=float(g("neg_margin_orders").sum()), online_vehicle_hours=float(online_hours),
        mean_active=float(active.mean()), switches_per_vehicle_day=float(switches.sum() / (n_vehicles * days)),
        longest_no_sale_minutes=int(no_sale), low_supply_minutes=int(low.sum()),
        supply_recovery_minutes=_recovery(low), consumer_surplus=cs, consumer_surplus_unscaled=cs_raw,
        mean_price=float(g("price_mean").mean()), mean_share=float(g("share_mean").mean()))


def _recovery(low):
    """Minutes from the first low-supply minute until supply is back above the threshold (0 if never low)."""
    if not low.any():
        return 0
    first = int(np.argmax(low))
    back = np.where(~low[first:])[0]
    return int(back[0]) if len(back) else int(len(low) - first)


def decompose(a, b):
    """Midpoint three-term decomposition of profit(b) - profit(a).

    profit = (1 - s) R - C with R = N f.  Returns share / fare-level / volume+cost terms and the residual."""
    def parts(m):
        R, N = m["revenue"], m["orders"]
        return dict(R=R, N=N, f=R / max(N, 1e-12), s=m["driver_income"] / max(R, 1e-12), C=m["non_pay_cost"])
    A, B = parts(a), parts(b)
    mid = {k: 0.5 * (A[k] + B[k]) for k in A}
    d = {k: B[k] - A[k] for k in A}
    share_term = -mid["R"] * d["s"]
    price_term = (1.0 - mid["s"]) * mid["N"] * d["f"]
    volume_term = (1.0 - mid["s"]) * mid["f"] * d["N"] - d["C"]
    total = b["profit"] - a["profit"]
    return dict(delta_profit=total, share_term=share_term, fare_term=price_term, volume_cost_term=volume_term,
                error=total - (share_term + price_term + volume_term))


# --------------------------------------------------------------------------- scenario helpers
def load_scenario(folder, mmap=True):
    import os
    import data_loading
    td, tt, vp = (np.load(os.path.join(folder, n)) for n in ("td.npy", "tt.npy", "vp.npy"))
    return td, tt, vp, data_loading.load_demand(os.path.join(folder, "dd_test.npy"), mmap), \
        data_loading.load_demand(os.path.join(folder, "dd_train.npy"), mmap)


def make_matcher(tt):
    from center import Platform
    stub = types.SimpleNamespace(num_zone=tt.shape[0], travel_time=tt)
    return lambda pc, vc: Platform.batch_matching(stub, pc, vc)


def br_config(seed, **kw):
    base = dict(use_passenger_entry_br=False, use_driver_online_br=False, br_random_seed=seed, seed=seed,
                action_mode="joint")
    # round 9: tools can switch the driver decision order for a whole run with RL_DRIVER_DECISION_TIMING=before_dispatch
    # (and RL_DRIVER_DROPOFF_Q); an explicit config_kw entry wins.  Unset = legacy, step-identical to earlier rounds.
    if os.environ.get("RL_DRIVER_DECISION_TIMING"):
        base["driver_decision_timing"] = os.environ["RL_DRIVER_DECISION_TIMING"]
    if os.environ.get("RL_DRIVER_DROPOFF_Q"):
        base["driver_dropoff_decision_prob"] = float(os.environ["RL_DRIVER_DROPOFF_Q"])
    base.update(kw)
    return types.SimpleNamespace(**base)


def run_policy(scenario, policy, seed, config_kw=None, minutes=None, **kw):
    """One CRN evaluation day of ``policy`` on ``scenario`` = (td, tt, vp, dd_test, dd_train)."""
    td, tt, vp, dd_test, dd_train = scenario
    np.random.seed(seed)
    env = make_env(td, tt, vp, br_config(seed, **(config_kw or {})))
    warm = np.asarray(dd_train[-1440:]) if len(dd_train) >= 1440 else None
    records = simulate(env, policy, dd_test, seed, make_matcher(tt), minutes=minutes, warmup_rates=warm, **kw)
    return records, len(vp), env


# --------------------------------------------------------------------------- validation / test days
VALIDATION_SEEDS = (301, 302, 303)          # 3 validation days: used for checkpoint selection
def validation_seeds(n=3):
    """n validation days: seeds 301..300+n (never overlapping the test seeds 201-220); n = 3 is the original VALIDATION_SEEDS."""
    return tuple(range(301, 301 + int(n)))


TEST_SEEDS = tuple(range(201, 221))         # 20 CRN test days: never used for any selection
DAY = 1440


def day_plan(total_minutes):
    """(validation day slices, test day slices): with >= 4 days of held-out demand the first 3 days validate and
    the rest test; with a single day the two sets differ in their random seeds only."""
    n_days = max(total_minutes // DAY, 1)
    if n_days >= 4:
        val, test = list(range(3)), list(range(3, n_days))
    else:
        val, test = [0], [0]
    return val, test


NYC_EVAL_MINUTES = 2880


def policy_day_scores(controller, args, td, tt, vp, train_rates, test_rates, seeds, days, full_horizon=False, demand_scale=None, driver_shock=None):
    """Score a (frozen) controller on CRN days: mean platform profit per day plus full summaries."""
    scores = []
    for i, seed in enumerate(seeds):
        d = days[i % len(days)]
        np.random.seed(seed)
        cfg = types.SimpleNamespace(**{k: v for k, v in vars(args).items()})
        cfg.br_random_seed = seed
        env = make_env(td, tt, vp, cfg)
        saved_held, controller.held_share = getattr(controller, "held_share", None), None
        try:
            policy = FrozenRLPolicy(controller, args.frequency, args.od_permutation)
            warm = np.asarray(train_rates[-1440:]) if len(train_rates) >= 1440 else None
            rates = np.asarray(test_rates[:NYC_EVAL_MINUTES]) if full_horizon else np.asarray(test_rates[d * DAY:(d + 1) * DAY])   # NYC: the first 2880 held-out minutes, exactly the horizon of the static references (tools/t3_nyc_static.py SR.MINUTES)
            records = simulate(env, policy, rates, seed, make_matcher(tt), warmup_rates=warm, demand_scale=demand_scale, driver_shock=driver_shock)
        finally:
            controller.held_share = saved_held
        sm = summarize(records, len(vp)); T = len(records); idx = np.arange(T) * 4 // T   # round 14: mean share / price of the 4 equal parts of the scored horizon (shape of a learned time-of-day policy)
        sm["share_period"] = [float(np.mean([r["share_mean"] for r, i in zip(records, idx) if i == k])) for k in range(4)]
        sm["price_period"] = [float(np.mean([r["price_mean"] for r, i in zip(records, idx) if i == k])) for k in range(4)]
        if getattr(args, "crn_zone_detail", False):   # round 17 (NYC): mean price of every zone in each of the 4 equal parts of the horizon
            sm["price_zone_period"] = [np.mean([r["price_zone"] for r, i in zip(records, idx) if i == k], axis=0).astype(float).tolist() for k in range(4)]
        scores.append(sm)
    return scores
