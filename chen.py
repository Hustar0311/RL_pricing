"""Round 28: Chen-style behaviour model (--behavior_model chen), 1223方案调整.md section 3.

Money is measured in STANDARD ORDERS (the base fare F of the demand-weighted mean trip), so price multiplier p is the
passenger's price, s * p is the driver's pay per order, and both error scales beta are in the same unit.

  passenger: P_c = sigma((v - p - a rho_c^2) / beta_c),  rho_c = waiting requests / idle vehicles of the origin zone
  driver:    P_p = sigma((w rho_p + c_p - b) / beta_p),  rho_p = min(waiting / vehicles, 1), the deciding driver counted
             c_p (--chen_constant, default 0) is the non-money preference for being online
             inertia, two forms (not both): --chen_inertia adds the logit offset +/- kappa_delta / 2 (nothing at beta_p = 0
             except on a tie); --chen_switch_cost h adds +h (online) / -h (offline) to the net utility, defined at every beta
  b_n = delta * vp_n * tau / F   (vp is a reservation income per vehicle-minute in the units of the pre-delta income
                                  signal, delta * vp is the matching take-home pay, tau the minutes of a standard order)

beta = 0 is the threshold rule on the net utility, a tie counts one half.  Edge cases: no vehicle and somebody waiting:
rho_c is infinite (nobody enters); nobody waiting: rho_c = 0 and rho_p = 0 (also when there is no vehicle);
existing-driver opportunity with no vehicle is 0.

Constants: chen_wait = 0.134 is the M2 wait term of the round-25 market in fare units (passenger_wait_sensitivity 0.5 / anchor
slope 3.718); the lognormal (0.278, 0.451) reproduces the M2 anchor share and elasticity at price 1; the common value 2.0 is
a candidate without a calibration source."""
import math
from functools import lru_cache
from statistics import NormalDist

import numpy as np

# equal-probability quantile midpoints of a standard normal: a smooth-enough mixture also when beta is tiny
NORMAL_NODES = np.array([NormalDist().inv_cdf((i + 0.5) / 4000) for i in range(4000)])

DEFAULTS = dict(chen_value_dist="common", chen_value=2.0, chen_value_mu=0.278, chen_value_sigma=0.451,
                chen_wait=0.134, chen_beta_c=0.5, chen_beta_p=0.5, chen_constant=0.0, chen_switch_cost=0.0, chen_inertia=False, chen_ratio_window=1,
                chen_standard_fare=None, chen_standard_minutes=None)


def probability(utility, beta, offset=0.0):
    """Binary logit; at beta = 0 the limit of sigma(U / beta + offset): sign of U, and sigma(offset) on a tie."""
    utility = np.asarray(utility, dtype=float)
    if beta < 0:
        raise ValueError("beta must be >= 0")
    tie = 1.0 / (1.0 + math.exp(-offset))
    if beta == 0:
        return np.where(utility > 0, 1.0, np.where(utility < 0, 0.0, tie))
    with np.errstate(over="ignore"):
        z = np.clip(utility / beta + offset, -700, 700)
    return 1.0 / (1.0 + np.exp(-z))


def congestion(waiting, vehicles):
    """rho_c per zone."""
    waiting, vehicles = np.asarray(waiting, dtype=float), np.asarray(vehicles, dtype=float)
    ratio = np.divide(waiting, vehicles, out=np.zeros_like(waiting), where=vehicles > 0)
    return np.where((vehicles <= 0) & (waiting > 0), np.inf, ratio)


def opportunity(waiting, vehicles):
    """rho_p = min(waiting / vehicles, 1); 0 without vehicles."""
    waiting, vehicles = float(waiting), float(vehicles)
    return min(waiting / vehicles, 1.0) if vehicles > 0 else 0.0


@lru_cache(maxsize=200000)
def _mixture(cost, mu, sigma, beta_c):
    """Entry probability at one cost, averaged over the lognormal nodes.  Cached: the cost takes few distinct values
    (price + a * (ratio of two small integers) ** 2) and the average over 4000 nodes dominates the run time."""
    return float(probability(np.exp(mu + sigma * NORMAL_NODES)[None, :] - np.array([[cost]]), beta_c).mean(1)[0])


@lru_cache(maxsize=200000)
def expected_surplus(cost, mu, sigma, beta_c):
    """Passenger surplus per potential passenger in price units: E[max(v - cost, 0)] at beta_c = 0, else the logit
    inclusive value E[beta_c ln(1 + exp((v - cost) / beta_c))]; v lognormal."""
    if beta_c == 0:
        if cost <= 0:
            return math.exp(mu + sigma * sigma / 2.0) - cost
        z = (mu - math.log(cost)) / sigma
        phi = lambda x: 0.5 * math.erfc(-x / math.sqrt(2.0))
        return math.exp(mu + sigma * sigma / 2.0) * phi(z + sigma) - cost * phi(z)
    utility = (np.exp(mu + sigma * NORMAL_NODES) - cost) / beta_c
    return float(beta_c * np.logaddexp(0.0, utility).mean())


def entry_probability(price, rho_c, beta_c, cfg):
    """Share of the potential market that requests a ride, per zone."""
    cost = np.asarray(price, dtype=float) + cfg["chen_wait"] * np.asarray(rho_c, dtype=float) ** 2
    cost = np.atleast_1d(cost)
    blocked = ~np.isfinite(cost)
    safe = np.where(blocked, 0.0, cost)
    if cfg["chen_value_dist"] == "common":
        p = probability(cfg["chen_value"] - safe, beta_c)
    elif cfg["chen_value_dist"] == "lognormal":
        mu, sigma = cfg["chen_value_mu"], cfg["chen_value_sigma"]
        if beta_c == 0:
            p = np.array([1.0 if x <= 0 else 0.5 * math.erfc((math.log(x) - mu) / (sigma * math.sqrt(2.0))) for x in safe])
        else:
            p = np.array([_mixture(float(x), mu, sigma, beta_c) for x in safe])
    else:
        raise ValueError("chen_value_dist must be common or lognormal")
    return np.where(blocked, 0.0, p)


def reservation(vp, delta, standard_minutes, standard_fare):
    """b_n in standard orders."""
    return delta * np.asarray(vp, dtype=float) * standard_minutes / standard_fare


def standard_order(travel_distance, travel_time, demand=None, alpha0=2.0, alpha1=2.0, beta1=0.4):
    """(F, tau): base fare and trip minutes of the demand-weighted mean request (uniform over OD pairs without demand)."""
    fare = alpha0 + alpha1 * np.asarray(travel_distance, dtype=float) + beta1 * np.asarray(travel_time, dtype=float)
    weight = np.ones_like(fare) if demand is None else np.asarray(demand, dtype=float).reshape(-1, *fare.shape).sum(0)
    return float((fare * weight).sum() / weight.sum()), float((np.asarray(travel_time, dtype=float) * weight).sum() / weight.sum())
