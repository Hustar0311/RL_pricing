#!/usr/bin/env python
"""Elasticity measurement and frozen-policy shock responses.

* elasticities(): eps_S = d ln Q / d ln s and eps_{Q,p} (total) by central finite differences with CRN.
* shock_paths(): freeze a policy, inject a demand shock or remove drivers, return the price / actual driver pay /
  share response paths (shocked minus baseline) on common random numbers.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import evaluation as ev  # noqa: E402


def _orders(scenario, price, share, seeds, config_kw):
    q = []
    for seed in seeds:
        rec, _, _ = ev.run_policy(scenario, ev.StaticPolicy(scenario[0].shape[0], price, share), seed, config_kw)
        q.append(sum(r["served"] for r in rec))
    return float(np.mean(q))


def elasticities(scenario, p, s, seeds, config_kw=None, h=0.1):
    """Returns dict(eps_share, eps_price_total): log-log arc elasticities of served orders."""
    up_s, dn_s = _orders(scenario, p, s * (1 + h), seeds, config_kw), _orders(scenario, p, s * (1 - h), seeds, config_kw)
    up_p, dn_p = _orders(scenario, p * (1 + h), s, seeds, config_kw), _orders(scenario, p * (1 - h), s, seeds, config_kw)
    arc = lambda up, dn: float((np.log(up) - np.log(dn)) / (np.log(1 + h) - np.log(1 - h)))
    return dict(eps_share=arc(up_s, dn_s), eps_price_total=arc(up_p, dn_p))


def shock_paths(scenario, policy_factory, seed, config_kw=None, demand_factor=None, window=(240, 480),
                driver_fraction=None, shock_at=240, minutes=720):
    """Baseline vs shocked run of a frozen policy.  Paths are per-minute arrays:
    price, share, pay_per_order (actual driver pay), fare_per_order (passenger payment), active."""
    scale = None
    if demand_factor is not None:
        scale = lambda t: demand_factor if window[0] <= t < window[1] else 1.0
    base, _, _ = ev.run_policy(scenario, policy_factory(), seed, config_kw, minutes=minutes)
    shocked, _, _ = ev.run_policy(scenario, policy_factory(), seed, config_kw, minutes=minutes, demand_scale=scale,
                                  driver_shock=None if driver_fraction is None else (shock_at, driver_fraction))
    g = lambda recs, k: np.array([r[k] for r in recs], dtype=float)
    out = {}
    for key in ("price_mean", "share_mean", "pay_per_order", "fare_per_order", "active", "served"):
        out[key] = dict(base=g(base, key), shocked=g(shocked, key), response=g(shocked, key) - g(base, key))
    d_pay, d_fare = out["pay_per_order"]["response"], out["fare_per_order"]["response"]
    ok = np.isfinite(d_pay) & np.isfinite(d_fare) & (np.abs(d_fare) > 1e-9)
    out["pay_over_payment"] = np.divide(d_pay[ok], d_fare[ok])
    return out
