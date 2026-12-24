#!/usr/bin/env python
"""Round 27 A1: two-period models with exact answers (1223方案调整.md section 4 and appendices B, C, D).  Independent of the simulator.

  python tools/two_stage.py [--out results.json]

The four-cell model (item 5) is a definition made for checking the method, not a market:
  * one zone; period t has lambda_t potential requests and n_t drivers; congestion rho_c = lambda_t / n_t (appendix B approximation);
  * passengers: a few valuation types v, enter with probability sigma((v - p - a rho_c^2) / beta_c); requests d = lambda_t * mean prob.;
  * matched Q = min(d, n_t); platform profit (p - w - c) Q;
  * drivers: a few reservation types b, stay for period 2 with probability sigma((w_1 Q_1/n_1 - b) / beta_p); n_2 = n_1 * R + arrivals;
  * beta = 0 is the threshold rule on the net utility, a tie counts 0.5;
  * demand and supply are means (min of means), so the solution is exact for this mean model only;
  * ONE-SIDED pricing: the reward per matched order is the fixed standard value W_STD, the platform chooses the price;
    TWO-SIDED pricing: the platform chooses price and reward (same price grid, reward grid with a floor, W_STD is on it);
  * no current-period participation: period-2 reward has no effect on period-2 supply, so both S and D pay the floor there;
  * myopic S maximises period-1 profit, forward-looking D maximises period 1 + discount * best period-2 profit; ties: lowest
    reward, then lowest price.  Reported profit is the undiscounted sum (discount 1 by default)."""
import argparse
import json
import math

# ------------------------------------------------------------------------------------------- items 1-4
C_EXTRA, MARGIN, N_LOW, N_HIGH = 200.0, 10.0, 60.0, 90.0


def two_tier(demand, discount=1.0):
    """High reward keeps 90 drivers instead of 60 at extra cost 200; margin 10 per matched order in period 2."""
    low, high = min(demand, N_LOW), min(demand, N_HIGH)
    net = discount * MARGIN * (high - low) - C_EXTRA
    return dict(demand=demand, served_low=low, served_high=high, net_of_paying_more=net, advantage=max(0.0, net),
                choice="high" if net > 0 else "low")


def continuous_profit(x, demand):
    """Extra profit over x = 0 when 60 + 30 x drivers are kept at cost 200 x."""
    return MARGIN * (min(demand, N_LOW + 30.0 * x) - min(demand, N_LOW)) - C_EXTRA * x


def continuous_optimum(demand):
    x = min(1.0, max(0.0, (demand - N_LOW) / 30.0))
    return x, continuous_profit(x, demand)


def delayed_value(x, discount, delay, cost=200.0, payoff=300.0):
    """Pay cost * x now, receive payoff * x after ``delay`` minutes, per-minute discount."""
    return x * (discount ** delay * payoff - cost)


def delayed_optimum(discount, delay):
    value = delayed_value(1.0, discount, delay)
    return (1.0, value) if value > 0 else (0.0, 0.0)


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))


def choice_probability(utility, beta):
    """Binary logit on the net utility; beta = 0 is its limit (tie = one half)."""
    if beta < 0:
        raise ValueError("beta must be >= 0")
    if beta == 0:
        return 0.5 if utility == 0 else float(utility > 0)
    return sigmoid(utility / beta)


def retention_gain(theta, drivers=100, u_low=-2.0, u_high=-1.0):
    return drivers * (choice_probability(u_high, theta) - choice_probability(u_low, theta))


# ------------------------------------------------------------------------------------------- item 5
W_STD = 6.0
DEFAULT = dict(
    lam=(80.0, 120.0), n1=100.0, arrivals=0.0, a=1.0, cost=0.5,
    values=((8.0, 0.25), (11.0, 0.5), (14.0, 0.25)),              # (passenger valuation, share of the population)
    reserves=((2.0, 0.25), (3.5, 0.5), (5.0, 0.25)),              # (driver reservation income, share)
    prices=tuple(4.0 + 0.25 * k for k in range(41)),              # 4 .. 14
    rewards=tuple(3.0 + 0.25 * k for k in range(29)),             # floor 3 .. 10
)


def period(lam, n, price, reward, beta_c, market):
    """(profit, matched orders) of one period."""
    if n <= 0 or lam <= 0:
        return 0.0, 0.0
    rho = lam / n
    enter = sum(share * choice_probability(v - price - market["a"] * rho ** 2, beta_c) for v, share in market["values"])
    matched = min(lam * enter, n)
    return (price - reward - market["cost"]) * matched, matched


def next_supply(n, matched, reward, beta_p, market):
    if n <= 0:
        return market["arrivals"]
    opportunity = min(matched / n, 1.0)
    stay = sum(share * choice_probability(reward * opportunity - b, beta_p) for b, share in market["reserves"])
    return n * stay + market["arrivals"]


def solve(beta, sides, forward, discount=1.0, market=DEFAULT):
    """Backward induction over the action grid.  beta = (beta_c, beta_p); sides 1 or 2; forward False = myopic."""
    beta_c, beta_p = beta
    rewards = (W_STD,) if sides == 1 else market["rewards"]
    lam1, lam2 = market["lam"]
    cache = {}

    def second(n2):
        key = round(n2, 9)
        if key not in cache:
            best = None
            for w in rewards:
                for p in market["prices"]:
                    profit, matched = period(lam2, n2, p, w, beta_c, market)
                    if best is None or profit > best[0] + 1e-9:
                        best = (profit, p, w, matched)
            cache[key] = best
        return cache[key]

    best = None
    for w in rewards:
        for p in market["prices"]:
            profit1, matched1 = period(lam1, market["n1"], p, w, beta_c, market)
            n2 = next_supply(market["n1"], matched1, w, beta_p, market)
            objective = profit1 + (discount * second(n2)[0] if forward else 0.0)
            if best is None or objective > best["objective"] + 1e-9:
                best = dict(objective=objective, price1=p, reward1=w, orders1=matched1, profit1=profit1, supply2=n2)
    profit2, price2, reward2, orders2 = second(best["supply2"])
    best.update(price2=price2, reward2=reward2, orders2=orders2, profit2=profit2, total=best["profit1"] + profit2)
    return best


def four_cells(beta, discount=1.0, market=DEFAULT):
    """Profits of (S, D) x (beta, full rationality) x (one-, two-sided) and the derived quantities of section 5 / appendix D."""
    zero = (0.0, 0.0)
    cache = {}

    def profit(h, sides, b):
        if (h, sides, b) not in cache:
            cache[(h, sides, b)] = solve(b, sides, h == "D", discount, market)["total"]
        return cache[(h, sides, b)]

    out = {}
    for sides in (1, 2):
        B = {h: profit(h, sides, beta) - profit(h, sides, zero) for h in ("S", "D")}
        G = {name: profit("D", sides, b) - profit("S", sides, b)
             for name, b in (("beta", beta), ("fr", zero), ("passenger", (beta[0], 0.0)), ("driver", (0.0, beta[1])))}
        out[sides] = dict(profits={"{}_{}".format(h, "beta" if b == beta else "fr"): profit(h, sides, b)
                                   for h in ("S", "D") for b in (beta, zero)},
                          B=B, G=G, I=B["D"] - B["S"], I_from_G=G["beta"] - G["fr"], M=abs(B["D"]) - abs(B["S"]),
                          K=G["beta"] - G["passenger"] - G["driver"] + G["fr"])
    A = {h: {name: profit(h, 2, b) - profit(h, 1, b) for name, b in (("beta", beta), ("fr", zero))} for h in ("S", "D")}
    out["A"] = A
    out["I_two_minus_one"] = out[2]["I"] - out[1]["I"]
    out["I_two_minus_one_from_A"] = (A["D"]["beta"] - A["D"]["fr"]) - (A["S"]["beta"] - A["S"]["fr"])
    return out


def report():
    return dict(
        two_tier=[two_tier(d) for d in (40, 70, 80, 90, 120)],
        continuous={d: continuous_optimum(d) for d in (40, 70, 80, 90, 120)},
        delayed=[dict(discount=g, delay=k, value_of_paying=delayed_value(1.0, g, k), best_x=delayed_optimum(g, k)[0])
                 for g in (0.99, 0.999) for k in (30, 120, 240)],
        retention={str(theta): retention_gain(theta) for theta in (0.0, 0.5, 1.0, 2.0, 5.0)},
        four_cells={str(beta): four_cells(beta) for beta in ((0.5, 0.5), (1.0, 0.25))})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    a = ap.parse_args()
    text = json.dumps(report(), indent=1)
    if a.out:
        with open(a.out, "w") as handle:
            handle.write(text)
    print(text)


if __name__ == "__main__":
    main()
