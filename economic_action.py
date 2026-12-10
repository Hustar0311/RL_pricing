"""Economic controls shared by the policy, simulator and export contracts."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EconomicAction:
    price: np.ndarray
    compensation: np.ndarray
    share: np.ndarray = None  # driver share s_j of the passenger payment (share mode only)


DELTA = 0.75  # legacy driver share; compensation multiplier q = s * p / DELTA
SHARE_POLICIES = ("P0", "P1", "P1.5", "P2")  # P0: s = 0.75, the network outputs prices only


@dataclass(frozen=True)
class ActionSpec:
    num_zone: int
    mode: str = "price_only"
    compensation_min: float = 0.5
    compensation_max: float = 2.0
    # --- V2 share mode (P1 / P1.5 / P2); ignored unless mode == "share" ---
    share_policy: str = "P2"
    share_groups: tuple = None      # zone -> group index (length num_zone); P1.5 forces one group
    share_min: float = 0.05
    share_max: float = 1.2
    price_center: tuple = None      # p* (scalar or per zone) for the residual form
    share_center: tuple = None      # s* (scalar or per zone) for the residual form
    center_periods: int = 1         # round 7 T2b: >1 = centres differ by period of the day, price_center/share_center are (P, num_zone) nested tuples
    day_minutes: int = 1440
    share_residual_clip: float = 0.0  # round 7: |share - centre| <= clip in the residual form (0 = off, default)

    def __post_init__(self):
        if self.mode not in {"price_only", "joint", "share"}:
            raise ValueError("action_mode must be price_only, joint or share")
        if self.mode == "share":
            if self.share_policy not in SHARE_POLICIES:
                raise ValueError("share_policy must be one of {}".format(SHARE_POLICIES))
            if not (0 < self.share_min < self.share_max):
                raise ValueError("share bounds must satisfy 0 < share_min < share_max")
            if self.share_groups is not None and len(self.share_groups) != self.num_zone:
                raise ValueError("share_groups must have one entry per zone")
            if (self.price_center is None) != (self.share_center is None):
                raise ValueError("residual start needs both price_center and share_center")
        if self.num_zone <= 0:
            raise ValueError("num_zone must be positive")
        if not (np.isfinite(self.compensation_min) and np.isfinite(self.compensation_max)
                and 0 < self.compensation_min < self.compensation_max):
            raise ValueError("compensation bounds must be finite and 0 < min < max")

    # ------------------------------------------------------------------ share mode helpers
    @property
    def residual(self):
        return self.price_center is not None

    @property
    def group_map(self):
        if self.share_policy != "P2":
            return np.zeros(self.num_zone, dtype=int)  # P0 / P1 / P1.5: one global level
        if self.share_groups is None:
            return np.arange(self.num_zone)
        _, dense = np.unique(np.asarray(self.share_groups, dtype=int), return_inverse=True)
        return dense.astype(int)

    @property
    def n_groups(self):
        return int(self.group_map.max()) + 1

    @property
    def share_actor_dim(self):
        """Network outputs after the N price outputs: 1 + K for P1.5 / P2, none for P1 (kappa is a scalar parameter)."""
        if self.mode != "share" or self.share_policy in ("P0", "P1"):
            return 0
        return 1 + self.n_groups

    @property
    def actor_dimension(self):
        return self.num_zone + self.share_actor_dim

    @property
    def dimension(self):
        if self.mode == "share":
            return self.actor_dimension + (1 if self.share_policy == "P1" else 0)
        return self.num_zone * (2 if self.mode == "joint" else 1)

    def _center(self, value, t=None):
        arr = np.asarray(value, dtype=float)
        if self.center_periods > 1:
            if t is None:
                raise ValueError("period-dependent centres need the time step t in decode(..., t=)")
            k = min(int((int(t) % self.day_minutes) * self.center_periods // self.day_minutes), self.center_periods - 1)
            arr = arr[k]
        return np.broadcast_to(arr, (self.num_zone,))

    def _center_meta(self, value):
        if self.center_periods > 1:
            return [[float(x) for x in np.broadcast_to(row, (self.num_zone,))] for row in np.asarray(value, dtype=float)]
        return [float(x) for x in self._center(value)]

    def _decode_share(self, value, t=None):
        n, R = self.num_zone, self.share_max - self.share_min
        to_share = lambda v: self.share_min + (v + 1.0) * 0.5 * R
        if self.share_policy == "P0":
            return np.full(n, DELTA)
        if self.share_policy == "P1":
            share = np.full(n, to_share(value[n]))
            return np.clip(share, self.share_min, self.share_max)
        v0, offsets = value[n], value[n + 1:]
        spread = R * offsets[self.group_map]
        if self.residual:
            delta = R * v0 + spread
            if self.share_residual_clip > 0:
                delta = np.clip(delta, -self.share_residual_clip, self.share_residual_clip)
            share = self._center(self.share_center, t) + delta
        else:
            share = to_share(v0) + spread
        return np.clip(share, self.share_min, self.share_max)

    def decode(self, normalized, t=None):
        value = np.asarray(normalized, dtype=float).reshape(-1)
        if value.size != self.dimension or not np.all(np.isfinite(value)):
            raise ValueError("invalid normalized action shape or non-finite action")
        value = np.clip(value, -1.0, 1.0)
        if self.mode == "share":
            xi = value[:self.num_zone]
            if self.residual:
                # p = 3 ** clip(xi* + dxi, -1, 1), dxi = 2 * v in (-2, 2)
                xi = np.clip(np.log(self._center(self.price_center, t)) / np.log(3.0) + 2.0 * xi, -1.0, 1.0)
            price = np.power(3.0, xi)
            share = self._decode_share(value, t)
            return EconomicAction(price, price * (share / DELTA), share)  # s = 0.75 gives q = p bitwise
        price = np.power(3.0, value[:self.num_zone])
        if self.mode == "joint":
            compensation = np.exp(np.log(self.compensation_min)
                + (value[self.num_zone:] + 1.0) * 0.5
                * (np.log(self.compensation_max) - np.log(self.compensation_min)))
        else:
            compensation = price.copy()
        return EconomicAction(price, compensation)

    def metadata(self):
        if self.mode == "share":
            return {
                "version": 1, "state_version": 3, "mode": "share", "num_zone": self.num_zone,
                "dimension": self.dimension, "actor_dimension": self.actor_dimension,
                "layout": ["price"] + {"P0": [], "P1": ["kappa"]}.get(self.share_policy, ["share_level", "group_offsets"]),
                "share_policy": self.share_policy, "n_groups": self.n_groups,
                "group_map": [int(g) for g in self.group_map],
                "price_bounds": [1.0 / 3.0, 3.0], "share_bounds": [self.share_min, self.share_max],
                "residual": self.residual,
                **({"share_residual_clip": float(self.share_residual_clip)} if self.share_residual_clip > 0 else {}),
                "price_center": None if not self.residual else self._center_meta(self.price_center),
                "share_center": None if not self.residual else self._center_meta(self.share_center),
                **({"center_periods": self.center_periods} if self.center_periods > 1 else {}),
                "transform": "logarithmic_price_linear_share", "lock_time": "request",
                "region": "passenger_origin", "compensation_multiplier": "share * price / 0.75",
                "driver_income_signal": "order_compensation_divided_by_delta",
                "driver_income_unit": "legacy_reservation_wage_proxy",
            }
        return {
            "version": 1, "state_version": 2 if self.mode == "joint" else 0,
            "mode": self.mode, "num_zone": self.num_zone,
            "dimension": self.dimension,
            "layout": ["price", "compensation"] if self.mode == "joint" else ["price"],
            "price_bounds": [1.0 / 3.0, 3.0],
            "compensation_bounds": [self.compensation_min, self.compensation_max]
                if self.mode == "joint" else [1.0 / 3.0, 3.0],
            "transform": "logarithmic", "lock_time": "request",
            "region": "passenger_origin",
            "driver_income_signal": "order_compensation_divided_by_delta"
                if self.mode == "joint" else "passenger_revenue",
            "driver_income_unit": "legacy_reservation_wage_proxy",
        }


def validate_control(value, num_zone, name):
    value = np.asarray(value, dtype=float)
    if value.shape != (num_zone,) or not np.all(np.isfinite(value)) or np.any(value <= 0):
        raise ValueError("{} must be a positive finite vector of length {}".format(name, num_zone))
    return value.copy()
