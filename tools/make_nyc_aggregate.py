#!/usr/bin/env python
"""Scale-gradient scenario generator: aggregate the 242-zone NYC scenario to K zones.

Clustering: agglomerative average-linkage on the symmetrised travel-time matrix tt (zones close in
minutes merge first; deterministic, unlike k-medoids with random starts) with a per-cluster demand cap,
because uncapped linkage puts about two thirds of the demand into one Manhattan cluster at K = 30.  dd is summed over the OD blocks (streamed in chunks),
td / tt are demand-weighted means over the member pairs, vp (1,365 vehicles) is unchanged.
permutation: the original maps zone z to a lattice cell (a_z, b_z) of a 16 x 10 lattice
(p0[o,d] = 16 a_o + a_d, p1[o,d] = 10 b_o + b_d; permutation2 swaps the roles of o and d);
the aggregated zones get the demand-weighted mean lattice coordinate on a lattice scaled by sqrt(K/242).

  python tools/make_nyc_aggregate.py --k 30 --out /.../scenarios/nyc_agg30
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import data_loading  # noqa: E402

SRC = ROOT.parent / "RL_pricing_baseline" / "nyc_small"
CHUNK = 720


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


SENTINEL = 10000.0   # "unreachable" entries of the original td / tt (2.5 % of the OD pairs)
CAP = 60.0           # unreachable pairs count as 60 minutes when clustering


def cluster(tt, k, zone_demand, cap_factor=3.0):
    """Demand-capped average-linkage clustering on symmetrised, capped travel time.

    Plain average linkage chains the dense Manhattan core into one cluster holding about two thirds of the
    demand at K = 30.  We therefore merge the closest pair (mean travel time over member pairs) among those whose
    merged demand stays below cap_factor / K of the total; if no pair is allowed the cap is relaxed by 20 %."""
    c = np.minimum(tt, CAP)
    dist = (c + c.T) / 2.0
    np.fill_diagonal(dist, 0.0)
    n = dist.shape[0]
    members = {i: [i] for i in range(n)}
    demand = {i: float(zone_demand[i]) + 1e-9 for i in range(n)}
    total, cap = sum(demand.values()), cap_factor / k
    while len(members) > k:
        ids = sorted(members)
        best, pair = np.inf, None
        for x, a in enumerate(ids):
            for b in ids[x + 1:]:
                if (demand[a] + demand[b]) / total > cap:
                    continue
                d = dist[np.ix_(members[a], members[b])].mean()
                if d < best:
                    best, pair = d, (a, b)
        if pair is None:
            cap *= 1.2
            continue
        a, b = pair
        members[a] += members.pop(b)
        demand[a] += demand.pop(b)
    labels = np.empty(n, dtype=int)
    for new_id, root in enumerate(sorted(members, key=lambda r: min(members[r]))):
        labels[members[root]] = new_id
    return labels


def lattice_coordinates(perm):
    n = int(round(np.sqrt(perm.shape[1])))
    idx = np.arange(n) * n + np.arange(n)
    a = perm[0][idx] // 17        # 16 a_z + a_z = 17 a_z
    b = perm[1][idx] // 11        # 10 b_z + b_z = 11 b_z
    return a.astype(float), b.astype(float)


def aggregate(k, out, src=SRC):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    td, tt, vp = (np.load(src / n) for n in ("td.npy", "tt.npy", "vp.npy"))
    n = td.shape[0]
    dd_train = data_loading.load_demand(str(src / "dd_train.npy"))
    dd_test = data_loading.load_demand(str(src / "dd_test.npy"))
    zone_demand = np.zeros((n, n))
    for a in range(0, dd_train.shape[0], CHUNK):
        zone_demand += np.asarray(dd_train[a:a + CHUNK]).sum(0)
    labels = cluster(tt, k, zone_demand.sum(0) + zone_demand.sum(1))
    onehot = np.zeros((n, k))
    onehot[np.arange(n), labels] = 1.0
    totals = {}
    for name, dd in (("dd_train", dd_train), ("dd_test", dd_test)):
        agg = np.lib.format.open_memmap(str(out / (name + ".npy")), mode="w+", dtype=np.float64,
                                        shape=(dd.shape[0], k, k))
        weight = np.zeros((n, n))
        for a in range(0, dd.shape[0], CHUNK):
            block = np.asarray(dd[a:a + CHUNK])
            weight += block.sum(0)
            agg[a:a + CHUNK] = np.matmul(onehot.T, np.matmul(block, onehot))
        agg.flush()
        totals[name] = dict(before=float(weight.sum()), after=float(np.asarray(agg).sum()))
        if name == "dd_train":
            w_train = weight
        del agg
    # demand-weighted travel matrices over member pairs (unweighted mean where a pair block has no demand)
    valid = (tt < SENTINEL - 1) & (td < SENTINEL - 1)

    def block_mean(mat):
        mat0 = np.where(valid, mat, 0.0)
        wv = w_train * valid
        num = onehot.T @ (wv * mat0) @ onehot
        den = onehot.T @ wv @ onehot
        cnt = onehot.T @ valid.astype(float) @ onehot
        plain = (onehot.T @ mat0 @ onehot) / np.where(cnt > 0, cnt, 1.0)
        out_ = np.where(den > 0, num / np.where(den > 0, den, 1.0), plain)
        return np.where(cnt > 0, out_, SENTINEL)
    td_k, tt_k = block_mean(td), block_mean(tt)
    reachable = tt_k < SENTINEL - 1
    tt_k = np.where(reachable, np.maximum(np.round(tt_k), 1.0), SENTINEL)  # original tt is integer minutes
    np.save(out / "td.npy", td_k)
    np.save(out / "tt.npy", tt_k)
    np.save(out / "vp.npy", vp)
    # permutation files
    perm = np.load(src / "permutation.npy")
    a_z, b_z = lattice_coordinates(perm)
    zone_weight = w_train.sum(0) + w_train.sum(1) + 1e-9
    A = max(int(round(16 * np.sqrt(k / n))), 2)
    B = max(int(round(10 * np.sqrt(k / n))), 2)
    ca = (onehot.T @ (zone_weight * a_z)) / (onehot.T @ zone_weight) / 16.0
    cb = (onehot.T @ (zone_weight * b_z)) / (onehot.T @ zone_weight) / 10.0
    cell_a = np.minimum((ca * A).astype(int), A - 1)
    cell_b = np.minimum((cb * B).astype(int), B - 1)
    o, d = np.meshgrid(np.arange(k), np.arange(k), indexing="ij")
    p1 = np.stack([(A * cell_a[o] + cell_a[d]).reshape(-1), (B * cell_b[o] + cell_b[d]).reshape(-1)]).astype(np.int32)
    p2 = np.stack([(A * cell_a[d] + cell_a[o]).reshape(-1), (B * cell_b[d] + cell_b[o]).reshape(-1)]).astype(np.int32)
    np.save(out / "permutation.npy", p1)
    np.save(out / "permutation2.npy", p2)
    np.save(out / "zone_map.npy", labels)
    sizes = np.bincount(labels, minlength=k)
    intra = [float(np.where(valid, tt, 0.0)[np.ix_(labels == c, labels == c)].max()) for c in range(k)]
    meta = dict(name=out.name, source=str(src), method="average-linkage agglomerative clustering on symmetrised, 60-minute-capped tt with a demand cap per cluster",
                zones=k, original_zones=int(n), vehicles=int(len(vp)), cluster_sizes=sizes.tolist(),
                max_intra_cluster_travel_minutes=max(intra),
                max_cluster_demand_share=float(max(w_train.sum(0)[labels == c].sum() + w_train.sum(1)[labels == c].sum()
                                                   for c in range(k)) / (2 * w_train.sum())),
                method_detail="demand-capped average linkage (cap factor 3/K, relaxed x1.2 when blocked)", lattice=dict(rows=A * A, cols=B * B, A=A, B=B),
                demand_totals=totals, demand_conserved=all(abs(t["before"] - t["after"]) <= 1e-6 * t["before"]
                                                           for t in totals.values()),
                td_tt_weighting="demand-weighted mean over reachable member OD pairs (dd_train totals); tt rounded to integer "
                                "minutes (>= 1); blocks without a reachable pair keep the 10000 sentinel",
                tt_share_within_15_min=float((tt_k <= 15).mean()), original_tt_share_within_15_min=float((tt <= 15).mean()),
                unreachable_share=float((~reachable).mean()), original_unreachable_share=float((~valid).mean()),
                files={f: sha(out / f) for f in ("td.npy", "tt.npy", "vp.npy", "dd_train.npy", "dd_test.npy",
                                                 "permutation.npy", "permutation2.npy", "zone_map.npy")})
    (out / "scenario.json").write_text(json.dumps(meta, indent=1))
    (out / "zone_map.json").write_text(json.dumps({int(z): int(c) for z, c in enumerate(labels)}))
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    m = aggregate(a.k, a.out)
    print(json.dumps({k: v for k, v in m.items() if k not in ("files", "cluster_sizes")}, indent=1))
