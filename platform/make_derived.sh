#!/bin/bash
# Build the NYC-derived supply-constrained scenario (demand x 2, reserve incomes x c) from the transferred nyc_small data: 2880 minutes, ~2.6 GB (same as the local copy; the sha256 must match) written to scenarios/nyc242_sb.
# Usage: bash RL_pricing_modified/platform/make_derived.sh <ROOT>
set -euo pipefail
ROOT="${1:?usage: make_derived.sh <ROOT>}"
cd "$ROOT/RL_pricing_modified"
source "$ROOT/miniconda3/bin/activate" rlp
python tools/make_nyc_sb.py --base ../RL_pricing_baseline/nyc_small --m 2 --c 2.720471 --minutes 2880 --out ../scenarios/nyc242_sb
python - <<'PY'
import numpy as np
dd = np.load("../scenarios/nyc242_sb/dd_train.npy", mmap_mode="r")
per_origin = np.asarray(dd[:1440]).sum(axis=(0, 2))
np.save("../scenarios/nyc242_sb/groups_k4.npy", (per_origin.argsort().argsort() * 4 // len(per_origin)).astype(int))   # K = 4 demand quartiles (the grid uses 2 x 2 blocks)
print("groups written")
PY
