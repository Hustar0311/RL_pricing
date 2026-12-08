#!/usr/bin/env python
"""Round 7: materialise the NYC-derived supply-constrained scenario (demand x m, reserve incomes vp x c) as a data folder for training.
  python tools/make_nyc_sb.py --base ../RL_pricing_baseline/nyc_small --m 2 --c 2.7205 --out ../scenarios/nyc242_sb [--minutes 2880]
--minutes N writes only the first N minutes of dd_train / dd_test (smoke); 0 = full length.  td / tt / permutation files are copied.
The calibrated (m, c, kappa_mean) are in configs/driver_model_v2e_draft.json (scenarios nyc242_sb, nyc30_sb); the original NYC folders are not touched.
"""
import argparse
import shutil
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--m", type=float, required=True)
    ap.add_argument("--c", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=int, default=0)
    a = ap.parse_args()
    base, out = Path(a.base), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("td.npy", "tt.npy", "permutation.npy", "permutation2.npy"):
        shutil.copy2(base / name, out / name)
    np.save(out / "vp.npy", np.load(base / "vp.npy") * a.c)
    for name in ("dd_train.npy", "dd_test.npy"):
        src = np.load(base / name, mmap_mode="r")
        n = src.shape[0] if a.minutes <= 0 else min(a.minutes, src.shape[0])
        dst = np.lib.format.open_memmap(out / name, mode="w+", dtype=src.dtype, shape=(n,) + src.shape[1:])
        for i in range(0, n, 720):
            dst[i:i + 720] = np.asarray(src[i:min(i + 720, n)]) * a.m
        dst.flush()
        print(name, dst.shape, flush=True)
    (out / "scenario.json").write_text('{"derived_from": "%s", "m": %g, "c": %g, "minutes": %d}\n' % (base.name, a.m, a.c, a.minutes))


if __name__ == "__main__":
    main()
