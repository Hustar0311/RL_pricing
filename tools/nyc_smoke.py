#!/usr/bin/env python
"""Round 7 task 4: NYC smoke runs (CPU, truncated epoch) with stage timing (cProfile) and peak memory.
  python tools/nyc_smoke.py --case nyc30_p0|nyc242_p0|nyc242sb_p15|nyc242sb_p2k [--minutes 2880]
sd_v2e preset (configs/driver_model_v2e_draft.json), passenger M2, gamma 0.1; P0 = price only at s = 0.75, no warm start (timing only).
Output: artifacts/v2_runs/nyc_smoke/<case>.{log,prof,json}
"""
import argparse
import json
import os
import pstats
import resource
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent
OUT = WORK / "artifacts" / "v2_runs" / "nyc_smoke"
PRESET = ROOT / "configs" / "driver_model_v2e_draft.json"
CASES = {"nyc30_p0": ("../scenarios/nyc_agg30/", "nyc30", "P0"), "nyc242_p0": ("../RL_pricing_baseline/nyc_small/", "nyc242", "P0"),
         "nyc30sb_p15": ("../scenarios/nyc30_sb/", "nyc30_sb", "P1.5"), "nyc30sb_p2k": ("../scenarios/nyc30_sb/", "nyc30_sb", "P2K"),
         "nyc242sb_p15": ("../scenarios/nyc242_sb/", "nyc242_sb", "P1.5"), "nyc242sb_p2k": ("../scenarios/nyc242_sb/", "nyc242_sb", "P2K")}


def groups(folder, k=4):
    import numpy as np
    dd = np.load(Path(ROOT / folder) / "dd_train.npy", mmap_mode="r")
    per_origin = np.asarray(dd[:1440]).sum(axis=(0, 2))
    g = (per_origin.argsort().argsort() * k // len(per_origin)).astype(int)
    path = OUT / "groups_{}_k{}.npy".format(Path(folder).name, k)
    import numpy as np  # noqa
    np.save(path, g)
    return path


def build(case, minutes, epochs, device, seed=5, compensation=None):
    folder, scenario, policy = CASES[case]
    args = ["--pricing_alg", "TD3_CNN", "-m", "train", "--n_epochs", str(epochs), "--seed", str(seed), "-sa", "Gaussian", "-pd", "0", "-pe", "0", "-ac",
            "--action_mode", "share", "--passenger_model", "M2", "--passenger_wait_sensitivity", "0.1", "--income_window", "30",
            "--loss_aversion", "1.0", "--share_period", "30", "--keep_checkpoints", "1", "--batch_size", "32", "--device", device,
            "--run_class", "smoke", "--allow_draft_driver_params", "--disable_process_audit", "-d", folder, "-n", "smoke_" + case,
            "--driver_preset", "sd_v2e", "--driver_preset_json", str(PRESET), "--driver_preset_scenario", scenario]
    if minutes:
        args += ["--train_minutes", str(minutes)]
    args += ["--share_policy", "P2" if policy == "P2K" else policy]
    if policy == "P2K":
        OUT.mkdir(parents=True, exist_ok=True)
        args += ["--share_groups", str(groups(folder))]
    return args


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True, choices=list(CASES))
    ap.add_argument("--minutes", type=int, default=2880)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    args = build(a.case, a.minutes, a.epochs, a.device)
    env = dict(os.environ, OMP_NUM_THREADS=os.environ.get("SMOKE_OMP", "4"), MKL_NUM_THREADS=os.environ.get("SMOKE_OMP", "4"), TMPDIR=str(WORK / "tmp"))
    prof = OUT / "{}.prof".format(a.case)
    cmd = [sys.executable, "-m", "cProfile", "-o", str(prof), str(ROOT / "main.py")] + args
    t0 = time.time()
    with open(OUT / "{}.log".format(a.case), "w") as log:
        rc = subprocess.run(cmd, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT, env=env).returncode
    wall = time.time() - t0
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0
    stages = {}
    if prof.exists():
        st = pstats.Stats(str(prof))
        pick = {"simulation step": "sim.py:", "update_policy": "update_policy", "matching": "batch_matching", "observe": "observe", "env step total": "step"}
        for name, key in pick.items():
            tot = 0.0
            for (fn, line, func), (cc, nc, tt, ct, callers) in st.stats.items():
                if func == key or (key.endswith(":") and False):
                    pass
            stages[name] = None
        by = {}
        for (fn, line, func), (cc, nc, tt, ct, callers) in st.stats.items():
            by.setdefault(func, []).append((fn.split("/")[-1], ct, nc))
        for func in ("step", "update_policy", "batch_matching", "observe", "update_action", "_advance", "push", "sample", "matching"):
            if func in by:
                stages[func] = sorted(by[func], key=lambda x: -x[1])[0][1:]
    res = dict(case=a.case, minutes=a.minutes, epochs=a.epochs, exit_code=rc, wall_seconds=wall, peak_rss_mb_children=peak, cumulative_seconds_calls=stages, args=args)
    (OUT / "{}.json".format(a.case)).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "args"}, indent=1))


if __name__ == "__main__":
    main()
