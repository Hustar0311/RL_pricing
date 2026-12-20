#!/usr/bin/env python
"""Round 7 task 2: score a finished T2 run's checkpoint on the 20 CRN test days (seeds 201-220, same days / protocol as the T1 static references).
  python tools/t2_crn.py --setting S1 --policy P2 --start warm --seed 5 [--epochs 0 1 ...]   (0 = validation-selected, other = explicit epoch)
Writes crn_test_epoch<N>.json into the run's tests/ folder and prints the mean profit.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t2_run as R  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True)
    ap.add_argument("--policy", required=True, choices=list(R.VARIANTS))
    ap.add_argument("--start", required=True, choices=["cold", "warm"])
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--epochs", type=int, nargs="+", default=[0])
    ap.add_argument("--n_epochs", type=int, default=100)
    ap.add_argument("--w", type=float, default=1.0)
    ap.add_argument("--t3", action="store_true"); ap.add_argument("--market", default="M2")
    ap.add_argument("--extra", default="", help="round 11: extra main.py arguments for the scoring run, e.g. \"--eval_tag discA --eval_override income_window=1\"")
    a = ap.parse_args()
    name, args = R.build(SimpleNamespace(setting=a.setting, policy=a.policy, start=a.start, seed=a.seed, epochs=a.n_epochs, passenger_model="M2", w=a.w, t3=a.t3, market=a.market))
    args = ["test" if x == "train" else x for x in args]
    env = dict(os.environ, OMP_NUM_THREADS=os.environ.get("T2_OMP", "2"), MKL_NUM_THREADS=os.environ.get("T2_OMP", "2"), TMPDIR=str(R.WORK / "tmp"))
    failed = []
    for ep in a.epochs:
        cmd = [sys.executable, str(R.ROOT / "main.py")] + args + ["--crn_test", "--eval_epoch", str(ep), "--eval_checkpoint", "best"] + __import__("shlex").split(a.extra)
        rc = subprocess.run(cmd, cwd=str(R.ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        print(name, "epoch", ep, "exit", rc.returncode, rc.stderr.decode()[-300:] if rc.returncode else "")
        if os.environ.get("T2_CRN_VERBOSE"):   # round 19: show what main.py printed (a quiet exit 0 without a crn_test file was seen)
            print("  stdout tail:", rc.stdout.decode()[-600:].replace("\n", " | "), "\n  stderr tail:", rc.stderr.decode()[-600:].replace("\n", " | "))
            print("  command:", " ".join(cmd[-8:]))
        if rc.returncode:
            failed.append(ep)
    if failed:
        sys.exit(1)   # evaluation of at least one epoch failed


if __name__ == "__main__":
    main()
