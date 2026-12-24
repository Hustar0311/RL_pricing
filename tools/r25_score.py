#!/usr/bin/env python
"""Round 25: after job_packer (which scores only the validation-selected epoch), score the other checkpoints the plan reports:
the best validated epoch > 0 and the last epoch.  The environment must be the one of the training run (T2_PFX, T2_EXTRA, ...).
  python tools/r25_score.py --seed 1 [--n_epochs 100]
Exit 0 only if every reported epoch (selected, best non-zero, last) has a crn_test file with 20 finite profits."""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "platform"))
import verify_t3  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n_epochs", type=int, default=100)
    a = ap.parse_args()
    name, _, results, tests = verify_t3.run_paths(ROOT, ["t3", "S1", "M2", "P1.5SC", str(a.seed)])
    log = json.loads((results / "validation_log.json").read_text())
    trained = [r for r in log["history"] if r["epoch"] > 0]
    epochs = {int(log["best_epoch"]), a.n_epochs}
    if trained:
        epochs.add(int(max(trained, key=lambda r: r["validation_profit"])["epoch"]))
    todo = sorted(e for e in epochs if e > 0 and not (tests / "crn_test_epoch{}.json".format(e)).exists())
    if todo:
        subprocess.run([sys.executable, str(ROOT / "tools" / "t2_crn.py"), "--setting", "S1", "--policy", "P1.5SC", "--start", "warm",
                        "--seed", str(a.seed), "--w", "0.25", "--t3", "--market", "M2", "--n_epochs", str(a.n_epochs),
                        "--epochs"] + [str(e) for e in todo])
    bad = []
    for e in sorted(epochs):
        path = tests / "crn_test_epoch{}.json".format(e)
        profits = json.loads(path.read_text())["profits"] if path.exists() else []
        if len(profits) != 20 or not all(math.isfinite(x) for x in profits):
            bad.append(e)
        else:
            print(name, "epoch", e, "test profit %.1f" % (sum(profits) / 20))
    if bad:
        sys.exit("{}: no usable crn_test file for epochs {}".format(name, bad))


if __name__ == "__main__":
    main()
