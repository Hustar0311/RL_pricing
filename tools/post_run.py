#!/usr/bin/env python
"""Post-processing of a finished T2/T3 run (default step of queue_run.py since 2026-12-10):
  1. registry exit code must be 0                       (otherwise nothing is done)
  2. 20-CRN-test-day evaluation of the validation-selected checkpoint (tools/t2_crn.py), unless crn_test_epoch<best>.json exists
  3. export policy_best.pt and delete the full checkpoint (tools/export_policy.py)
  python tools/post_run.py --setting S1 --policy P2S --seed 5 [--w 0.25] | --all   (--all: every finished t2w25_* run)"""
import argparse, json, subprocess, sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import t2_run as R  # noqa
import t2_w25_report as W  # noqa
import export_policy as E  # noqa


def one(setting, policy, seed, w, start="warm", market=None):
    t3 = market is not None
    name = "t3_{}_{}_{}_seed{}".format(setting, market, policy, seed) if t3 else "t2w25_{}_{}_{}_seed{}".format(setting, policy, start, seed)
    reg = W.finished("t3_" if t3 else "t2w25_")
    if name not in reg:
        return "{}: not finished with exit 0 -- untouched".format(name)
    _, args = R.build(SimpleNamespace(setting=setting, policy=policy, start=start, seed=seed, epochs=100, passenger_model="M2", w=w, t3=t3, market=market or "M2"))
    models, results = W.folders(args)
    tests = Path(str(results).replace("/results/", "/tests/"))
    best = int(json.loads((results / "validation_log.json").read_text())["best_epoch"])
    if not (tests / "crn_test_epoch{}.json".format(best)).exists():
        rc = subprocess.run([sys.executable, str(Path(__file__).parent / "t2_crn.py"), "--setting", setting, "--policy", policy, "--start", start, "--seed", str(seed), "--w", str(w)] + (["--t3", "--market", market] if t3 else [])).returncode
        if rc:
            return "{}: CRN evaluation failed (exit {}) -- checkpoint kept".format(name, rc)
    return "{}: {}".format(name, E.export(models, results, tests))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting"); ap.add_argument("--policy"); ap.add_argument("--seed", type=int); ap.add_argument("--w", type=float, default=0.25)
    ap.add_argument("--t3", action="store_true"); ap.add_argument("--market", default="M2")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    if a.all:
        for name in sorted(W.finished()):
            _, st, pol, start, seed = name.split("_")
            print(one(st, pol, int(seed[4:]), a.w, start), flush=True)
        for name in sorted(W.finished("t3_")):
            _, st, mk, pol, seed = name.split("_")
            print(one(st, pol, int(seed[4:]), a.w, market=mk), flush=True)
    else:
        print(one(a.setting, a.policy, a.seed, a.w, market=a.market if a.t3 else None), flush=True)


if __name__ == "__main__":
    main()
