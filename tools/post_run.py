#!/usr/bin/env python
"""Post-processing of a finished T2/T3 run (default step of queue_run.py since 2026-12-10):
  1. finished = last registry record has exit code 0 and train_log_<epochs>.csv exists   (otherwise nothing is done, exit 1)
  2. 20-CRN-test-day evaluation of the validation-selected checkpoint (tools/t2_crn.py), unless crn_test_epoch<best>.json exists
  3. export policy_best.pt and delete the full checkpoint (tools/export_policy.py)
  Exit code 0 only if the CRN file of the best epoch and policy_best.pt exist afterwards (also when it was exported by an earlier call), else 1.
  python tools/post_run.py --setting S1 --policy P2S --seed 5 [--w 0.25] | --all   (--all: every finished t2w25_* run)"""
import argparse, json, os, subprocess, sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import t2_run as R  # noqa
import t2_w25_report as W  # noqa
import export_policy as E  # noqa


def last_record(name):
    """Last registry record of a run (no duration filter: a resumed run's final segment may be short)."""
    last = None
    for l in open(W.OUT / "registry.jsonl"):
        try:
            r = json.loads(l)
        except ValueError:
            continue
        if r.get("name") == name:
            last = r
    return last


def one(setting, policy, seed, w, start="warm", market=None, epochs=int(os.environ.get("T2_EPOCHS", "100"))):
    """-> (ok, message).  ok only if the CRN file of the best epoch and policy_best.pt both exist afterwards (an already exported run, whose full checkpoint is gone, is ok)."""
    t3 = market is not None
    name = "{}_{}_{}_{}_seed{}".format(R.PFX, setting, market, policy, seed) if t3 else "t2w25_{}_{}_{}_seed{}".format(setting, policy, start, seed)
    rec = last_record(name)
    _, args = R.build(SimpleNamespace(setting=setting, policy=policy, start=start, seed=seed, epochs=epochs, passenger_model="M2", w=w, t3=t3, market=market or "M2"))
    models, results = W.folders(args)
    # finished = last registry record has exit 0 AND the final epoch's log exists (no 600 s rule: the last segment of a resumed run can be short)
    if rec is None or rec.get("exit_code") != 0 or not (results / "train_log_{}.csv".format(epochs)).exists():
        return False, "{}: not finished (registry exit {}, final log {}) -- untouched".format(
            name, None if rec is None else rec.get("exit_code"), "present" if (results / "train_log_{}.csv".format(epochs)).exists() else "missing")
    tests = Path(str(results).replace("/results/", "/tests/"))
    best = int(json.loads((results / "validation_log.json").read_text())["best_epoch"])
    crn = tests / "crn_test_epoch{}.json".format(best)
    if not crn.exists():
        rc = subprocess.run([sys.executable, str(Path(__file__).parent / "t2_crn.py"), "--setting", setting, "--policy", policy, "--start", start, "--seed", str(seed), "--w", str(w)] + (["--t3", "--market", market] if t3 else [])).returncode
        if rc or not crn.exists():
            return False, "{}: CRN evaluation failed (exit {}) -- checkpoint kept".format(name, rc)
    if (models / "policy_best.pt").exists() and not (models / "joint_checkpoint_{}.pt".format(best)).exists():
        return True, "{}: already exported (policy_best.pt present, full checkpoint gone)".format(name)
    msg = E.export(models, results, tests)
    ok = (models / "policy_best.pt").exists() and not msg.startswith("FAILED")
    return ok, "{}: {}".format(name, msg)


def report(ok, msg):
    print(("" if ok else "FAILED: ") + msg, flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting"); ap.add_argument("--policy"); ap.add_argument("--seed", type=int); ap.add_argument("--w", type=float, default=0.25)
    ap.add_argument("--t3", action="store_true"); ap.add_argument("--market", default="M2")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    oks = []
    if a.all:
        for name in sorted(W.finished()):
            _, st, pol, start, seed = name.split("_")
            oks.append(report(*one(st, pol, int(seed[4:]), a.w, start)))
        for name in sorted(W.finished(R.PFX + "_")):
            _, st, mk, pol, seed = name.split("_")
            oks.append(report(*one(st, pol, int(seed[4:]), a.w, market=mk)))
    else:
        oks.append(report(*one(a.setting, a.policy, a.seed, a.w, market=a.market if a.t3 else None)))
    sys.exit(0 if all(oks) else 1)   # any failure -> 1 (job_packer and queue_run see it)


if __name__ == "__main__":
    main()
