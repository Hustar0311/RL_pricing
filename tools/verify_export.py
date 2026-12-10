#!/usr/bin/env python
"""Verify policy_best.pt: re-score the 20 CRN test days with the full checkpoint temporarily moved away and compare with the earlier result bit for bit.
  python tools/verify_export.py --setting S1 --policy P2S --seed 5 --w 0.25
Mismatch -> the full checkpoint is moved back and nothing is deleted.  Match -> the full checkpoint is deleted (manifest first)."""
import argparse, json, shutil, subprocess, sys, time
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import t2_run as R  # noqa
import t2_w25_report as W  # noqa
import export_policy as E  # noqa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True); ap.add_argument("--policy", required=True); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--w", type=float, default=0.25)
    a = ap.parse_args()
    _, args = R.build(SimpleNamespace(setting=a.setting, policy=a.policy, start="warm", seed=a.seed, epochs=100, passenger_model="M2", w=a.w))
    models, results = W.folders(args)
    tests = Path(str(results).replace("/results/", "/tests/"))
    best = int(json.loads((results / "validation_log.json").read_text())["best_epoch"])
    crn = tests / "crn_test_epoch{}.json".format(best)
    full, hold = models / "joint_checkpoint_{}.pt".format(best), models / "joint_checkpoint_{}.pt.hold".format(best)
    assert (models / "policy_best.pt").exists() and full.exists() and crn.exists()
    old = json.loads(crn.read_text()); shutil.copy(crn, str(crn) + ".before")
    full.rename(hold)
    try:
        rc = subprocess.run([sys.executable, str(Path(__file__).parent / "t2_crn.py"), "--setting", a.setting, "--policy", a.policy, "--start", "warm", "--seed", str(a.seed), "--w", str(a.w)]).returncode
        new = json.loads(crn.read_text()) if rc == 0 else None
    finally:
        pass
    same = new is not None and old == new
    print("old==new (all fields, exact):", same, "| profits identical:", new is not None and old["profits"] == new["profits"])
    if same:
        with open(E.MANIFEST, "a") as f:
            f.write("# {} verify_export: full checkpoint deleted after bitwise-identical CRN re-evaluation from policy_best.pt\n{}\t{}\n".format(time.strftime("%F %T"), hold.stat().st_size, full))
        hold.unlink()
        Path(str(crn) + ".before").unlink()
    else:
        hold.rename(full)
        print("MISMATCH: full checkpoint restored; old/new kept as", crn, "and .before")


if __name__ == "__main__":
    main()
