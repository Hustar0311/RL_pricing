#!/usr/bin/env python
"""Round 11: which manifest lines still need a run?  Prints / writes a new manifest with every line that is not in done.txt of the given packer state dirs.
  python platform/resubmit.py --manifest platform/manifests/t11_grid.txt [--state-root artifacts/v2_runs/packer] [--out platform/manifests/t11_grid_redo.txt]
A line is 'open' when it is in no done.txt (failed, interrupted or never started).  The packer state dir of a slice is <state-root>/<manifest stem>_<start>_<end>; for a manifest
that is run whole (NYC cards) it is <stem>_0_<n>.  Re-running a redo manifest through job_packer is safe: a run with a checkpoint resumes (--auto_resume), a finished run is skipped.
Also prints the reason of each failed line (failed.txt) so that a systematic failure is seen before it is resubmitted."""
import argparse
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True); ap.add_argument("--state-root", default=None); ap.add_argument("--out", default=None)
a = ap.parse_args()
man = Path(a.manifest)
root = Path(a.state_root) if a.state_root else Path(__file__).resolve().parents[2] / "artifacts" / "v2_runs" / "packer"
lines = [l.strip() for l in man.read_text().splitlines() if l.strip() and not l.lstrip().startswith("#")]
done, failed = set(), {}
for d in root.glob(man.stem + "_*"):
    if (d / "done.txt").exists():
        done |= set((d / "done.txt").read_text().splitlines())
    if (d / "failed.txt").exists():
        for l in (d / "failed.txt").read_text().splitlines():
            k = l.split("\t")[0]
            failed[k] = l
open_ = [l for l in lines if " ".join(l.split()) not in done]
print("%d lines, %d done, %d open (%d with a failed.txt record)" % (len(lines), len(lines) - len(open_), len(open_), sum(1 for l in open_ if l in failed)))
for l in open_:
    print(("FAILED  " + failed[l]) if l in failed else "OPEN    " + l)
if a.out:
    Path(a.out).write_text("".join(l + "\n" for l in open_))
    print("wrote", a.out)
