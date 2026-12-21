#!/usr/bin/env python3
"""Round 20: READ-ONLY inventory of the platform files (run ON the platform, login node is fine; stdlib only).
  python3 platform/inventory_r20.py --out $RLP_ROOT/tmp/inventory_r20.tsv [--hash_max_mb 300]
Walks $RLP_ROOT (default ~/rlp) and writes one TSV row per file: relpath-from-$RLP_ROOT <TAB> size <TAB> mtime(epoch) <TAB> sha256-or-'-'.   Files of $HOME outside $RLP_ROOT
(job *.out / *.err, depth <= 3, and the jsub scripts) are written as '~/<relpath>'.  sha256 only for files <= --hash_max_mb (default 300 MB), so full checkpoints (up to 57 GB) are listed by size only.
Pruned (not listed, only counted in the summary): miniconda3, scenarios, RL_pricing_baseline, .git, __pycache__, tmp/up* (upload copies, listed as one row per directory with its total size).
Deletes / writes nothing except --out and --out.summary.txt."""
import argparse, hashlib, os, sys, time

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--hash_max_mb", type=int, default=300)
a = ap.parse_args()
root = os.environ.get("RLP_ROOT", os.path.expanduser("~/rlp")); home = os.path.expanduser("~")
PRUNE = {"miniconda3", "scenarios", "RL_pricing_baseline", ".git", "__pycache__"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def dsize(d):
    t = 0
    for r, _, fs in os.walk(d):
        for f in fs:
            try:
                t += os.lstat(os.path.join(r, f)).st_size
            except OSError:
                pass
    return t


rows, pruned = [], []
def add(path, rel):
    try:
        st = os.lstat(path)
    except OSError:
        return
    if not os.path.isfile(path) or os.path.islink(path):
        return
    h = sha(path) if st.st_size <= a.hash_max_mb << 20 else "-"
    rows.append((rel, st.st_size, int(st.st_mtime), h))


for r, ds, fs in os.walk(root):
    rel = os.path.relpath(r, root)
    keep = []
    for d in ds:
        full, relp = os.path.join(r, d), os.path.normpath(os.path.join(rel, d))
        if d in PRUNE or (relp.startswith("tmp" + os.sep + "up") and os.path.dirname(relp) == "tmp"):
            pruned.append((relp, dsize(full)))
        else:
            keep.append(d)
    ds[:] = keep
    for f in fs:
        add(os.path.join(r, f), os.path.normpath(os.path.join(rel, f)))
for r, ds, fs in os.walk(home):   # job logs and scripts directly in $HOME (depth <= 3), outside $RLP_ROOT and the conda tree
    if os.path.abspath(r).startswith(os.path.abspath(root)) or os.path.relpath(r, home).count(os.sep) >= 3:
        ds[:] = []; continue
    ds[:] = [d for d in ds if not d.startswith(".") and d not in PRUNE]
    for f in fs:
        if f.endswith((".out", ".err", ".jsub", ".sh", ".txt", ".log")):
            add(os.path.join(r, f), "~/" + os.path.normpath(os.path.join(os.path.relpath(r, home), f)))
with open(a.out, "w") as o:
    for t in sorted(rows):
        o.write("%s\t%d\t%d\t%s\n" % t)
    for rel, s in sorted(pruned):
        o.write("%s/\t%d\t0\tDIR\n" % (rel, s))
with open(a.out + ".summary.txt", "w") as o:
    o.write("date %s | root %s | files %d | total %.2f GB | hashed %d\n" % (time.strftime("%F %T"), root, len(rows), sum(r[1] for r in rows) / 1e9, sum(r[3] != "-" for r in rows)))
    for rel, s in sorted(pruned, key=lambda t: -t[1])[:30]:
        o.write("pruned %-40s %.2f GB\n" % (rel, s / 1e9))
print(open(a.out + ".summary.txt").read())
