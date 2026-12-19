#!/usr/bin/env python
"""Read-only verification of T3 manifest lines, by evidence (never by done.txt).
  python verify_t3.py [--root <RL_pricing_modified>] [--manifest <file>] [--start 0 --end 123] [--only <run name>...] [--tsv]
Per `t3 <setting> <market> <policy> <seed>` line:
  1. last record of this run in the T3 registry (<root>/../artifacts/v2_runs/t2/registry.jsonl): exit_code == 0   (seconds <= 600 is only a note)
  2. results/.../train_log_100.csv exists and has exactly 100 data rows
  3. validation_log.json: best_epoch occurs in history
  4. tests/.../crn_test_epoch<best>.json exists, epoch == best, 20 finite profits
  5. policy_best.pt exported (if not: whether joint_checkpoint_<best>.pt is still there)
Status OK / INCOMPLETE (training log shorter than 100 epochs: still running or crashed; newest checkpoint is shown) / FAIL.
A line that is in some artifacts/v2_runs/packer/*/done.txt but is not OK is FALSE_DONE (exit code 1).
Nothing is written: no files, no directories, no bytecode.  Run-folder paths come from `main.py ... --dry_run`, which exits before it creates folders;
t2_run.group_file() (which would save a .npy) is replaced.  check_line() is importable (platform/job_packer.py uses it)."""
import argparse, csv, importlib.util, json, math, os, re, subprocess, sys
from pathlib import Path

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

_MODS = {}


def _t2_run(root):
    """Import <root>/tools/t2_run.py (once per root) with group_file() made side-effect free."""
    root = Path(root).resolve()
    if root not in _MODS:
        spec = importlib.util.spec_from_file_location("t2_run_ro_%d" % len(_MODS), str(root / "tools" / "t2_run.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.group_file = lambda setting, k=4: mod.OUT / "groups_{}_block2x2.npy".format(setting)   # path only, nothing is saved
        _MODS[root] = mod
    return _MODS[root]


def registry(root):
    """Last registry record per run name (all records, no filtering)."""
    p = Path(root).resolve().parent / "artifacts" / "v2_runs" / "t2" / "registry.jsonl"
    last = {}
    if p.exists():
        for l in p.read_text().splitlines():
            try:
                r = json.loads(l)
            except ValueError:
                continue
            last[r.get("name")] = r
    return last


def done_keys(root):
    keys = set()
    for f in (Path(root).resolve().parent / "artifacts" / "v2_runs" / "packer").glob("*/done.txt"):
        keys.update(l.strip() for l in f.read_text().splitlines() if l.strip())
    return keys


def run_paths(root, ln):
    """(name, models dir, results dir, tests dir) of a t3 manifest line, all absolute."""
    from types import SimpleNamespace
    root = Path(root).resolve()
    R = _t2_run(root)
    _, st, mk, pol, seed = ln
    name, args = R.build(SimpleNamespace(setting=st, policy=pol, start="warm", seed=int(seed), epochs=int(os.environ.get("T2_EPOCHS", "100")), passenger_model="M2", w=0.25, t3=True, market=mk))
    out = subprocess.run([sys.executable, str(root / "main.py")] + args + ["--dry_run"], cwd=str(root), capture_output=True, text=True,
                         env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    try:
        p = json.loads(out.stdout[out.stdout.index("{"):])["paths"]
    except ValueError:
        raise RuntimeError("dry_run failed for %s: %s" % (name, (out.stderr or out.stdout)[-300:]))
    models, results = root / p["models"], root / p["results"]
    tests = root / p["results"].replace("/results/", "/tests/", 1)   # mapping of post_run, applied to the RELATIVE path (an absolute root may itself contain /results/)
    return name, models, results, tests


def _newest(models):
    ks = [int(m.group(1)) for q in models.glob("joint_checkpoint_*.pt") for m in [re.search(r"_(\d+)\.pt$", q.name)] if m] if models.exists() else []
    return max(ks) if ks else None


def check_line(root, ln, reg=None, epochs=int(os.environ.get("T2_EPOCHS", "100"))):
    """Evidence check of one `t3 ...` line -> dict(name, status in OK/INCOMPLETE/FAIL, problems [str], notes [str], latest_checkpoint, best_epoch)."""
    root = Path(root).resolve()
    reg = registry(root) if reg is None else reg
    res = dict(line=" ".join(ln), name=None, status="FAIL", problems=[], notes=[], latest_checkpoint=None, best_epoch=None)
    try:
        name, models, results, tests = run_paths(root, ln)
    except Exception as e:   # noqa: BLE001
        res["problems"].append(str(e)); return res
    res["name"] = name
    P, N = res["problems"], res["notes"]
    res["latest_checkpoint"] = _newest(models)
    rec = reg.get(name)
    if rec is None:
        P.append("no registry record")
    else:
        if rec.get("exit_code") != 0:
            P.append("registry exit_code=%s" % rec.get("exit_code"))
        if rec.get("seconds", 1e9) <= 600:
            N.append("last registry segment only %.0f s (resumed run)" % rec["seconds"])
    log = results / "train_log_{}.csv".format(epochs)
    if not log.exists():
        n_logs = len(list(results.glob("train_log_*.csv"))) if results.exists() else 0
        res["status"] = "INCOMPLETE"
        N.append("train_log_%d.csv missing (%d epoch logs, newest checkpoint %s)" % (epochs, n_logs, res["latest_checkpoint"]))
        return res
    try:
        with open(log, newline="") as f:
            rows = sum(1 for _ in csv.reader(f)) - 1
    except OSError as e:
        rows = -1; P.append("train log unreadable: %s" % e)
    if rows != epochs:
        P.append("train_log_%d.csv has %d data rows" % (epochs, rows))
    best = None
    try:
        v = json.loads((results / "validation_log.json").read_text())
        best = int(v["best_epoch"]); res["best_epoch"] = best
        if best not in [int(h["epoch"]) for h in v.get("history", [])]:
            P.append("best_epoch %d not in validation history" % best)
    except (OSError, ValueError, KeyError) as e:
        P.append("validation_log.json unusable: %r" % e)
    if best is not None:
        crn = tests / "crn_test_epoch{}.json".format(best)
        try:
            c = json.loads(crn.read_text())
            pr = c.get("profits", [])
            if int(c.get("epoch", -1)) != best:
                P.append("CRN file epoch %s != best %d" % (c.get("epoch"), best))
            need = 10 if ln[1] in ("N30", "N242", "O242") else 20   # NYC static references use 10 test days
            if len(pr) != need or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in pr):
                P.append("CRN file has %d profits (need %d finite)" % (len(pr), need))
        except (OSError, ValueError):
            P.append("CRN test file missing or unreadable: %s" % crn.name)
        if not (models / "policy_best.pt").exists():
            full = models / "joint_checkpoint_{}.pt".format(best)
            P.append("policy_best.pt not exported (full checkpoint %s)" % ("still present" if full.exists() else "ALSO MISSING"))
    res["status"] = "FAIL" if P else "OK"
    return res


def read_manifest(path, start=0, end=10 ** 9):
    lines = [l.split() for l in Path(path).read_text().splitlines() if l.strip() and not l.lstrip().startswith("#")][start:end]   # same slicing as job_packer
    return [l for l in lines if l[0] == "t3"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(os.environ.get("RLP_ROOT", str(Path(__file__).resolve().parents[2])), "RL_pricing_modified"))
    ap.add_argument("--manifest", default=None); ap.add_argument("--start", type=int, default=0); ap.add_argument("--end", type=int, default=10 ** 9)
    ap.add_argument("--only", nargs="*", default=None, help="run names, e.g. t3_S1_M2_P0_seed1"); ap.add_argument("--tsv", action="store_true")
    a = ap.parse_args()
    root = Path(a.root).resolve()
    manifest = a.manifest or str(root / "platform" / "manifests" / "t10_s1m2.txt")
    lines = read_manifest(manifest, a.start, a.end)
    reg, done = registry(root), done_keys(root)
    rows = []
    for ln in lines:
        key = " ".join(ln)
        name = "{}_{}_{}_{}_seed{}".format(_t2_run(root).PFX, ln[1], ln[2], ln[3], ln[4])
        if a.only and name not in a.only:
            continue
        r = check_line(root, ln, reg)
        if key in done and r["status"] != "OK":
            r["status"] = "FALSE_DONE"
        rows.append(r)
        if not a.tsv:
            print("%-11s %-28s %s" % (r["status"], r["name"] or key, "; ".join(r["problems"] + r["notes"])), flush=True)
    if a.tsv:
        print("status\tname\tbest_epoch\tlatest_checkpoint\tproblems\tnotes")
        for r in rows:
            print("\t".join(str(x) for x in (r["status"], r["name"], r["best_epoch"], r["latest_checkpoint"], " | ".join(r["problems"]), " | ".join(r["notes"]))))
    cnt = {}
    for r in rows:
        cnt[r["status"]] = cnt.get(r["status"], 0) + 1
    print("# " + ", ".join("%s=%d" % kv for kv in sorted(cnt.items())) + " (of %d lines)" % len(rows), file=sys.stderr if a.tsv else sys.stdout)
    sys.exit(1 if cnt.get("FALSE_DONE") else 0)


if __name__ == "__main__":
    main()
