#!/usr/bin/env python
"""Round 7 housekeeping for the T2 queue (authorised: only runs of this queue that ended normally; nothing else is touched).
  python tools/t2_sweep.py --loop      every 5 min: for each finished queue run (registry exit 0, seconds > 600, train_log_100.csv present)
                                       delete every epoch checkpoint except the validation-selected one (joint_checkpoint_<e>.pt, *_<e>.pkl, *_<e>.json)
  python tools/t2_sweep.py --stale NAME   delete files of that run's folders older than the run's start file (leftovers of an earlier run)
Every deletion is listed with sizes in artifacts/v2_runs/t2/deleted_manifest.txt BEFORE the files are removed.  --dry_run only lists."""
import argparse, json, re, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / "artifacts" / "v2_runs" / "t2"
MANIFEST = OUT / "deleted_manifest.txt"
QUEUE = {"t2_S1_{}_warm_seed{}".format(p, s) for p in ("P2K", "P2", "P1.5", "P0", "P1", "P2S") for s in (6, 7, 8)} | \
        {"t2_S0_{}_warm_seed{}".format(p, s) for p in ("P0", "P1", "P2") for s in (6, 7)}


PREFIXES = OUT / "sweep_prefixes.txt"   # run-name prefixes of queue_run.py-managed queues (user authorisation 2026-12-09); re-read every loop


def eligible(name):
    pre = [l.strip() for l in PREFIXES.read_text().splitlines() if l.strip()] if PREFIXES.exists() else []
    return name in QUEUE or any(name.startswith(x) for x in pre)


def folders(args):
    out = subprocess.run([sys.executable, str(ROOT / "main.py")] + args + ["--dry_run"], cwd=str(ROOT), capture_output=True, text=True).stdout
    p = json.loads(out[out.index("{"):])["paths"]
    return Path(p["models"]), Path(p["results"])


def log(name, why, files):
    with open(MANIFEST, "a") as f:
        f.write("# {} {} {}\n".format(time.strftime("%Y-%m-%d %H:%M:%S"), name, why))
        for p in files:
            f.write("{}\t{}\n".format(p.stat().st_size, p))


def sweep_finished(name, args, dry):
    models, results = folders(args)
    if not (results / "train_log_{}.csv".format(args[args.index("--n_epochs") + 1])).exists():
        return False
    best = None
    for f in (models / "validation_log.json", results / "validation_log.json"):
        if f.exists():
            best = int(json.loads(f.read_text())["best_epoch"])
    if best is None:
        return False
    keep = {"joint_checkpoint_{}.pt".format(best)}
    last = int(args[args.index("--n_epochs") + 1]) if ("_P1S" in name and name.startswith("t2w25")) else None   # P1S: last epoch is also kept (kappa-drift diagnosis, user request 2026-12-09)
    if last is not None:
        keep.add("joint_checkpoint_{}.pt".format(last))
    files = []
    for p in models.iterdir():
        m = re.search(r"_(\d+)\.(pt|pkl|json)$", p.name)
        if m and p.is_file() and p.name not in keep and not p.name.endswith("_{}.pkl".format(best)) and not p.name.endswith("_{}.json".format(best)) \
                and not (last is not None and re.search(r"_{}\.(pt|pkl|json)$".format(last), p.name)) \
                and (p.name.startswith("joint_checkpoint_") or p.suffix in (".pkl", ".json") and not p.name.startswith("validation")):
            files.append(p)
    if not dry:
        log(name, "finished, keep best epoch {}".format(best), files)
        for p in files:
            p.unlink()
    print(name, "best", best, "removed", len(files), "files", round(sum(p.stat().st_size for p in files if p.exists()) / 1e6) if dry else "")
    return True


def sweep_stale(name, dry):
    sys.path.insert(0, str(ROOT / "tools"))
    import argparse as ap_, t2_run
    _, setting, policy, _, seed = name.split("_")
    args = t2_run.build(ap_.Namespace(setting=setting, policy=policy, start="warm", seed=int(seed[4:]), epochs=100, passenger_model="M2"))[1]
    models, results = folders(args)
    start = (results / "train_log_1.csv").stat().st_mtime   # first file written by the new run (the start json is rewritten by every t2_run call)
    files = [p for d in (models, results) for p in d.iterdir() if p.is_file() and re.search(r"_\d+\.\w+$", p.name) and p.stat().st_mtime < start]
    if not dry:
        log(name, "stale files older than the run's train_log_1.csv", files)
    print(name, "stale", len(files), round(sum(p.stat().st_size for p in files) / 1e6), "MB", [p.name for p in files][:80])
    if not dry:
        for p in files:
            p.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--stale")
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    if a.stale:
        return sweep_stale(a.stale, a.dry_run)
    done = set()
    while True:
        last = {}
        for l in open(OUT / "registry.jsonl"):
            try:
                r = json.loads(l)
            except ValueError:
                continue
            last[r["name"]] = r
        for name, r in last.items():
            if eligible(name) and name not in done and r["exit_code"] == 0 and r["seconds"] > 600:
                if sweep_finished(name, r["args"], a.dry_run):
                    done.add(name)
        if a.dry_run:
            return
        time.sleep(300)


main()
