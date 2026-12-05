#!/usr/bin/env python
"""Batch runner: parallel jobs, resume from the latest checkpoint, seed / configuration registry.

plan.json = {"defaults": [common main.py args], "jobs": [{"name": ..., "args": [...]}, ...]}
  python tools/batch_run.py plan.json --workers 4 --registry registry.jsonl [--dry_run] [--job NAME] [--array_index I]

* a finished job (train_log_<n_epochs>.csv exists) is skipped; an interrupted one resumes from the newest
  joint_checkpoint_<k>.pt (pass --keep_checkpoints 2 in the plan to keep only the last two + the best one);
* every attempt appends one line to the registry: name, seed, args, git commit, exit code, seconds, peak memory;
* --array_index I runs only job I (SLURM job arrays); --dry_run only validates every job (main.py --dry_run).
"""
import argparse
import concurrent.futures as cf
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run_main(args, extra=()):
    return subprocess.run([PY, str(ROOT / "main.py")] + list(args) + list(extra), cwd=str(ROOT),
                          capture_output=True, text=True)


def resolve_paths(args):
    """Ask main.py (dry run) where models / results of this configuration live."""
    out = run_main(args, ["--dry_run"])
    try:
        report = json.loads(out.stdout[out.stdout.index("{"):])
    except ValueError:
        return None, out
    return report, out


def latest_epoch(model_folder):
    epochs = [int(m.group(1)) for p in Path(ROOT, model_folder).glob("joint_checkpoint_*.pt")
              for m in [re.search(r"_(\d+)\.pt$", p.name)] if m]
    return max(epochs) if epochs else 0


def n_epochs_of(args):
    return int(args[args.index("--n_epochs") + 1]) if "--n_epochs" in args else (
        int(args[args.index("-e") + 1]) if "-e" in args else 10)


def commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run_job(job, defaults, registry, log_dir, dry):
    args = list(defaults) + list(job["args"])
    report, out = resolve_paths(args)
    if report is None or not report.get("ok"):
        return dict(name=job["name"], status="invalid", detail=(report or {}).get("problems") or out.stderr[-400:])
    if dry:
        return dict(name=job["name"], status="dry_run_ok", paths=report["paths"])
    res_folder, model_folder = report["paths"]["results"], report["paths"]["models"]
    n_epochs = n_epochs_of(args)
    if Path(ROOT, res_folder, "train_log_{}.csv".format(n_epochs)).exists():
        return dict(name=job["name"], status="done_skipped")
    resume = latest_epoch(model_folder)
    extra = ["--resume", str(resume)] if resume and "--resume" not in args else []
    log_dir.mkdir(parents=True, exist_ok=True)
    stats_file = log_dir / (job["name"] + ".stats.json")
    start = time.time()
    with open(log_dir / (job["name"] + ".log"), "a") as log:
        proc = subprocess.run([PY, str(ROOT / "tools" / "run_one.py"), "--stats", str(stats_file), "--"] + args + extra,
                              cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)
    stats = json.loads(stats_file.read_text()) if stats_file.exists() else {}
    seed = int(args[args.index("--seed") + 1]) if "--seed" in args else None
    entry = dict(name=job["name"], seed=seed, args=args, resumed_from=resume, code_commit=commit(),
                 exit_code=proc.returncode, seconds=time.time() - start, results=res_folder, models=model_folder, **{
                     k: stats.get(k) for k in ("peak_rss_mb", "cuda_peak_mb")})
    with open(registry, "a") as handle:
        handle.write(json.dumps(entry) + "\n")
    entry["status"] = "ok" if proc.returncode == 0 else "failed"
    return entry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plan")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--registry", default=str(ROOT.parent / "artifacts" / "v2_runs" / "registry.jsonl"))
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--job", default=None)
    ap.add_argument("--array_index", type=int, default=None)
    a = ap.parse_args()
    plan = json.loads(Path(a.plan).read_text())
    jobs = plan["jobs"]
    if a.job:
        jobs = [j for j in jobs if j["name"] == a.job]
    if a.array_index is not None:
        jobs = [jobs[a.array_index]]
    Path(a.registry).parent.mkdir(parents=True, exist_ok=True)
    log_dir = Path(a.registry).parent / "logs"
    with cf.ThreadPoolExecutor(max(a.workers, 1)) as pool:
        futures = [pool.submit(run_job, j, plan.get("defaults", []), a.registry, log_dir, a.dry_run) for j in jobs]
        results = [f.result() for f in futures]
    for r in results:
        print(json.dumps({k: v for k, v in r.items() if k != "args"}, ensure_ascii=False))
    return 0 if all(r["status"] in ("ok", "done_skipped", "dry_run_ok") for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
